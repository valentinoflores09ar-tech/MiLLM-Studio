"""Ajuste fino supervisado (SFT) con enmascarado de pérdida solo en el asistente."""

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .train_pretrain import cosine_scale, export_fp16_with_chunks, resolve_amp_dtype


def encode_sft_example(tok, user_text: str, assistant_text: str, max_len: int):
    prefix = f"<|user|>\n{user_text.strip()}\n<|assistant|>\n"
    full = f"{prefix}{assistant_text.strip()}\n<|end|>"
    prefix_ids = tok.encode(prefix).ids
    full_ids = tok.encode(full).ids[:max_len]
    if len(full_ids) <= len(prefix_ids) + 1:
        return None
    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    return full_ids, labels


def encode_multiturn_sft(
    tok, messages: Sequence[Dict[str, str]], max_len: int
) -> Optional[Tuple[List[int], List[int]]]:
    """Codifica conversaciones multi-turno aplicando mask -100 a system, user y prefijos."""
    full_ids: List[int] = []
    labels: List[int] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "assistant":
            p_ids = list(tok.encode("<|assistant|>\n").ids)
            a_ids = list(tok.encode(f"{content}\n<|end|>\n").ids)
            full_ids.extend(p_ids)
            labels.extend([-100] * len(p_ids))
            full_ids.extend(a_ids)
            labels.extend(a_ids)
        elif role == "system":
            s_ids = list(tok.encode(f"<|system|>\n{content}\n").ids)
            full_ids.extend(s_ids)
            labels.extend([-100] * len(s_ids))
        else:
            u_ids = list(tok.encode(f"<|user|>\n{content}\n").ids)
            full_ids.extend(u_ids)
            labels.extend([-100] * len(u_ids))

        if len(full_ids) >= max_len:
            break

    full_ids = full_ids[:max_len]
    labels = labels[:max_len]
    if len(full_ids) < 2 or not any(val != -100 for val in labels):
        return None
    return full_ids, labels


def run_sft(args):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from tokenizers import Tokenizer
    from .metrics import append_metric_jsonl
    from .model import MiLLM
    from .muon import HybridMuonAdamW

    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(os.path.join(args.work_dir, "tokenizer.json"))
    pad_id = tok.token_to_id("<|pad|>")

    base_ckpt = os.path.join(args.work_dir, "out", "millm_pretrain_fp16.pt")
    raw_model, cfg = MiLLM.from_checkpoint(base_ckpt, device=device)
    raw_model.gradient_checkpointing = bool(getattr(args, "grad_checkpoint", False))

    lora_rank = int(getattr(args, "lora_rank", 0))
    lora_alpha = float(getattr(args, "lora_alpha", 16.0))
    if lora_rank < 0:
        raise ValueError(f"--lora_rank debe ser >= 0, recibido {lora_rank}.")
    if lora_rank > 0:
        from .lora import inject_lora, merge_lora_weights, save_lora_adapter

        adapted = inject_lora(raw_model, rank=lora_rank, alpha=lora_alpha)
        trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in raw_model.parameters())
        print(
            f">>> LoRA activo (rank={lora_rank}, alpha={lora_alpha}): {len(adapted)} capas | "
            f"{trainable:,}/{total_p:,} params entrenables",
            flush=True,
        )

    class ChatDataset(Dataset):
        def __init__(self, path: str, max_samples: int):
            self.samples = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if isinstance(obj.get("messages"), list):
                        pair = encode_multiturn_sft(
                            tok, obj["messages"], cfg.max_position_embeddings
                        )
                    else:
                        pair = encode_sft_example(
                            tok, obj["user"], obj["assistant"], cfg.max_position_embeddings
                        )
                    if pair is not None:
                        self.samples.append(pair)
                        if max_samples > 0 and len(self.samples) >= max_samples:
                            break

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            return self.samples[i]

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        max_l = min(max_l, cfg.max_position_embeddings)
        inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        lbl = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, (ids, l_ids) in enumerate(batch):
            k = min(len(ids), max_l)
            inp[i, :k] = torch.tensor(ids[:k], dtype=torch.long)
            lbl[i, :k] = torch.tensor(l_ids[:k], dtype=torch.long)
        return inp, lbl

    ds = ChatDataset(os.path.join(args.work_dir, "data", "sft_chat.jsonl"), args.max_samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    print(f">>> SFT Dataset: {len(ds):,} ejemplos", flush=True)

    if lora_rank > 0:
        opt = torch.optim.AdamW(
            [p for p in raw_model.parameters() if p.requires_grad],
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
    elif args.optimizer == "muon":
        opt = HybridMuonAdamW(raw_model, muon_lr=args.muon_lr, adamw_lr=args.lr)
    else:
        opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)

    amp_dtype, use_scaler = resolve_amp_dtype(getattr(args, "dtype", "auto"), device, torch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ckpt_path = os.path.join(args.work_dir, "checkpoints", "sft_resume.pt")
    out_pt = os.path.join(args.work_dir, "out", "millm_sft_fp16.pt")
    metrics_path = os.fspath(
        getattr(args, "metrics_out", None)
        or os.path.join(args.work_dir, "out", "sft_metrics.jsonl")
    )

    if getattr(args, "reset_resume", False) and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    global_step = 0
    resumed = False
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        global_step = int(ck["global_step"])
        resumed = True
        print(f">>> Reanudando SFT en paso {global_step}/{total_steps}", flush=True)

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    def save_resume() -> None:
        tmp = ckpt_path + ".tmp"
        torch.save(
            {
                "model": raw_model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "global_step": global_step,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    model = raw_model
    if getattr(args, "compile", False) and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model)
            print(">>> torch.compile activado en SFT", flush=True)
        except Exception as exc:
            print(f">>> Aviso: torch.compile no disponible ({exc}); continuando en modo eager", flush=True)
            model = raw_model

    last_saved_step = global_step if resumed else -1
    model.train()
    t0 = time.time()
    acc_loss = 0.0
    log_steps = 0
    opt.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        # Cada época reinicia la micro-acumulación para no mezclar gradientes parciales.
        micro = 0
        opt.zero_grad(set_to_none=True)
        for x, y in loader:
            if args.target_steps > 0 and global_step >= args.target_steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                _, loss, _ = model(x, labels=y)
            scaler.scale(loss / args.grad_accum).backward()
            acc_loss += float(loss.detach().item()) / args.grad_accum
            micro += 1

            if micro % args.grad_accum == 0:
                scale = cosine_scale(global_step, total_steps, min(50, total_steps // 10), 0.1)
                if isinstance(opt, HybridMuonAdamW):
                    opt.set_lr_scale(scale)
                    opt.unscale_clip_step(scaler, raw_model.parameters(), 1.0)
                else:
                    for pg in opt.param_groups:
                        pg["lr"] = args.lr * scale
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()

                opt.zero_grad(set_to_none=True)
                global_step += 1
                log_steps += 1

                if global_step % args.log_every == 0:
                    mean_loss = acc_loss / max(1, log_steps)
                    elapsed_min = (time.time() - t0) / 60.0
                    print(
                        f"SFT Epoch {ep + 1}/{args.epochs} Step [{global_step}/{total_steps}] | "
                        f"loss: {mean_loss:.4f} | elapsed: {elapsed_min:.1f}min",
                        flush=True,
                    )
                    append_metric_jsonl(
                        metrics_path,
                        {
                            "event": "train_sft",
                            "step": global_step,
                            "total_steps": total_steps,
                            "epoch": ep + 1,
                            "epochs": args.epochs,
                            "loss": round(mean_loss, 6),
                            "elapsed_min": round(elapsed_min, 3),
                        },
                    )
                    acc_loss = 0.0
                    log_steps = 0

                if args.save_every > 0 and global_step % args.save_every == 0:
                    save_resume()
                    last_saved_step = global_step

                if args.target_steps > 0 and global_step >= args.target_steps:
                    break
        if args.target_steps > 0 and global_step >= args.target_steps:
            break

    if last_saved_step != global_step:
        save_resume()
    if lora_rank > 0:
        adapter_pt = os.path.join(args.work_dir, "out", "millm_lora_adapter.pt")
        save_lora_adapter(
            raw_model,
            adapter_pt,
            rank=lora_rank,
            alpha=lora_alpha,
            extra_meta={"global_step": global_step},
        )
        merged_count = merge_lora_weights(raw_model)
        print(
            f">>> Adaptador LoRA guardado en {adapter_pt} ({merged_count} capas fusionadas)",
            flush=True,
        )
    export_fp16_with_chunks(raw_model, cfg, out_pt, global_step, chunk_mb=getattr(args, "chunk_mb", 50))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ajuste fino supervisado (SFT) para MiLLM.")
    parser.add_argument("--work_dir", default="/content/mi_llm")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--muon_lr", type=float, default=0.005)
    parser.add_argument("--max_samples", type=int, default=40000)
    parser.add_argument("--target_steps", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42, help="Semilla de entrenamiento (default 42).")
    parser.add_argument(
        "--metrics_out",
        default=None,
        help="JSONL de métricas (default: <work_dir>/out/sft_metrics.jsonl).",
    )
    parser.add_argument(
        "--reset_resume",
        action="store_true",
        help="Ignora y borra checkpoints/sft_resume.pt antes de entrenar.",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=200,
        help="Guardar checkpoint reanudable cada N pasos (0 = solo al final).",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=0,
        help="Rango LoRA (0 = desactivado; >0 entrena solo adaptadores y fusiona al exportar).",
    )
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="Escala alpha de LoRA.")
    parser.add_argument(
        "--dtype",
        choices=["auto", "fp16", "bf16"],
        default="auto",
        help="Precisión AMP en CUDA (auto elige bf16 si hay soporte y desactiva GradScaler).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compila el modelo con torch.compile si está disponible.",
    )
    parser.add_argument(
        "--grad_checkpoint",
        action="store_true",
        help="Activa gradient checkpointing en SFT para ahorrar VRAM.",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=50,
        help="Tamaño máximo en MB de cada .partN al exportar (0 = solo .pt, sin partes).",
    )
    args, _ = parser.parse_known_args(argv)
    run_sft(args)


if __name__ == "__main__":
    main()
