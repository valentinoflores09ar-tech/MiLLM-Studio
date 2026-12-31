"""Pre-entrenamiento desde cero con memmap uint16, Muon+AdamW, QK-Norm y z-Loss."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import glob
import json
import math
import os
import time


class MultiShardTokenReader:
    """Lector streaming sobre `data/shards/shards_manifest.json` (`uint16` memmap)
    con soporte transparente para lectura multi-shard sin cargar todo el corpus en RAM.
    """

    def __init__(self, shards_dir: str):
        import numpy as np

        self.shards_dir = shards_dir
        manifest_path = os.path.join(shards_dir, "shards_manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.shards = []
        self.offsets = [0]
        total = 0
        for entry in manifest["shards"]:
            path = os.path.join(shards_dir, entry["file"])
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            self.shards.append(mm)
            total += int(len(mm))
            self.offsets.append(total)
        self.total_tokens = total
        self._np = np

    def __len__(self) -> int:
        return self.total_tokens

    def close(self) -> None:
        for mm in self.shards:
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
        self.shards.clear()

    def shard_for_token(self, token_pos: int) -> int:
        for i in range(len(self.shards)):
            if token_pos < self.offsets[i + 1]:
                return i
        return max(0, len(self.shards) - 1)

    def read_block(self, block_idx: int, seq_len: int):
        np = self._np
        start = block_idx * seq_len
        end = start + seq_len
        s_idx = self.shard_for_token(start)
        rel_start = start - self.offsets[s_idx]
        avail = len(self.shards[s_idx]) - rel_start
        if avail >= seq_len:
            return self.shards[s_idx][rel_start : rel_start + seq_len]
        buf = np.empty(seq_len, dtype=np.uint16)
        copied = 0
        while copied < seq_len and s_idx < len(self.shards):
            take = min(seq_len - copied, len(self.shards[s_idx]) - rel_start)
            buf[copied : copied + take] = self.shards[s_idx][rel_start : rel_start + take]
            copied += take
            s_idx += 1
            rel_start = 0
        return buf


def _evaluate_val_torch_cpu_safe(evaluate_val_torch, device, *args, **kwargs):
    """Llama a evaluate_val_torch sin el autocast CUDA que falla en wheels CPU-only.

    `metrics.evaluate_val_torch` usa `torch.amp.autocast("cuda", enabled=False)`; en PyTorch
    CPU-only eso lanza RuntimeError antes de mirar `enabled`. En CPU neutralizamos solo ese
    contexto durante la evaluación (sin tocar metrics.py).
    """
    import torch

    if str(device).startswith("cuda"):
        return evaluate_val_torch(*args, **kwargs)
    amp_mod = torch.amp
    orig_autocast = amp_mod.autocast

    def _safe_autocast(device_type, *a, **kw):
        if str(device_type).startswith("cuda"):
            return nullcontext()
        return orig_autocast(device_type, *a, **kw)

    amp_mod.autocast = _safe_autocast
    try:
        return evaluate_val_torch(*args, **kwargs)
    finally:
        amp_mod.autocast = orig_autocast


def cosine_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def resolve_amp_dtype(dtype_arg: str, device: str, torch_mod):
    """Resuelve dtype de autocast (fp16/bf16) y si corresponde habilitar GradScaler."""
    if dtype_arg not in ("auto", "fp16", "bf16"):
        raise ValueError(f"dtype no soportado: {dtype_arg!r}. Usa 'auto', 'fp16' o 'bf16'.")
    if device != "cuda":
        return torch_mod.float32, False
    if dtype_arg == "bf16":
        return torch_mod.bfloat16, False
    if dtype_arg == "fp16":
        return torch_mod.float16, True
    if hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported():
        return torch_mod.bfloat16, False
    return torch_mod.float16, True


def export_fp16_with_chunks(model, cfg, out_pt: str, step: int, chunk_mb: int = 50):
    import torch

    chunk_mb = int(chunk_mb)
    if chunk_mb < 0:
        raise ValueError(f"chunk_mb debe ser >= 0, recibido {chunk_mb}.")
    parent = os.path.dirname(out_pt)
    if parent:
        os.makedirs(parent, exist_ok=True)

    for old in glob.glob(out_pt + ".part*"):
        os.remove(old)

    state = {k: v.half().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": asdict(cfg), "model": state, "step": step}, out_pt)

    if chunk_mb == 0:
        print(f">>> Exportado {out_pt} sin partes .partN (chunk_mb=0)", flush=True)
        return 0

    chunk_bytes = chunk_mb * 1024 * 1024
    idx = 0
    with open(out_pt, "rb") as src:
        while True:
            buf = src.read(chunk_bytes)
            if not buf:
                break
            part = f"{out_pt}.part{idx}"
            with open(part, "wb") as dst:
                dst.write(buf)
            idx += 1
    print(f">>> Exportado {out_pt} en {idx} parte(s) <= {chunk_mb} MB", flush=True)
    return idx


def run_pretrain(args):
    import numpy as np
    import torch
    from .metrics import append_metric_jsonl, evaluate_val_torch, load_val_meta
    from .model import MiLLM, MiLLMConfig
    from .muon import HybridMuonAdamW

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bin_path = os.path.join(args.work_dir, "data", "pretrain_tokens.bin")
    shards_dir = os.path.join(args.work_dir, "data", "shards")
    val_bin_path = os.path.join(args.work_dir, "data", "val_tokens.bin")
    val_meta_path = os.path.join(args.work_dir, "data", "val_meta.json")
    tok_path = os.path.join(args.work_dir, "tokenizer.json")
    metrics_path = os.fspath(
        getattr(args, "metrics_out", None) or os.path.join(args.work_dir, "out", "metrics.jsonl")
    )
    ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    out_pt = os.path.join(args.work_dir, "out", "millm_pretrain_fp16.pt")
    ckpt_path = os.path.join(ckpt_dir, "pretrain_resume.pt")
    os.makedirs(ckpt_dir, exist_ok=True)

    shard_reader = None
    if os.path.isfile(os.path.join(shards_dir, "shards_manifest.json")):
        shard_reader = MultiShardTokenReader(shards_dir)
        tokens = None
        num_blocks = len(shard_reader) // args.seq_len
        print(
            f">>> Modo multi-shard activo: {len(shard_reader.shards)} shard(s), "
            f"{len(shard_reader):,} tokens ({shards_dir})",
            flush=True,
        )
    else:
        tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        num_blocks = len(tokens) // args.seq_len

    eval_every = int(getattr(args, "eval_every", 500))
    eval_blocks = max(1, int(getattr(args, "eval_blocks", 32)))
    val_tokens = None
    val_bpt = None
    val_tok = None
    if eval_every > 0 and os.path.isfile(val_bin_path):
        mm_val = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
        if len(mm_val) >= 2:
            val_tokens = mm_val
            if os.path.isfile(val_meta_path):
                val_bpt = load_val_meta(val_meta_path).get("bytes_per_token")
            if os.path.isfile(tok_path):
                try:
                    from tokenizers import Tokenizer

                    val_tok = Tokenizer.from_file(tok_path)
                except Exception:
                    val_tok = None
    orig_ctx = getattr(args, "original_max_position_embeddings", None)
    cfg = MiLLMConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=int(getattr(args, "num_heads", 10)),
        num_key_value_heads=int(getattr(args, "num_kv_heads", 2)),
        intermediate_size=int(getattr(args, "intermediate_size", 1728)),
        max_position_embeddings=args.seq_len,
        rope_theta=float(getattr(args, "rope_theta", 10000.0)),
        use_qk_norm=bool(args.use_qk_norm),
        z_loss_weight=args.z_loss,
        rope_scaling_factor=float(getattr(args, "rope_scaling_factor", 1.0)),
        num_experts=int(getattr(args, "num_experts", 0)),
        num_experts_per_tok=int(getattr(args, "num_experts_per_tok", 2)),
        moe_aux_loss_weight=float(getattr(args, "moe_aux_loss_weight", 0.01)),
        rope_scaling_type=str(getattr(args, "rope_scaling_type", "linear")),
        original_max_position_embeddings=(int(orig_ctx) if orig_ctx is not None else None),
    )
    raw_model = MiLLM(cfg).to(device)
    raw_model.gradient_checkpointing = bool(getattr(args, "grad_checkpoint", False))

    if args.optimizer == "muon":
        opt = HybridMuonAdamW(raw_model, muon_lr=args.muon_lr, adamw_lr=args.lr)
    else:
        decay = [p for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for p in raw_model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.95),
        )

    amp_dtype, use_scaler = resolve_amp_dtype(getattr(args, "dtype", "auto"), device, torch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    global_step, epoch, block_cursor, perm_seed = 0, 0, 0, 42

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw_model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        global_step = int(ckpt["global_step"])
        epoch = int(ckpt["epoch"])
        block_cursor = int(ckpt["block_cursor"])
        perm_seed = int(ckpt["perm_seed"])
        print(f">>> Reanudado desde paso {global_step}", flush=True)
    elif getattr(args, "init_from", None):
        init_path = os.fspath(args.init_from)
        if not os.path.isfile(init_path):
            raise FileNotFoundError(f"No se encontró el checkpoint --init_from en '{init_path}'.")
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
        raw_state = init_ckpt["model"] if isinstance(init_ckpt, dict) and "model" in init_ckpt else init_ckpt
        clean_state = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in raw_state.items()
        }
        raw_model.load_state_dict(clean_state, strict=True)
        print(f">>> Pesos inicializados desde {init_path}", flush=True)

    model = raw_model
    if getattr(args, "compile", False) and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model)
            print(">>> torch.compile activado", flush=True)
        except Exception as exc:
            print(f">>> Aviso: torch.compile no disponible ({exc}); continuando en modo eager", flush=True)
            model = raw_model

    perm = np.random.default_rng(perm_seed).permutation(num_blocks)
    tok_per_step = args.batch_size * args.grad_accum * args.seq_len
    model.train()
    t0 = time.time()
    t_log = t0
    acc_loss = 0.0
    start_step = global_step

    while global_step < args.target_steps:
        scale = cosine_scale(global_step, args.total_steps, args.warmup_steps, args.min_lr / max(1e-9, args.lr))
        if isinstance(opt, HybridMuonAdamW):
            opt.set_lr_scale(scale)
        else:
            for pg in opt.param_groups:
                pg["lr"] = args.lr * scale

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            if block_cursor + args.batch_size > num_blocks:
                epoch += 1
                perm_seed = 42 + epoch
                perm = np.random.default_rng(perm_seed).permutation(num_blocks)
                block_cursor = 0
            blk_ids = perm[block_cursor : block_cursor + args.batch_size]
            block_cursor += args.batch_size
            if shard_reader is not None:
                seqs = np.stack([shard_reader.read_block(int(b), args.seq_len) for b in blk_ids]).astype(np.int64)
            else:
                seqs = np.stack([tokens[b * args.seq_len : (b + 1) * args.seq_len] for b in blk_ids]).astype(np.int64)
            x = torch.from_numpy(seqs).to(device, non_blocking=True)

            if device == "cuda":
                amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
            else:
                amp_ctx = nullcontext()
            with amp_ctx:
                _, loss, _ = model(x, labels=x)
            scaler.scale(loss / args.grad_accum).backward()
            step_loss += float(loss.detach().item()) / args.grad_accum

        if isinstance(opt, HybridMuonAdamW):
            opt.unscale_clip_step(scaler, raw_model.parameters(), 1.0)
        else:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        global_step += 1
        acc_loss += step_loss

        if global_step % args.log_every == 0 or global_step == args.target_steps:
            now = time.time()
            n_int = args.log_every if global_step % args.log_every == 0 else (global_step % args.log_every)
            mean_train_loss = acc_loss / max(1, n_int)
            tok_s = (n_int * tok_per_step) / max(1e-6, now - t_log)
            eta = ((now - t0) / max(1, global_step - start_step)) * (args.target_steps - global_step) / 60.0
            print(
                f"Step [{global_step}/{args.target_steps}] (total {args.total_steps}) | "
                f"loss: {mean_train_loss:.4f} | scale: {scale:.3f} | "
                f"tok/s: {tok_s:.0f} | ETA: {eta:.1f}min",
                flush=True,
            )
            append_metric_jsonl(
                metrics_path,
                {
                    "event": "train",
                    "step": global_step,
                    "target_steps": args.target_steps,
                    "total_steps": args.total_steps,
                    "loss": round(mean_train_loss, 6),
                    "scale": round(float(scale), 6),
                    "tok_s": round(float(tok_s), 2),
                    "optimizer": args.optimizer,
                    "vocab_size": args.vocab_size,
                },
            )
            acc_loss = 0.0
            t_log = now

        if (
            eval_every > 0
            and val_tokens is not None
            and (global_step % eval_every == 0 or global_step == args.target_steps)
        ):
            val_res = _evaluate_val_torch_cpu_safe(
                evaluate_val_torch,
                device,
                raw_model,
                val_tokens,
                args.seq_len,
                device,
                amp_dtype,
                max_blocks=eval_blocks,
                tok=val_tok,
                bytes_per_token=val_bpt,
            )
            print(
                f"Val [{global_step}/{args.target_steps}] | val_loss: {val_res['val_loss']:.4f} | "
                f"val_ppl: {val_res['val_ppl']:.2f} | val_bpb: {val_res['val_bpb']:.4f} | "
                f"tokens: {val_res['eval_tokens']:,}",
                flush=True,
            )
            append_metric_jsonl(
                metrics_path,
                {
                    "event": "val",
                    "step": global_step,
                    "target_steps": args.target_steps,
                    "total_steps": args.total_steps,
                    "optimizer": args.optimizer,
                    "vocab_size": args.vocab_size,
                    **val_res,
                },
            )

        if global_step % args.save_every == 0 or global_step == args.target_steps:
            tmp = ckpt_path + ".tmp"
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "global_step": global_step,
                    "epoch": epoch,
                    "block_cursor": block_cursor,
                    "perm_seed": perm_seed,
                    "shard_idx": (
                        shard_reader.shard_for_token(int(perm[min(block_cursor, len(perm) - 1)]) * args.seq_len)
                        if shard_reader is not None and len(perm) > 0
                        else 0
                    ),
                },
                tmp,
            )
            os.replace(tmp, ckpt_path)

    export_fp16_with_chunks(raw_model, cfg, out_pt, global_step, chunk_mb=getattr(args, "chunk_mb", 50))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pre-entrenamiento MiLLM desde cero.")
    parser.add_argument("--work_dir", default="/content/mi_llm")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--use_qk_norm", type=int, choices=[0, 1], default=1)
    parser.add_argument("--z_loss", type=float, default=1e-4)
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--hidden_size", type=int, default=640)
    parser.add_argument("--num_layers", type=int, default=10)
    parser.add_argument(
        "--num_heads",
        type=int,
        default=10,
        help="Cabezas de atención Query (default 10 para 53.5M; 12 para 120M).",
    )
    parser.add_argument(
        "--num_kv_heads",
        type=int,
        default=2,
        help="Cabezas Key/Value para GQA (default 2; 4 para 120M).",
    )
    parser.add_argument(
        "--intermediate_size",
        type=int,
        default=1728,
        help="Dimensión oculta SwiGLU MLP (default 1728 para 53.5M; 2304 para 120M).",
    )
    parser.add_argument(
        "--rope_theta",
        type=float,
        default=10000.0,
        help="Base de frecuencias RoPE (10000.0 para 512; 100000.0 para 1024-2048).",
    )
    parser.add_argument(
        "--grad_checkpoint",
        action="store_true",
        help="Activa gradient checkpointing por bloque para ahorrar VRAM en 120M o contextos largos.",
    )
    parser.add_argument("--target_steps", type=int, default=2500)
    parser.add_argument("--total_steps", type=int, default=7500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--muon_lr", type=float, default=0.02)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument(
        "--eval_every",
        type=int,
        default=500,
        help="Cada cuántos pasos evaluar val_loss/val_ppl/val_bpb sobre data/val_tokens.bin (0 = desactivar).",
    )
    parser.add_argument(
        "--eval_blocks",
        type=int,
        default=32,
        help="Cantidad máxima de bloques held-out por evaluación (default 32).",
    )
    parser.add_argument(
        "--metrics_out",
        default=None,
        help="Archivo JSONL para métricas de entrenamiento/validación (default: <work_dir>/out/metrics.jsonl).",
    )
    parser.add_argument(
        "--init_from",
        default=None,
        help="Checkpoint .pt opcional para inicializar pesos (sin reanudar optimizer/step).",
    )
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
        "--rope_scaling_factor",
        type=float,
        default=1.0,
        help="Factor de escalado de RoPE para contexto largo (>= 1.0).",
    )
    parser.add_argument(
        "--rope_scaling_type",
        choices=["linear", "yarn"],
        default="linear",
        help="Tipo de escalado RoPE para contexto largo ('linear' o 'yarn').",
    )
    parser.add_argument(
        "--original_max_position_embeddings",
        type=int,
        default=None,
        help="Contexto original para el cálculo YaRN (default: seq_len / rope_scaling_factor).",
    )
    parser.add_argument(
        "--num_experts",
        type=int,
        default=0,
        help="Cantidad de expertos en SparseMoE por bloque (0 = MLP SwiGLU denso).",
    )
    parser.add_argument(
        "--num_experts_per_tok",
        type=int,
        default=2,
        help="Top-k expertos activos por token cuando --num_experts > 0 (default 2).",
    )
    parser.add_argument(
        "--moe_aux_loss_weight",
        type=float,
        default=0.01,
        help="Peso de la perdida auxiliar Switch de balance de carga MoE (default 0.01).",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=50,
        help="Tamaño máximo en MB de cada .partN al exportar (0 = solo .pt, sin partes).",
    )
    args, _ = parser.parse_known_args(argv)
    run_pretrain(args)


if __name__ == "__main__":
    main()
