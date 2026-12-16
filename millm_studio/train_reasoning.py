"""Entrenamiento estilo R1 para enseñar razonamiento paso a paso en bloques <think>...</think>."""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _find_sublist_ranges(seq: Sequence[int], start_pat: Sequence[int], end_pat: Sequence[int]) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    if not start_pat:
        return ranges
    i = 0
    in_span = False
    span_start = 0
    n = len(seq)
    while i < n:
        if not in_span and seq[i : i + len(start_pat)] == list(start_pat):
            in_span = True
            span_start = i
            i += len(start_pat)
            continue
        if in_span and end_pat and seq[i : i + len(end_pat)] == list(end_pat):
            ranges.append((span_start, i + len(end_pat)))
            in_span = False
            i += len(end_pat)
            continue
        i += 1
    if in_span:
        ranges.append((span_start, n))
    return ranges


def encode_reasoning_sample(
    tok,
    obj: Dict[str, Any],
    max_len: int,
    think_start_ids: Sequence[int],
    think_end_ids: Sequence[int],
    think_weight: float,
) -> Optional[Tuple[List[int], List[int], List[float]]]:
    """Codifica muestras single-turn o multi-turno asignando think_weight a bloques <think>."""
    if isinstance(obj.get("messages"), list):
        f_ids: List[int] = []
        labels: List[int] = []
        weights: List[float] = []
        for msg in obj["messages"]:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            if role == "assistant":
                p_ids = list(tok.encode("<|assistant|>\n").ids)
                a_ids = list(tok.encode(f"{content}\n<|end|>\n").ids)
                f_ids.extend(p_ids)
                labels.extend([-100] * len(p_ids))
                weights.extend([0.0] * len(p_ids))
                a_weights = [1.0] * len(a_ids)
                for a, b in _find_sublist_ranges(a_ids, think_start_ids, think_end_ids):
                    for idx in range(a, b):
                        a_weights[idx] = float(think_weight)
                f_ids.extend(a_ids)
                labels.extend(a_ids)
                weights.extend(a_weights)
            elif role == "system":
                s_ids = list(tok.encode(f"<|system|>\n{content}\n").ids)
                f_ids.extend(s_ids)
                labels.extend([-100] * len(s_ids))
                weights.extend([0.0] * len(s_ids))
            else:
                u_ids = list(tok.encode(f"<|user|>\n{content}\n").ids)
                f_ids.extend(u_ids)
                labels.extend([-100] * len(u_ids))
                weights.extend([0.0] * len(u_ids))
            if len(f_ids) >= max_len:
                break
        f_ids = f_ids[:max_len]
        labels = labels[:max_len]
        weights = weights[:max_len]
        if len(f_ids) < 2 or not any(val != -100 for val in labels):
            return None
        return f_ids, labels, weights

    prefix = f"<|user|>\n{str(obj.get('user', '')).strip()}\n<|assistant|>\n"
    full = f"{prefix}{str(obj.get('assistant', '')).strip()}\n<|end|>"
    p_ids = list(tok.encode(prefix).ids)
    f_ids = list(tok.encode(full).ids)[:max_len]
    if len(f_ids) <= len(p_ids) + 1:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    weights = [0.0] * len(p_ids) + [1.0] * (len(f_ids) - len(p_ids))
    for a, b in _find_sublist_ranges(f_ids, think_start_ids, think_end_ids):
        for idx in range(max(a, len(p_ids)), b):
            weights[idx] = float(think_weight)
    return f_ids, labels, weights


def run_reasoning(args) -> int:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from tokenizers import Tokenizer
    from .model import MiLLM
    from .reasoning import build_reasoning_dataset
    from .train_pretrain import cosine_scale, export_fp16_with_chunks, resolve_amp_dtype

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(os.path.join(args.work_dir, "tokenizer.json"))
    pad_id = tok.token_to_id("<|pad|>")

    base_ckpt = args.base_ckpt or os.path.join(args.work_dir, "out", "millm_pro_53m_final_fp16.pt")
    out_pt = os.path.join(args.work_dir, "out", args.out_name)

    data_arg = str(getattr(args, "data", "") or "").strip()
    if data_arg:
        data_path = os.path.abspath(data_arg)
        if not os.path.isfile(data_path):
            raise FileNotFoundError(f"No se encontró el archivo --data en '{data_path}'.")
        print(f">>> Usando dataset R1 personalizado: {data_path}", flush=True)
    else:
        data_path = os.path.join(args.work_dir, "data", "sft_reasoning.jsonl")
        n_pairs = build_reasoning_dataset(data_path)
        print(f">>> Dataset R1 generado: {n_pairs:,} pares en {data_path}", flush=True)

    raw_model, cfg = MiLLM.from_checkpoint(base_ckpt, device=device)
    raw_model = raw_model.float().to(device)
    raw_model.gradient_checkpointing = bool(getattr(args, "grad_checkpoint", False))
    think_start_ids = tok.encode("<think>").ids
    think_end_ids = tok.encode("</think>").ids

    class ReasoningDataset(Dataset):
        def __init__(self, path: str, max_len: int):
            self.samples = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    encoded = encode_reasoning_sample(
                        tok,
                        obj,
                        max_len,
                        think_start_ids,
                        think_end_ids,
                        args.think_weight,
                    )
                    if encoded is not None:
                        self.samples.append(encoded)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx: int):
            return self.samples[idx]

    def collate(batch):
        max_l = min(((max(len(x[0]) for x in batch) + 7) // 8) * 8, cfg.max_position_embeddings)
        inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        lbl = torch.full((len(batch), max_l), -100, dtype=torch.long)
        wgt = torch.zeros((len(batch), max_l), dtype=torch.float32)
        for i, (ids, l_ids, w_vals) in enumerate(batch):
            k = min(len(ids), max_l)
            inp[i, :k] = torch.tensor(ids[:k], dtype=torch.long)
            lbl[i, :k] = torch.tensor(l_ids[:k], dtype=torch.long)
            wgt[i, :k] = torch.tensor(w_vals[:k], dtype=torch.float32)
        return inp, lbl, wgt

    ds = ReasoningDataset(data_path, cfg.max_position_embeddings)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    amp_dtype, use_scaler = resolve_amp_dtype(getattr(args, "dtype", "auto"), device, torch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = raw_model
    if getattr(args, "compile", False) and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model)
            print(">>> torch.compile activado en Reason SFT", flush=True)
        except Exception as exc:
            print(f">>> Aviso: torch.compile no disponible ({exc}); continuando en modo eager", flush=True)
            model = raw_model

    model.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    acc_loss = 0.0
    chunk_size = 512
    while step < args.steps:
        micro = 0
        opt.zero_grad(set_to_none=True)
        for x, y, w in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                logits, _, _ = model(x)
                shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
                shift_labels = y[:, 1:].reshape(-1)
                shift_w = w[:, 1:].reshape(-1)
                valid_w_sum = ((shift_labels != -100).float() * shift_w).sum().clamp_min(1.0)
                weighted_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
                total_rows = shift_logits.size(0)
                for start in range(0, total_rows, chunk_size):
                    end = min(start + chunk_size, total_rows)
                    chunk_logits = shift_logits[start:end].float()
                    chunk_labels = shift_labels[start:end]
                    chunk_w = shift_w[start:end]
                    per_tok = F.cross_entropy(chunk_logits, chunk_labels, ignore_index=-100, reduction="none")
                    chunk_valid = (chunk_labels != -100).float() * chunk_w
                    weighted_sum = weighted_sum + (per_tok * chunk_valid).sum()
                loss = weighted_sum / valid_w_sum
            scaler.scale(loss / args.grad_accum).backward()
            acc_loss += float(loss.detach().item()) / args.grad_accum
            micro += 1
            if micro % args.grad_accum == 0:
                scale = cosine_scale(step, args.steps, min(30, args.steps // 10), 0.1)
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * scale
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0 or step == args.steps:
                    print(f"Reason SFT Step [{step}/{args.steps}] | loss: {acc_loss / min(50, max(1, step)):.4f}", flush=True)
                    acc_loss = 0.0
                if step >= args.steps:
                    break

    export_fp16_with_chunks(raw_model, cfg, out_pt, step, chunk_mb=getattr(args, "chunk_mb", 50))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento estilo R1 (<think>...</think>) para MiLLM-ES.")
    parser.add_argument("--work_dir", default="/content/mi_llm_pro")
    parser.add_argument("--base_ckpt", default="")
    parser.add_argument("--out_name", default="millm_pro_53m_reason_fp16.pt")
    parser.add_argument(
        "--data",
        default="",
        help="JSONL opcional con trazas <think> (single-turn o messages multi-turno). Si se omite, genera sft_reasoning.jsonl por defecto.",
    )
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--think_weight", type=float, default=2.0)
    parser.add_argument(
        "--dtype",
        choices=["auto", "fp16", "bf16"],
        default="auto",
        help="Precisión AMP en CUDA.",
    )
    parser.add_argument(
        "--grad_checkpoint",
        action="store_true",
        help="Activa gradient checkpointing para ahorrar VRAM en 120M-150M.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compila el modelo con torch.compile si está disponible.",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=50,
        help="Tamaño máximo en MB de cada .partN al exportar (0 = solo .pt, sin partes).",
    )
    args, _ = parser.parse_known_args(argv)
    return run_reasoning(args)


if __name__ == "__main__":
    raise SystemExit(main())
