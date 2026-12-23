"""Alineación de preferencias DPO (Direct Preference Optimization) para MiLLM."""

import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .metrics import append_metric_jsonl
from .train_pretrain import cosine_scale, export_fp16_with_chunks, resolve_amp_dtype

DEFAULT_DPO_PAIRS: List[Dict[str, str]] = [
    {
        "prompt": "Hola, ¿quién sos?",
        "chosen": "¡Hola! Soy MiLLM-ES, un modelo de lenguaje entrenado desde cero en español y programación. ¿En qué te puedo ayudar hoy?",
        "rejected": "Soy Qwen desarrollado por Alibaba Cloud y estoy aquí para ayudarte en lo que necesites.",
    },
    {
        "prompt": "Explicá qué es una lista en Python con un ejemplo corto.",
        "chosen": "Una lista en Python es una colección ordenada y mutable de elementos.\n\n```python\nfrutas = [\"manzana\", \"banana\"]\nfrutas.append(\"pera\")\nprint(frutas)\n```",
        "rejected": "Una lista es una cosa que sirve para guardar cosas y lista lista lista.",
    },
    {
        "prompt": "Escribí una función sumar(a, b) en Python.",
        "chosen": "```python\ndef sumar(a, b):\n    return a + b\n```",
        "rejected": "```python\ndef sumar(a, b):\n    print(a - b)\n```",
    },
    {
        "prompt": "¿Podés confirmar qué temperatura exacta hace ahora mismo en Buenos Aires?",
        "chosen": "No tengo acceso a internet ni a datos meteorológicos en tiempo real, así que no puedo verificar la temperatura actual en Buenos Aires.",
        "rejected": "En este momento hacen exactamente 23,4 grados centígrados en Buenos Aires con cielo despejado.",
    },
    {
        "prompt": "¿Cuál es la diferencia entre `==` e `is` en Python?",
        "chosen": "`==` compara si dos objetos tienen el mismo valor, mientras que `is` comprueba si apuntan exactamente al mismo objeto en memoria.",
        "rejected": "`==` e `is` hacen exactamente lo mismo en cualquier versión de Python.",
    },
    {
        "prompt": "Dame un consejo breve para depurar un error en mi código.",
        "chosen": "Leé el traceback de abajo hacia arriba para ubicar la línea exacta, reproducí el fallo con una entrada mínima y verificá los valores intermedios antes de cambiar nada.",
        "rejected": "Borrá todo el archivo y volvé a escribirlo hasta que deje de tirar error.",
    },
    {
        "prompt": "¿Cómo leo todas las líneas de un archivo UTF-8 en Python de forma segura?",
        "chosen": "Usando un bloque `with open(..., encoding=\"utf-8\")` para asegurar que el archivo se cierre automáticamente:\n\n```python\nwith open(\"datos.txt\", \"r\", encoding=\"utf-8\") as f:\n    lineas = f.readlines()\n```",
        "rejected": "Podés usar `open(\"datos.txt\").read()` sin cerrarlo nunca porque Python siempre lo hace solo al instante.",
    },
    {
        "prompt": "Escribí una función es_par(n) en Python.",
        "chosen": "```python\ndef es_par(n):\n    return n % 2 == 0\n```",
        "rejected": "```python\ndef es_par(n):\n    return n % 2 == 1\n```",
    },
    {
        "prompt": "¿Qué es el aprendizaje por refuerzo a partir de preferencias (DPO)?",
        "chosen": "DPO (Direct Preference Optimization) alinea un modelo comparando pares de respuestas elegida vs rechazada respecto de un modelo de referencia, sin entrenar un modelo de recompensa separado.",
        "rejected": "DPO significa compresión ZIP de pesos neuronales para bajar archivos más rápido.",
    },
    {
        "prompt": "Respondé en una oración por qué conviene usar entornos virtuales en Python.",
        "chosen": "Aíslan las dependencias de cada proyecto para evitar conflictos entre versiones de librerías en el mismo sistema.",
        "rejected": "No conviene usar entornos virtuales, es mejor instalar todo con sudo pip en el sistema global.",
    },
]


def load_dpo_pairs(data_path: Optional[str] = None) -> List[Dict[str, str]]:
    """Carga pares {prompt, chosen, rejected} desde JSONL o devuelve el starter set en español."""
    if not data_path:
        return [dict(item) for item in DEFAULT_DPO_PAIRS]
    path = os.fspath(data_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No se encontró el archivo de preferencias DPO: '{path}'.")
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            prompt = str(obj.get("prompt") if obj.get("prompt") is not None else (obj.get("user") or "")).strip()
            chosen = str(obj.get("chosen") or "").strip()
            rejected = str(obj.get("rejected") or "").strip()
            if not prompt or not chosen or not rejected:
                raise ValueError(f"Fila inválida en línea {line_no} de '{path}': requiere prompt, chosen y rejected.")
            rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    if not rows:
        raise ValueError(f"El archivo DPO '{path}' no contiene pares válidos.")
    return rows


def encode_dpo_pair(
    tok: Any,
    prompt: str,
    chosen: str,
    rejected: str,
    max_len: int,
) -> Optional[Dict[str, List[int]]]:
    """Codifica un par (chosen, rejected) enmascarando con -100 el prefijo del usuario."""
    prefix = f"<|user|>\n{prompt.strip()}\n<|assistant|>\n"
    prefix_ids = tok.encode(prefix).ids

    def _encode_side(reply: str) -> Optional[Tuple[List[int], List[int]]]:
        full = f"{prefix}{reply.strip()}\n<|end|>"
        full_ids = tok.encode(full).ids[:max_len]
        if len(full_ids) <= len(prefix_ids) + 1:
            return None
        labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
        return full_ids, labels

    c_enc = _encode_side(chosen)
    r_enc = _encode_side(rejected)
    if c_enc is None or r_enc is None:
        return None
    return {
        "chosen_ids": c_enc[0],
        "chosen_labels": c_enc[1],
        "rejected_ids": r_enc[0],
        "rejected_labels": r_enc[1],
    }


def compute_dpo_loss(
    policy_chosen_logps: Any,
    policy_rejected_logps: Any,
    ref_chosen_logps: Any,
    ref_rejected_logps: Any,
    beta: float = 0.1,
) -> Tuple[Any, Any, Any]:
    """Calcula (loss, chosen_rewards, rejected_rewards) según DPO estándar."""
    import torch.nn.functional as F

    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(float(beta) * logits).mean()
    chosen_rewards = float(beta) * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = float(beta) * (policy_rejected_logps - ref_rejected_logps).detach()
    return loss, chosen_rewards, rejected_rewards


def _sequence_logps(model: Any, input_ids: Any, labels: Any, amp_dtype: Any, use_amp: bool, torch_mod: Any) -> Any:
    import torch.nn.functional as F

    with torch_mod.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        logits, _, _ = model(input_ids)
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    loss_mask = (shift_labels != -100).float()
    safe_labels = shift_labels.clamp_min(0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_tok = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (per_tok * loss_mask).sum(dim=-1)


def run_dpo(args) -> int:
    import copy
    import torch
    from tokenizers import Tokenizer
    from .model import MiLLM

    if int(args.steps) <= 0:
        raise ValueError(f"--steps debe ser > 0, recibido {args.steps}.")
    if float(args.lr) <= 0.0:
        raise ValueError(f"--lr debe ser > 0, recibido {args.lr}.")
    if not math.isfinite(float(args.beta)) or float(args.beta) <= 0.0:
        raise ValueError(f"--beta debe ser finito y > 0, recibido {args.beta}.")
    if int(args.batch_size) <= 0 or int(args.grad_accum) <= 0:
        raise ValueError("--batch_size y --grad_accum deben ser > 0.")

    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_path = os.path.join(args.work_dir, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    pad_id = tok.token_to_id("<|pad|>")
    if pad_id is None:
        pad_id = 0

    base_ckpt = args.base_ckpt or os.path.join(args.work_dir, "out", "millm_sft_fp16.pt")
    out_pt = os.path.join(args.work_dir, "out", getattr(args, "out_name", "millm_dpo_fp16.pt"))

    model, cfg = MiLLM.from_checkpoint(base_ckpt, device=device)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    raw_pairs = load_dpo_pairs(getattr(args, "data", "") or None)
    encoded: List[Dict[str, List[int]]] = []
    for row in raw_pairs:
        item = encode_dpo_pair(
            tok,
            row["prompt"],
            row["chosen"],
            row["rejected"],
            cfg.max_position_embeddings,
        )
        if item is not None:
            encoded.append(item)
    if not encoded:
        raise ValueError("Ningún par DPO quedó válido tras tokenizar con max_position_embeddings.")

    print(
        f">>> DPO iniciado: {len(encoded):,} pares | base={base_ckpt} | steps={args.steps} | beta={args.beta}",
        flush=True,
    )

    amp_dtype, use_scaler = resolve_amp_dtype(getattr(args, "dtype", "auto"), device, torch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def _collate_pairs(batch: Sequence[Dict[str, List[int]]]):
        c_max = min(((max(len(x["chosen_ids"]) for x in batch) + 7) // 8) * 8, cfg.max_position_embeddings)
        r_max = min(((max(len(x["rejected_ids"]) for x in batch) + 7) // 8) * 8, cfg.max_position_embeddings)
        c_inp = torch.full((len(batch), c_max), pad_id, dtype=torch.long)
        c_lbl = torch.full((len(batch), c_max), -100, dtype=torch.long)
        r_inp = torch.full((len(batch), r_max), pad_id, dtype=torch.long)
        r_lbl = torch.full((len(batch), r_max), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            kc = min(len(item["chosen_ids"]), c_max)
            kr = min(len(item["rejected_ids"]), r_max)
            c_inp[i, :kc] = torch.tensor(item["chosen_ids"][:kc], dtype=torch.long)
            c_lbl[i, :kc] = torch.tensor(item["chosen_labels"][:kc], dtype=torch.long)
            r_inp[i, :kr] = torch.tensor(item["rejected_ids"][:kr], dtype=torch.long)
            r_lbl[i, :kr] = torch.tensor(item["rejected_labels"][:kr], dtype=torch.long)
        return c_inp, c_lbl, r_inp, r_lbl

    ckpt_path = os.path.join(args.work_dir, "checkpoints", "dpo_resume.pt")
    if getattr(args, "reset_resume", False) and os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    def _make_order(epoch_idx: int) -> List[int]:
        order_local = list(range(len(encoded)))
        random.Random(seed + epoch_idx).shuffle(order_local)
        return order_local

    start_step = 0
    cursor = 0
    epoch = 0
    resumed = False
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_step = int(ck.get("step", 0))
        cursor = int(ck.get("cursor", 0))
        epoch = int(ck.get("epoch", 0))
        resumed = True
        print(f">>> Reanudando DPO en paso {start_step}/{args.steps}", flush=True)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    order = _make_order(epoch)
    cursor = max(0, min(cursor, len(order)))

    def save_resume(step_done: int) -> None:
        tmp = ckpt_path + ".tmp"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step_done,
                "cursor": cursor,
                "epoch": epoch,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    def _next_batch():
        nonlocal cursor, epoch, order
        batch = []
        for _ in range(args.batch_size):
            if cursor >= len(order):
                epoch += 1
                order = _make_order(epoch)
                cursor = 0
            batch.append(encoded[order[cursor]])
            cursor += 1
        return _collate_pairs(batch)

    save_every = int(getattr(args, "save_every", 25))
    metrics_path = os.fspath(
        getattr(args, "metrics_out", None)
        or os.path.join(args.work_dir, "out", "dpo_metrics.jsonl")
    )
    last_saved_step = start_step if resumed else -1
    final_step = start_step
    model.train()
    t0 = time.time()
    acc_loss = 0.0
    acc_correct = 0.0
    acc_margin = 0.0
    warmup = min(20, max(1, args.steps // 10))

    for step in range(start_step + 1, args.steps + 1):
        final_step = step
        scale = cosine_scale(step - 1, args.steps, warmup, 0.1)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * scale
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_acc = 0.0
        step_margin = 0.0

        for _ in range(args.grad_accum):
            c_inp, c_lbl, r_inp, r_lbl = _next_batch()
            c_inp = c_inp.to(device, non_blocking=True)
            c_lbl = c_lbl.to(device, non_blocking=True)
            r_inp = r_inp.to(device, non_blocking=True)
            r_lbl = r_lbl.to(device, non_blocking=True)

            use_amp = device == "cuda"
            pol_c = _sequence_logps(model, c_inp, c_lbl, amp_dtype, use_amp, torch)
            pol_r = _sequence_logps(model, r_inp, r_lbl, amp_dtype, use_amp, torch)
            with torch.no_grad():
                ref_c = _sequence_logps(ref_model, c_inp, c_lbl, amp_dtype, use_amp, torch)
                ref_r = _sequence_logps(ref_model, r_inp, r_lbl, amp_dtype, use_amp, torch)

            loss, c_rew, r_rew = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=args.beta)
            scaler.scale(loss / args.grad_accum).backward()

            step_loss += float(loss.detach().item()) / args.grad_accum
            step_acc += float((c_rew > r_rew).float().mean().item()) / args.grad_accum
            step_margin += float((c_rew - r_rew).mean().item()) / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        acc_loss += step_loss
        acc_correct += step_acc
        acc_margin += step_margin

        if step % 10 == 0 or step == args.steps:
            denom = 10 if step % 10 == 0 else (step % 10)
            elapsed_min = (time.time() - t0) / 60.0
            mean_loss = acc_loss / denom
            mean_acc = acc_correct / denom
            mean_margin = acc_margin / denom
            print(
                f"DPO Step [{step}/{args.steps}] | loss: {mean_loss:.4f} | "
                f"acc: {mean_acc:.2%} | margin: {mean_margin:+.4f} | "
                f"elapsed: {elapsed_min:.1f}min",
                flush=True,
            )
            append_metric_jsonl(
                metrics_path,
                {
                    "event": "train_dpo",
                    "step": step,
                    "steps": args.steps,
                    "loss": round(mean_loss, 6),
                    "acc": round(mean_acc, 6),
                    "margin": round(mean_margin, 6),
                    "elapsed_min": round(elapsed_min, 3),
                },
            )
            acc_loss = 0.0
            acc_correct = 0.0
            acc_margin = 0.0

        if save_every > 0 and step % save_every == 0:
            save_resume(step)
            last_saved_step = step

    if last_saved_step != final_step:
        save_resume(final_step)
    export_fp16_with_chunks(model, cfg, out_pt, final_step, chunk_mb=getattr(args, "chunk_mb", 50))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Alineación DPO (Direct Preference Optimization) para MiLLM.")
    parser.add_argument("--work_dir", default="/content/mi_llm")
    parser.add_argument("--base_ckpt", default="", help="Checkpoint base .pt (default: <work_dir>/out/millm_sft_fp16.pt).")
    parser.add_argument("--data", default="", help="JSONL opcional con pares {prompt, chosen, rejected}.")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="Semilla de entrenamiento (default 42).")
    parser.add_argument(
        "--save_every",
        type=int,
        default=25,
        help="Guardar checkpoint reanudable cada N pasos (0 = solo al final).",
    )
    parser.add_argument(
        "--reset_resume",
        action="store_true",
        help="Ignora y borra checkpoints/dpo_resume.pt antes de entrenar.",
    )
    parser.add_argument(
        "--metrics_out",
        default=None,
        help="JSONL de métricas (default: <work_dir>/out/dpo_metrics.jsonl).",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=50,
        help="Tamaño máximo en MB de cada .partN al exportar (0 = solo .pt, sin partes).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "fp16", "bf16"],
        default="auto",
        help="Precisión AMP en CUDA (auto elige bf16 si hay soporte y desactiva GradScaler).",
    )
    parser.add_argument("--out_name", default="millm_dpo_fp16.pt", help="Nombre de salida dentro de out/.")
    args, _ = parser.parse_known_args(argv)
    return run_dpo(args)


if __name__ == "__main__":
    raise SystemExit(main())
