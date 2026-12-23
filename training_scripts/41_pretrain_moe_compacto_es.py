#!/usr/bin/env python3
"""41 - Pre-entrenamiento SparseMoE compacto en espanol y codigo (v3.0).

Objetivo:
    Entrenar desde cero un modelo MiLLM v3.0 con arquitectura Mixture-of-Experts
    dispersa (`SparseMoE` top-2 sobre expertos SwiGLU + balance de carga Switch-style,
    Muon + AdamW, QK-Norm, z-Loss=1e-4, eval held-out y metrics.jsonl). Permite elegir
    entre el preset `compacto` (~177.7M totales / ~59.7M activos) y `400m` (~397.2M
    totales / ~121.2M activos) para mantener velocidad alta en CPU con mayor capacidad.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin y <work_dir>/tokenizer.json (recetas 02 o 25).
    Opcional: <work_dir>/data/val_tokens.bin y val_meta.json para val_bpb held-out.

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/out/metrics.jsonl
    <work_dir>/checkpoints/pretrain_resume.pt

Costo aproximado T4 / L4 / A100:
    compacto (T4/L4, 3.000 pasos): ~1.5-3 h. 400m (L4/A100, 5.000 pasos): ~2-4 h.

Orden recomendado:
    Paso 41 de 42. Despues de 25 (datos v2) o 27 (tokenizador). Antes de SFT/DPO/42.

Uso:
    python3 training_scripts/41_pretrain_moe_compacto_es.py --work_dir /content/mi_llm_moe --preset compacto --dry_run
    python3 training_scripts/41_pretrain_moe_compacto_es.py --work_dir /content/mi_llm_moe_400m --preset 400m --compile --dry_run
"""

import math
import os
from typing import Any, Dict

import _common as common


MOE_PRESETS: Dict[str, Dict[str, Any]] = {
    "compacto": {
        "vocab_size": 16384,
        "hidden_size": 640,
        "num_layers": 10,
        "num_heads": 10,
        "num_kv_heads": 2,
        "intermediate_size": 1024,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "seq_len": 1024,
        "rope_theta": 100000.0,
        "batch_size": 8,
        "grad_accum": 8,
        "lr": 4e-4,
        "muon_lr": 0.015,
        "min_lr": 4e-5,
    },
    "400m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 1664,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "seq_len": 1024,
        "rope_theta": 100000.0,
        "batch_size": 4,
        "grad_accum": 16,
        "lr": 3e-4,
        "muon_lr": 0.012,
        "min_lr": 3e-5,
    },
}


def compute_moe_params(cfg: Dict[str, Any], num_experts: int, top_k: int) -> Dict[str, int]:
    v = int(cfg["vocab_size"])
    h = int(cfg["hidden_size"])
    layers = int(cfg["num_layers"])
    nh = int(cfg["num_heads"])
    nkv = int(cfg["num_kv_heads"])
    ffn = int(cfg["intermediate_size"])
    hd = h // nh
    embed = v * h
    attn_and_norms = (2 * h * h) + (2 * h * nkv * hd) + (2 * hd) + (2 * h)
    gate = num_experts * h
    expert_mlp = 3 * h * ffn
    total = embed + layers * (attn_and_norms + gate + num_experts * expert_mlp) + h
    active = embed + layers * (attn_and_norms + gate + top_k * expert_mlp) + h
    return {"total_params": total, "active_params": active}


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("41 - Pre-entrenamiento SparseMoE compacto en espanol y codigo.")
    parser.add_argument("--work_dir", default="/content/mi_llm_moe", help="Work_dir destino con data/ y tokenizer.json.")
    parser.add_argument("--preset", choices=sorted(MOE_PRESETS.keys()), default="compacto", help="Tamano SparseMoE (default compacto).")
    parser.add_argument("--num_experts", type=int, default=None, help="Sobreescribe la cantidad de expertos por capa (default 8).")
    parser.add_argument("--num_experts_per_tok", type=int, default=None, help="Expertos activos por token top-k (default 2).")
    parser.add_argument("--moe_aux_loss_weight", type=float, default=0.01, help="Peso de la perdida auxiliar Switch (default 0.01).")
    parser.add_argument(
        "--original_max_position_embeddings",
        type=int,
        default=None,
        help="Contexto original para el calculo YaRN de RoPE (opcional, debe ser entero positivo).",
    )
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--target_steps", type=int, default=3000)
    parser.add_argument("--total_steps", type=int, default=12000)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--eval_blocks", type=int, default=32)
    parser.add_argument("--metrics_out", default="", help="JSONL de metricas (default <work_dir>/out/metrics.jsonl).")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (0 = sin .partN).")
    parser.add_argument("--init_from", default=None, help="Checkpoint .pt opcional para inicializar pesos.")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt antes de iniciar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    cfg = dict(MOE_PRESETS[args.preset])
    num_experts = int(args.num_experts) if args.num_experts is not None else int(cfg["num_experts"])
    top_k = int(args.num_experts_per_tok) if args.num_experts_per_tok is not None else int(cfg["num_experts_per_tok"])

    common.print_header(f"41 - Pre-entrenamiento SparseMoE ({args.preset} | {num_experts} expertos top-{top_k})")
    common.check_repo(args.dry_run)
    if num_experts < 1:
        common.fail("--num_experts debe ser >= 1 en esta receta MoE.")
    if top_k < 1 or top_k > num_experts:
        common.fail("--num_experts_per_tok debe estar en [1, --num_experts].")
    if not math.isfinite(args.moe_aux_loss_weight) or args.moe_aux_loss_weight < 0.0:
        common.fail("--moe_aux_loss_weight debe ser finito y >= 0.0.")
    if args.original_max_position_embeddings is not None and args.original_max_position_embeddings <= 0:
        common.fail("--original_max_position_embeddings debe ser un entero positivo.")
    if args.target_steps < 1 or args.total_steps < args.target_steps:
        common.fail("--target_steps debe ser >= 1 y --total_steps >= --target_steps.")
    if args.eval_every < 0 or args.eval_blocks < 1 or args.chunk_mb < 0:
        common.fail("--eval_every >= 0, --eval_blocks >= 1 y --chunk_mb >= 0 son obligatorios.")

    work_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    out_pt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    metrics_out = os.path.abspath(args.metrics_out) if args.metrics_out else os.path.join(work_dir, "out", "metrics.jsonl")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_PRETRAIN)

    common.require_paths(
        [tokens_bin, tokenizer],
        args.dry_run,
        hint="Genera data/pretrain_tokens.bin y tokenizer.json con receta 25 o 02.",
    )
    if args.init_from:
        common.require_paths([args.init_from], args.dry_run, hint="Revisa la ruta pasada en --init_from.")

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"Se reanudara desde {resume_path} ({common.file_size_mb(resume_path):.1f} MB).")

    counts = compute_moe_params(cfg, num_experts, top_k)
    print(
        f"Preset={args.preset} | params totales={counts['total_params']:,} | "
        f"activos/token={counts['active_params']:,} | expertos={num_experts} (top-{top_k}) | "
        f"aux_weight={args.moe_aux_loss_weight:g}"
    )

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", str(args.optimizer),
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", str(cfg["vocab_size"]),
        "--hidden_size", str(cfg["hidden_size"]),
        "--num_layers", str(cfg["num_layers"]),
        "--num_heads", str(cfg["num_heads"]),
        "--num_kv_heads", str(cfg["num_kv_heads"]),
        "--intermediate_size", str(cfg["intermediate_size"]),
        "--num_experts", str(num_experts),
        "--num_experts_per_tok", str(top_k),
        "--moe_aux_loss_weight", str(args.moe_aux_loss_weight),
        "--rope_theta", str(cfg["rope_theta"]),
        "--target_steps", str(args.target_steps),
        "--total_steps", str(args.total_steps),
        "--batch_size", str(cfg["batch_size"]),
        "--grad_accum", str(cfg["grad_accum"]),
        "--seq_len", str(cfg["seq_len"]),
        "--lr", str(cfg["lr"]),
        "--muon_lr", str(cfg["muon_lr"]),
        "--min_lr", str(cfg["min_lr"]),
        "--warmup_steps", str(args.warmup_steps),
        "--save_every", str(args.save_every),
        "--log_every", str(args.log_every),
        "--eval_every", str(args.eval_every),
        "--eval_blocks", str(args.eval_blocks),
        "--metrics_out", metrics_out,
        "--dtype", str(args.dtype),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if args.original_max_position_embeddings is not None:
        cmd.extend(["--original_max_position_embeddings", str(args.original_max_position_embeddings)])
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")
    if args.init_from:
        cmd.extend(["--init_from", os.path.abspath(args.init_from)])

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 42_contexto_largo_yarn_16k.py o SFT (07 / 32).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
