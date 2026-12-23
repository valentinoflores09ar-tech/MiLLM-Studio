#!/usr/bin/env python3
"""42 - Extension progresiva de contexto largo con YaRN RoPE hasta 16K (v3.0).

Objetivo:
    Extender la ventana de contexto de un modelo MiLLM ya preentrenado hasta
    `seq_len=16384` (o `4096`/`8192` en etapas intermedias) usando escalado RoPE YaRN
    (`--rope_scaling_type yarn`, rampa de longitudes de onda beta_fast=32 / beta_slow=1
    y mscale de atencion), inicializando pesos desde --init_from con gradient
    checkpointing, eval held-out y metrics.jsonl.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin, <work_dir>/tokenizer.json y checkpoint previo
    en --init_from (default <work_dir>/out/millm_pretrain_fp16.pt).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/out/metrics.jsonl
    <work_dir>/checkpoints/pretrain_resume.pt

Costo aproximado L4 / A100:
    L4 (53M/88M a 4K-16K, 600 pasos): ~45-120 minutos.
    A100 (120M/150M a 16K, bf16 + --grad_checkpoint): ~40-90 minutos.

Orden recomendado:
    Paso 42 de 42. Despues de 21/28/29/30/41 (pretrain o extension previa). Antes de SFT/eval.

Uso:
    python3 training_scripts/42_contexto_largo_yarn_16k.py --work_dir /content/mi_llm --preset 88m --fresh --dry_run
    python3 training_scripts/42_contexto_largo_yarn_16k.py --work_dir /content/mi_llm_150m --preset 150m --seq_len 16384 --rope_scaling_factor 16.0 --dry_run
"""

import math
import os
from typing import Dict

import _common as common


PRESETS: Dict[str, Dict[str, int]] = {
    "53m": {
        "vocab_size": 16384,
        "hidden_size": 640,
        "num_layers": 10,
        "num_heads": 10,
        "num_kv_heads": 2,
        "intermediate_size": 1728,
    },
    "88m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 2048,
    },
    "120m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 16,
        "num_heads": 12,
        "num_kv_heads": 4,
        "intermediate_size": 2304,
    },
    "150m": {
        "vocab_size": 16384,
        "hidden_size": 896,
        "num_layers": 16,
        "num_heads": 14,
        "num_kv_heads": 2,
        "intermediate_size": 2432,
    },
    "250m": {
        "vocab_size": 32000,
        "hidden_size": 1024,
        "num_layers": 19,
        "num_heads": 16,
        "num_kv_heads": 4,
        "intermediate_size": 2816,
    },
}


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("42 - Extension progresiva de contexto largo YaRN RoPE hasta 16K.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir con data/ y tokenizer.json.")
    parser.add_argument("--preset", choices=["53m", "88m", "120m", "150m", "250m"], default="88m")
    parser.add_argument("--vocab_size", type=int, default=None, help="Sobreescribe vocab_size del preset.")
    parser.add_argument("--init_from", default="", help="Checkpoint .pt base (default <work_dir>/out/millm_pretrain_fp16.pt).")
    parser.add_argument("--seq_len", type=int, default=16384, help="Ventana de contexto objetivo (default 16384).")
    parser.add_argument("--rope_scaling_factor", type=float, default=16.0, help="Factor de escalado YaRN (>= 1.0, default 16.0).")
    parser.add_argument("--rope_theta", type=float, default=100000.0, help="Base RoPE (default 100000.0).")
    parser.add_argument(
        "--original_max_position_embeddings",
        type=int,
        default=None,
        help="Contexto original del modelo base para YaRN (default: round(seq_len / rope_scaling_factor)).",
    )
    parser.add_argument("--num_experts", type=int, default=0, help="Si el checkpoint es SparseMoE, indica el numero de expertos.")
    parser.add_argument("--num_experts_per_tok", type=int, default=2, help="Expertos activos top-k si --num_experts > 0.")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--target_steps", type=int, default=600)
    parser.add_argument("--total_steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--muon_lr", type=float, default=0.004)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--eval_blocks", type=int, default=16)
    parser.add_argument("--metrics_out", default="", help="JSONL de metricas (default <work_dir>/out/metrics.jsonl).")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45)
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt para cargar --init_from limpio.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"42 - Contexto largo YaRN RoPE ({args.preset} -> seq_len={args.seq_len})")
    common.check_repo(args.dry_run)
    if not math.isfinite(args.rope_scaling_factor) or args.rope_scaling_factor < 1.0:
        common.fail("--rope_scaling_factor debe ser finito y >= 1.0.")
    if args.seq_len < 16:
        common.fail("--seq_len debe ser >= 16.")
    if args.original_max_position_embeddings is not None and args.original_max_position_embeddings <= 0:
        common.fail("--original_max_position_embeddings debe ser un entero positivo.")
    if args.num_experts < 0:
        common.fail("--num_experts debe ser >= 0.")
    if args.num_experts > 0 and (args.num_experts_per_tok < 1 or args.num_experts_per_tok > args.num_experts):
        common.fail("--num_experts_per_tok debe estar en [1, --num_experts].")
    if args.target_steps < 1 or args.total_steps < args.target_steps:
        common.fail("--target_steps debe ser >= 1 y --total_steps >= --target_steps.")
    if args.eval_every < 0 or args.eval_blocks < 1 or args.chunk_mb < 0:
        common.fail("--eval_every >= 0, --eval_blocks >= 1 y --chunk_mb >= 0 son obligatorios.")

    work_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    init_from = os.path.abspath(args.init_from) if args.init_from else os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    out_pt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    metrics_out = os.path.abspath(args.metrics_out) if args.metrics_out else os.path.join(work_dir, "out", "metrics.jsonl")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_PRETRAIN)

    common.require_paths(
        [tokens_bin, tokenizer, init_from],
        args.dry_run,
        hint="Necesitas data/pretrain_tokens.bin, tokenizer.json y un checkpoint previo en --init_from.",
    )

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
    elif os.path.exists(resume_path):
        common.warn(
            f"Existe {resume_path}; pretrain lo reanuda antes de leer --init_from. "
            "Si queres arrancar esta fase limpia desde --init_from, pasa --fresh."
        )

    dims = PRESETS[args.preset]
    vocab_size = int(args.vocab_size) if args.vocab_size is not None else int(dims["vocab_size"])
    print(
        f"Preset={args.preset} (vocab={vocab_size}, {dims['hidden_size']}/{dims['num_layers']}/"
        f"{dims['num_heads']}:{dims['num_kv_heads']}/{dims['intermediate_size']}) | "
        f"seq_len={args.seq_len} | rope_scaling_type=yarn | "
        f"rope_scaling_factor={args.rope_scaling_factor:g} | rope_theta={args.rope_theta:g}"
    )
    print(f"Checkpoint inicial: {init_from}")

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", str(args.optimizer),
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", str(vocab_size),
        "--hidden_size", str(dims["hidden_size"]),
        "--num_layers", str(dims["num_layers"]),
        "--num_heads", str(dims["num_heads"]),
        "--num_kv_heads", str(dims["num_kv_heads"]),
        "--intermediate_size", str(dims["intermediate_size"]),
        "--num_experts", str(args.num_experts),
        "--num_experts_per_tok", str(args.num_experts_per_tok),
        "--rope_theta", str(args.rope_theta),
        "--rope_scaling_type", "yarn",
        "--rope_scaling_factor", str(args.rope_scaling_factor),
        "--target_steps", str(args.target_steps),
        "--total_steps", str(args.total_steps),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--seq_len", str(args.seq_len),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--min_lr", str(args.min_lr),
        "--warmup_steps", str(args.warmup_steps),
        "--save_every", str(args.save_every),
        "--log_every", str(args.log_every),
        "--eval_every", str(args.eval_every),
        "--eval_blocks", str(args.eval_blocks),
        "--metrics_out", metrics_out,
        "--init_from", init_from,
        "--dtype", str(args.dtype),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if args.original_max_position_embeddings is not None:
        cmd.extend(["--original_max_position_embeddings", str(args.original_max_position_embeddings)])
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Siguiente paso recomendado: evaluar con --kv-int8 o ajustar con 32_sft_lora_eficiente.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
