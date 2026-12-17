#!/usr/bin/env python3
"""30 - Extension de contexto largo (RoPE scaling) desde checkpoint preentrenado.

Objetivo:
    Extender la ventana de contexto de un modelo MiLLM ya preentrenado (por
    defecto a seq_len=2048 con --rope_scaling_factor 2.0 y --rope_theta 100000.0)
    inicializando pesos desde --init_from y continuando con learning rate suave,
    gradient checkpointing, eval held-out y metrics.jsonl.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin, <work_dir>/tokenizer.json y checkpoint previo
    en --init_from (default <work_dir>/out/millm_pretrain_fp16.pt).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/out/metrics.jsonl
    <work_dir>/checkpoints/pretrain_resume.pt

Costo aproximado T4 / L4:
    T4 (53M/88M, 1.000 pasos a seq_len=2048): ~45-90 minutos.
    L4 (120M/150M, 1.000 pasos a seq_len=2048): ~35-70 minutos.

Orden recomendado:
    Paso 30 de 40. Despues de 05/06/21/28 (pretrain inicial). Antes de 31 (cooldown) o 32 (SFT LoRA).

Uso:
    python3 training_scripts/30_contexto_largo_rope.py --work_dir /content/mi_llm --preset 53m --fresh --dry_run
    python3 training_scripts/30_contexto_largo_rope.py --work_dir /content/mi_llm_88m --preset 88m --rope_scaling_factor 2.0 --dry_run
"""

import math
import os
from typing import Dict

import _common as common


PRESETS: Dict[str, Dict[str, int]] = {
    "53m": {
        "hidden_size": 640,
        "num_layers": 10,
        "num_heads": 10,
        "num_kv_heads": 2,
        "intermediate_size": 1728,
    },
    "88m": {
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 2048,
    },
    "120m": {
        "hidden_size": 768,
        "num_layers": 16,
        "num_heads": 12,
        "num_kv_heads": 4,
        "intermediate_size": 2304,
    },
    "150m": {
        "hidden_size": 896,
        "num_layers": 16,
        "num_heads": 14,
        "num_kv_heads": 2,
        "intermediate_size": 2432,
    },
}


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("30 - Extension de contexto largo (RoPE scaling) desde checkpoint.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir con data/ y tokenizer.json.")
    parser.add_argument("--preset", choices=["53m", "88m", "120m", "150m"], default="53m", help="Tamano del modelo (default 53m).")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--init_from", default="", help="Checkpoint .pt base (default <work_dir>/out/millm_pretrain_fp16.pt).")
    parser.add_argument("--rope_scaling_factor", type=float, default=2.0, help="Factor de escalado lineal RoPE (>= 1.0).")
    parser.add_argument("--rope_theta", type=float, default=100000.0, help="Base de frecuencias RoPE (default 100000.0).")
    parser.add_argument("--seq_len", type=int, default=2048, help="Nueva longitud de contexto (default 2048).")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--target_steps", type=int, default=1000)
    parser.add_argument("--total_steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4, help="LR suave AdamW (default 1e-4).")
    parser.add_argument("--muon_lr", type=float, default=0.005, help="LR suave Muon (default 0.005).")
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--eval_blocks", type=int, default=32)
    parser.add_argument("--metrics_out", default="", help="JSONL de metricas (default <work_dir>/out/metrics.jsonl).")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (0 = sin .partN).")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt para cargar --init_from limpio.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"30 - Extension de contexto largo RoPE ({args.preset} -> seq_len={args.seq_len})")
    common.check_repo(args.dry_run)
    if not math.isfinite(args.rope_scaling_factor) or args.rope_scaling_factor < 1.0:
        common.fail("--rope_scaling_factor debe ser finito y >= 1.0.")
    if args.seq_len < 16:
        common.fail("--seq_len debe ser >= 16.")
    if args.target_steps < 1:
        common.fail("--target_steps debe ser >= 1.")
    if args.total_steps < args.target_steps:
        common.fail("--total_steps debe ser >= --target_steps.")
    if args.eval_every < 0:
        common.fail("--eval_every debe ser >= 0.")
    if args.eval_blocks < 1:
        common.fail("--eval_blocks debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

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
    print(
        f"Preset={args.preset} ({dims['hidden_size']}/{dims['num_layers']}/{dims['num_heads']}/"
        f"{dims['num_kv_heads']}/{dims['intermediate_size']}) | seq_len={args.seq_len} | "
        f"rope_scaling_factor={args.rope_scaling_factor:g} | rope_theta={args.rope_theta:g}"
    )
    print(f"Checkpoint inicial: {init_from}")

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", str(args.optimizer),
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", str(args.vocab_size),
        "--hidden_size", str(dims["hidden_size"]),
        "--num_layers", str(dims["num_layers"]),
        "--num_heads", str(dims["num_heads"]),
        "--num_kv_heads", str(dims["num_kv_heads"]),
        "--intermediate_size", str(dims["intermediate_size"]),
        "--rope_theta", str(args.rope_theta),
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
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 31_pretrain_cooldown_wsd.py o 32_sft_lora_eficiente.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
