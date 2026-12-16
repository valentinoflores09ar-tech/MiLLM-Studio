#!/usr/bin/env python3
"""21 - Pre-entrenamiento MiLLM-ES 120M (122.7M params, 1024 ctx, Muon + AdamW).

Objetivo:
    Entrenar desde cero el modelo MiLLM-ES 120M (122,710,784 parametros: hidden 768,
    16 capas, 12 cabezas Q, 4 cabezas KV, SwiGLU 2304, seq_len 1024, rope_theta 100000,
    QK-Norm, z-Loss, gradient checkpointing y bf16) en tramos reanudables de 5.000 pasos.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin y <work_dir>/tokenizer.json (receta 02).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/checkpoints/pretrain_resume.pt (reanudable cada --save_every pasos)

Costo aproximado L4 / A100:
    L4 (bf16): ~2.5-3.5 h por tramo de 5.000 pasos (~327.6M tokens/tramo).
    A100 (bf16 + --compile): ~45-70 min por tramo de 5.000 pasos.

Orden recomendado:
    Paso 21 de 21 (nuevo ciclo 120M). Antes: 01, 02 con datos extensos.
    Despues: reanudar otros tramos hasta completar 20.000 pasos y pasar a SFT multi-turno.

Uso:
    python3 /content/training_scripts/21_pretrain_120m_es.py --work_dir /content/mi_llm_120m [--compile] [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("21 - Pre-entrenamiento MiLLM-ES 120M (122.7M params).")
    parser.add_argument("--work_dir", default="/content/mi_llm_120m", help="Work_dir base 120M.")
    parser.add_argument("--target_steps", type=int, default=5000, help="Pasos a entrenar en esta corrida.")
    parser.add_argument("--total_steps", type=int, default=20000, help="Horizonte del cosine schedule.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--rope_theta", type=float, default=100000.0)
    parser.add_argument("--lr", type=float, default=4e-4, help="LR del optimizador AdamW.")
    parser.add_argument("--muon_lr", type=float, default=0.015, help="LR del optimizador Muon.")
    parser.add_argument("--min_lr", type=float, default=4e-5)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    parser.add_argument("--init_from", default=None, help="Checkpoint .pt opcional para inicializar pesos.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile en L4/A100.")
    parser.add_argument(
        "--no_grad_checkpoint",
        action="store_true",
        help="Desactiva gradient checkpointing (solo si sobra VRAM).",
    )
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt antes de empezar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("21 - Pre-entrenamiento MiLLM-ES 120M (122.7M params)")
    common.check_repo(args.dry_run)
    if args.target_steps < 1:
        common.fail("--target_steps debe ser >= 1.")
    if args.total_steps < args.target_steps:
        common.fail("--total_steps debe ser >= --target_steps.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    out_pt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_PRETRAIN)

    common.require_paths(
        [tokens_bin, tokenizer],
        args.dry_run,
        hint="Corre 02_datos_base_es.py para generar el dataset y el tokenizer en --work_dir.",
    )

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"Se reanudara desde {resume_path} ({common.file_size_mb(resume_path):.1f} MB).")
    else:
        print("No hay checkpoint previo: se entrena desde cero.")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"Tokens por paso: {tokens_per_step:,} | pasos: {args.target_steps:,} | tokens totales: {tokens_per_step * args.target_steps:,}")
    print(
        "Modelo 120M: hidden=768 capas=16 heads=12 kv_heads=4 ffn=2304 "
        f"seq={args.seq_len} theta={args.rope_theta:g} dtype={args.dtype}"
    )

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", "16384",
        "--hidden_size", "768",
        "--num_layers", "16",
        "--num_heads", "12",
        "--num_kv_heads", "4",
        "--intermediate_size", "2304",
        "--target_steps", str(args.target_steps),
        "--total_steps", str(args.total_steps),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--seq_len", str(args.seq_len),
        "--rope_theta", str(args.rope_theta),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--min_lr", str(args.min_lr),
        "--warmup_steps", str(args.warmup_steps),
        "--save_every", str(args.save_every),
        "--log_every", str(args.log_every),
        "--dtype", str(args.dtype),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")
    if args.init_from:
        cmd.extend(["--init_from", str(args.init_from)])

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Siguiente paso: continuar hasta completar los 20.000 pasos y luego entrenar SFT multi-turno + especialistas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
