#!/usr/bin/env python3
"""05 - Pre-entrenamiento base MiLLM-ES 53M (2.500 pasos, Muon + AdamW, QK-Norm, z-Loss).

Objetivo:
    Entrenar desde cero el modelo base de 53.5M parametros (hidden 640, 10 capas,
    GQA + RoPE + SwiGLU + QK-Norm + z-Loss, vocab 16.384) durante 2.500 pasos con
    el optimizador hibrido Muon + AdamW. El cosine schedule apunta a 7.500 pasos
    totales: la receta 06 continua desde el checkpoint reanudable.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin y <work_dir>/tokenizer.json (receta 02).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/checkpoints/pretrain_resume.pt (reanudable cada --save_every pasos)

Costo aproximado T4:
    50-75 minutos (2.500 pasos x 32.768 tokens/paso a ~15k tok/s).

Orden recomendado:
    Paso 5 de 20. Antes: 01, 02 (y 03-04 si vas a entrenar los especialistas de codigo).
    Despues: 06_pretrain_continuacion.py o directamente 07_sft_chat_es.py.

Uso:
    python3 /content/training_scripts/05_pretrain_base_53m.py --work_dir /content/mi_llm [--fresh] [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("05 - Pre-entrenamiento base MiLLM-ES 53M (2500 pasos).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base.")
    parser.add_argument("--target_steps", type=int, default=2500, help="Pasos a entrenar en esta corrida.")
    parser.add_argument("--total_steps", type=int, default=7500, help="Horizonte del cosine schedule.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4, help="LR del optimizador AdamW (embeddings, norms, heads).")
    parser.add_argument("--muon_lr", type=float, default=0.02, help="LR del optimizador Muon (matrices ocultas).")
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN; default 45 = -f 50).")
    parser.add_argument("--fresh", action="store_true", help="Ignora y borra checkpoints/pretrain_resume.pt antes de empezar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("05 - Pre-entrenamiento base MiLLM-ES 53M")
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

    common.require_paths([tokens_bin, tokenizer], args.dry_run, hint="Corre 02_datos_base_es.py para generar el dataset y el tokenizer.")

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"Se reanudara desde {resume_path} ({common.file_size_mb(resume_path):.1f} MB).")
    else:
        print("No hay checkpoint previo: se entrena desde cero.")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"Tokens por paso: {tokens_per_step:,} | pasos: {args.target_steps:,} | tokens totales: {tokens_per_step * args.target_steps:,}")
    print(f"Modelo: hidden=640 capas=10 vocab=16384 | Muon lr={args.muon_lr:g} AdamW lr={args.lr:g} min_lr={args.min_lr:g} warmup={args.warmup_steps}")
    print(f"Checkpoint de reanudacion: checkpoints/{common.RESUME_PRETRAIN} | export: out/millm_pretrain_fp16.pt (fragmentos <= {args.chunk_mb} MB)")

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", "16384",
        "--hidden_size", "640",
        "--num_layers", "10",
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
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Si vas a continuar el pretrain, descarga antes este export (la receta 06 lo pisa con 5000 pasos).")
        print("Siguiente paso recomendado: 06_pretrain_continuacion.py (o 07_sft_chat_es.py si ya esta bien).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
