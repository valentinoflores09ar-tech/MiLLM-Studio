#!/usr/bin/env python3
"""06 - Continuacion del pre-entrenamiento base (hasta 5.000 de 7.500 pasos).

Objetivo:
    Reanudar el pre-entrenamiento de MiLLM-ES 53M desde
    <work_dir>/checkpoints/pretrain_resume.pt (dejado por 05) y entrenar hasta el
    paso --target_steps (default 5000), manteniendo el cosine schedule con
    horizonte en 7.500 pasos. Reutiliza el mismo dataset y tokenizer de la base.

Base requerida:
    <work_dir>/checkpoints/pretrain_resume.pt (receta 05), data/pretrain_tokens.bin
    y tokenizer.json (receta 02).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt actualizado a 5.000 pasos (+ .partN).
    OJO: pisa el export de 2.500 pasos; descargalo antes si lo queres conservar.

Costo aproximado T4:
    50-75 minutos (2.500 pasos mas, ~82M tokens extra).

Orden recomendado:
    Paso 6 de 20. Despues de 05. Antes de 07_sft_chat_es.py.

Uso:
    python3 /content/training_scripts/06_pretrain_continuacion.py --work_dir /content/mi_llm [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("06 - Continuacion del pre-entrenamiento base (target 5000/7500).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base.")
    parser.add_argument("--target_steps", type=int, default=5000, help="Paso objetivo final (default 5000).")
    parser.add_argument("--total_steps", type=int, default=7500, help="Horizonte del cosine schedule.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--muon_lr", type=float, default=0.02)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("06 - Continuacion del pre-entrenamiento (5000/7500 pasos)")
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

    common.require_paths([tokens_bin, tokenizer], args.dry_run, hint="Corre 02_datos_base_es.py primero.")
    if os.path.exists(resume_path):
        print(f"Checkpoint de reanudacion encontrado: {resume_path} ({common.file_size_mb(resume_path):.1f} MB).")
        print("El scheduler retoma desde el paso guardado; se entrena hasta --target_steps.")
    else:
        msg = f"No existe {resume_path}: se entrenaria desde cero hasta el paso {args.target_steps}. Corre 05_pretrain_base_53m.py primero."
        if args.dry_run:
            print(f"[dry-run] Aviso: {msg}")
        else:
            common.fail(msg)

    if os.path.exists(out_pt):
        print(f"AVISO: al terminar se sobrescribira {out_pt} ({common.file_size_mb(out_pt):.1f} MB).")
        print("       Descarga el export de 2.500 pasos antes de continuar si lo queres conservar.")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"Tokens por paso: {tokens_per_step:,} | pasos objetivo: {args.target_steps:,} | total: {args.total_steps:,}")
    print(f"Export: out/millm_pretrain_fp16.pt (fragmentos <= {args.chunk_mb} MB)")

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
        print("Siguiente paso recomendado: 07_sft_chat_es.py (chat SFT en espanol).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
