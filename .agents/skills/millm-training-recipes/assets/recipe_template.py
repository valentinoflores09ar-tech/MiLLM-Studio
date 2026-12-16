#!/usr/bin/env python3
"""__NN__ - __TITLE__ (SFT de especialista con dataset propio).

Objetivo:
    Ajustar el modelo base 53M con un JSONL propio de pares {"user","assistant"}
    en <work_dir>/data/sft_chat.jsonl usando `millm_studio sft` (Muon + AdamW,
    2 epocas, batch efectivo 32). Work_dir aislado: tokenizer.json y el export de
    pretrain se enlazan (o copian) desde --source_work_dir.

Base requerida:
    <work_dir>/data/sft_chat.jsonl (dataset propio del especialista),
    <source_work_dir>/tokenizer.json y <source_work_dir>/out/millm_pretrain_fp16.pt
    (recetas 02 y 05/06).

Salida:
    <work_dir>/out/millm_sft_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/checkpoints/sft_resume.pt (reanudable; --fresh lo borra antes)

Costo aproximado T4:
    30-50 minutos (2 epocas x ~700 pasos con batch efectivo 32).

Orden recomendado:
    Paso nuevo, despues de 02 y 05/06. Antes de 16 (eval) y 18-20 (fusion).

Uso:
    python3 /content/training_scripts/__FILE__ --work_dir /content/millm_dominio [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("__NN__ - __TITLE__.")
    parser.add_argument(
        "--work_dir",
        default="/content/millm_dominio",
        help="Work_dir del especialista (debe contener data/sft_chat.jsonl).",
    )
    parser.add_argument(
        "--source_work_dir",
        default="/content/mi_llm",
        help="Work_dir base con tokenizer.json y out/millm_pretrain_fp16.pt.",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Epocas de SFT (default 2).")
    parser.add_argument("--max_samples", type=int, default=40000, help="Maximo de ejemplos por epoca (default 40000).")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/sft_resume.pt antes de entrenar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("__NN__ - __TITLE__")
    common.check_repo(args.dry_run)
    if args.epochs < 1:
        common.fail("--epochs debe ser >= 1.")
    if args.max_samples < 1:
        common.fail("--max_samples debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    source_work_dir = os.path.abspath(args.source_work_dir)
    dataset = os.path.join(work_dir, "data", "sft_chat.jsonl")
    common.require_paths(
        [
            dataset,
            os.path.join(source_work_dir, "tokenizer.json"),
            os.path.join(source_work_dir, "out", "millm_pretrain_fp16.pt"),
        ],
        args.dry_run,
        hint="Deja tu dataset en <work_dir>/data/sft_chat.jsonl y corre 02 y 05/06 para la base.",
    )

    # Enlaza tokenizer.json y out/millm_pretrain_fp16.pt desde la base.
    # link_data=False para NO arrastrar los datasets de la base: el SFT usa solo el JSONL propio.
    common.prepare_specialist_work_dir(work_dir, source_work_dir, dry_run=args.dry_run, link_data=False)
    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_SFT, args.dry_run)

    cmd = [
        "sft",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--epochs", str(args.epochs),
        "--batch_size", "8",
        "--grad_accum", "4",
        "--lr", "1e-4",
        "--muon_lr", "0.005",
        "--max_samples", str(args.max_samples),
        "--target_steps", "0",
        "--log_every", "50",
        "--save_every", "200",
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(
            os.path.join(work_dir, "out", "millm_sft_fp16.pt"),
            "millm_sft_fp16.pt",
        )
    print("")
    print("Siguiente paso recomendado: evaluar con 16_eval_comparativo.py o fusionar con 18-20.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
