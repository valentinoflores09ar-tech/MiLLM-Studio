#!/usr/bin/env python3
"""07 - SFT de chat en espanol sobre el modelo base (rama principal, /content/mi_llm).

Objetivo:
    Ajustar el modelo base 53M con el dataset conversacional en espanol
    <work_dir>/data/sft_chat.jsonl (~96k pares user/assistant) usando el
    optimizador hibrido Muon + AdamW con schedule coseno. Este checkpoint es la
    rama "chat" del mapa de fusion y la base de razonamiento (11/12).

Base requerida:
    <work_dir>/data/sft_chat.jsonl y tokenizer.json (receta 02),
    <work_dir>/out/millm_pretrain_fp16.pt (receta 05 o 06).

Salida:
    <work_dir>/out/millm_sft_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/checkpoints/sft_resume.pt (se reanuda solo si existe; usar --fresh para reiniciar)

Costo aproximado T4:
    40-60 minutos (2 epocas x ~1250 pasos con batch efectivo 32).

Orden recomendado:
    Paso 7 de 20. Despues de 05/06. Antes de 11/12 (razonamiento) y de la fusion final.

Uso:
    python3 /content/training_scripts/07_sft_chat_es.py --work_dir /content/mi_llm [--fresh] [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("07 - SFT de chat en espanol (/content/mi_llm).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base.")
    parser.add_argument("--epochs", type=int, default=1, help="Epocas de SFT (default 1 para evitar sobreajuste con datos variados).")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4, help="LR de AdamW (embeddings, norms, heads).")
    parser.add_argument("--muon_lr", type=float, default=0.005, help="LR de Muon (matrices ocultas).")
    parser.add_argument("--max_samples", type=int, default=40000, help="Tope de ejemplos usados del JSONL.")
    parser.add_argument("--target_steps", type=int, default=0, help="0 = recorrer --epochs completas.")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/sft_resume.pt antes de entrenar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("07 - SFT de chat en espanol (rama principal)")
    common.check_repo(args.dry_run)
    if args.epochs < 1:
        common.fail("--epochs debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    data_path = os.path.join(work_dir, "data", "sft_chat.jsonl")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    base_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    out_pt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_SFT)

    common.require_paths(
        [data_path, tokenizer, base_ckpt],
        args.dry_run,
        hint="Corre 02_datos_base_es.py y 05_pretrain_base_53m.py (o 06).",
    )

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_SFT, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"AVISO: existe {resume_path}; SFT reanuda automaticamente desde ahi.")
        print("       Si cambiaste datos o queres entrenar de cero, pasa --fresh.")

    print(f"Dataset: {data_path} ({common.file_size_mb(data_path):.1f} MB)")
    print(f"Base: {base_ckpt} ({common.file_size_mb(base_ckpt):.1f} MB)")
    print(f"Epocas: {args.epochs} | batch {args.batch_size} x grad_accum {args.grad_accum} | max_samples {args.max_samples} | lr {args.lr:g} (muon {args.muon_lr:g})")
    print(f"Export: out/millm_sft_fp16.pt (fragmentos <= {args.chunk_mb} MB)")

    cmd = [
        "sft",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--max_samples", str(args.max_samples),
        "--target_steps", str(args.target_steps),
        "--log_every", str(args.log_every),
        "--save_every", str(args.save_every),
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_sft_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 11_reason_r1_corto.py o 12_reason_r1_largo.py (razonamiento),")
        print("o directamente 16_eval_comparativo.py para medir el chat SFT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
