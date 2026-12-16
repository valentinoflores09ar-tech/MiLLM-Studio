#!/usr/bin/env python3
"""08 - Especialista de codigo 1: SFT de Python/JS/HTML en /content/millm_code (rama code1).

Objetivo:
    Entrenar el especialista de codigo 1 sobre el modelo base 53M con el dataset
    curado por la receta 04 (<work_dir>/data/sft_chat.jsonl: pares de codigo del
    SFT base + ejemplos propios de Python/JavaScript/HTML/CSS/depuracion).
    Work_dir aislado /content/millm_code con enlaces a tokenizer, datos y pretrain.

Base requerida:
    <work_dir>/data/code_curation.json (marcador de 04),
    <work_dir>/data/sft_chat.jsonl (curado por 04),
    tokenizer.json y out/millm_pretrain_fp16.pt (enlazados por 04 desde /content/mi_llm).

Salida:
    <work_dir>/out/millm_sft_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/checkpoints/sft_resume.pt

Costo aproximado T4:
    30-50 minutos (2 epocas x ~700 pasos con batch efectivo 32).

Orden recomendado:
    Paso 8 de 20. Despues de 04 y 05. Antes de 18-20 (fusion) y 16 (eval).

Uso:
    python3 /content/training_scripts/08_sft_codigo_especialista.py [--work_dir /content/millm_code] [--fresh] [--dry_run]
"""

import json
import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("08 - Especialista codigo 1: SFT Python/JS/HTML (/content/millm_code).")
    parser.add_argument("--work_dir", default="/content/millm_code", help="Work_dir del especialista 1 (lo prepara 04).")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base (solo referencia informativa).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5, help="LR de AdamW.")
    parser.add_argument("--muon_lr", type=float, default=0.004, help="LR de Muon.")
    parser.add_argument("--max_samples", type=int, default=24000)
    parser.add_argument("--target_steps", type=int, default=0, help="0 = recorrer --epochs completas.")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/sft_resume.pt antes de entrenar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("08 - Especialista codigo 1 (SFT Python / JS / HTML)")
    common.check_repo(args.dry_run)
    if args.epochs < 1:
        common.fail("--epochs debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    data_dir = os.path.join(work_dir, "data")
    marker = os.path.join(data_dir, "code_curation.json")
    data_path = os.path.join(data_dir, "sft_chat.jsonl")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    base_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    out_pt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_SFT)

    common.require_paths(
        [marker, data_path, tokenizer, base_ckpt],
        args.dry_run,
        hint="Corre 04_curar_sft_codigo.py (hace el staging de /content/millm_code) y asegurate de tener 05_pretrain_base_53m.py.",
    )

    if not os.path.exists(marker) and args.dry_run:
        print("[dry-run] Sin marcador de curacion: en real se abortaria hasta correr 04_curar_sft_codigo.py.")

    if os.path.exists(marker):
        try:
            with open(marker, "r", encoding="utf-8") as fh:
                stats = json.load(fh)
            print(
                "Curacion 04: chat_total={:,} | problem_total={:,} | seed={}".format(
                    int(stats.get("chat_total", 0)), int(stats.get("problem_total", 0)), stats.get("seed", "?")
                )
            )
        except (OSError, ValueError) as exc:
            common.warn(f"no se pudo leer {marker}: {exc}")

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_SFT, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"AVISO: existe {resume_path}; SFT reanuda desde ahi. Usa --fresh para entrenar de cero.")

    print(f"Base: {base_ckpt} ({common.file_size_mb(base_ckpt):.1f} MB)")
    print(f"Dataset: {data_path} ({common.file_size_mb(data_path):.1f} MB)")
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
        common.report_artifact(out_pt, "millm_code_sft_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 09_sft_codigo_problemas.py (especialista 2) y luego 10_grpo_codigo_verificador.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
