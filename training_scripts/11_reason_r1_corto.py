#!/usr/bin/env python3
"""11 - Razonamiento R1 corto: SFT con trazas de pensamiento en /content/millm_reason (250 pasos).

Objetivo:
    Entrenar la rama de razonamiento "corta" desde el chat SFT en espanol
    (/content/mi_llm/out/millm_sft_fp16.pt). La CLI genera el dataset
    data/sft_reasoning.jsonl con trazas paso a paso y pesos think_weight=2.0 sobre
    los tokens de razonamiento.

Base requerida:
    <source_work_dir>/out/millm_sft_fp16.pt (receta 07) y tokenizer.json (receta 02).
    No usar el base pretrain como --base_ckpt.

Salida:
    <work_dir>/out/millm_reason_corto_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/data/sft_reasoning.jsonl (se regenera en cada corrida)
    <work_dir>/tokenizer.json (enlace o copia desde la base)

Costo aproximado T4:
    10-25 minutos (250 pasos x batch efectivo 16, seq hasta 512).

Orden recomendado:
    Paso 11 de 20. Despues de 07. Alternativa: 12 (R1 largo, mejor para la fusion final).

Uso:
    python3 /content/training_scripts/11_reason_r1_corto.py [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("11 - Razonamiento R1 corto (250 pasos) -> /content/millm_reason.")
    parser.add_argument("--work_dir", default="/content/millm_reason", help="Work_dir de razonamiento.")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base/chat (tokenizer y SFT).")
    parser.add_argument("--base_ckpt", default="", help="Checkpoint base de razonamiento (default chat SFT de --source_work_dir; 'chat' es alias).")
    parser.add_argument("--out_name", default="millm_reason_corto_fp16.pt", help="Nombre de salida dentro de out/.")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--think_weight", type=float, default=2.0, help="Peso extra de los tokens dentro de  ...  .")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("11 - Razonamiento R1 corto (250 pasos)")
    common.check_repo(args.dry_run)
    if args.steps < 1:
        common.fail("--steps debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    source_work_dir = os.path.abspath(args.source_work_dir)
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    chat_ckpt = os.path.join(source_work_dir, "out", "millm_sft_fp16.pt")
    if not args.base_ckpt or args.base_ckpt == "chat":
        base_ckpt = chat_ckpt
    else:
        base_ckpt = os.path.abspath(args.base_ckpt)

    common.require_paths(
        [tokenizer, base_ckpt],
        args.dry_run,
        hint="Corre 07_sft_chat_es.py (el razonamiento parte del chat SFT en espanol, no del base pretrain).",
    )
    if os.path.abspath(base_ckpt) != os.path.abspath(chat_ckpt):
        common.warn("--base_ckpt no es el chat SFT de la base; se usa el que pasaste.")

    # Staging minimo: tokenizer + carpetas data/out/checkpoints (no hace falta enlazar todo data/ ni pretrain).
    common.prepare_specialist_work_dir(
        work_dir,
        source_work_dir,
        dry_run=args.dry_run,
        link_data=False,
        link_pretrain=False,
    )

    out_pt = os.path.join(work_dir, "out", args.out_name)
    if os.path.exists(base_ckpt):
        print(f"Base de razonamiento: {base_ckpt} ({common.file_size_mb(base_ckpt):.1f} MB)")
    print(f"steps={args.steps} | batch {args.batch_size} x grad_accum {args.grad_accum} | lr={args.lr:g} | think_weight={args.think_weight:g}")
    print("No tiene resume: cada corrida sobrescribe data/sft_reasoning.jsonl y entrena desde --base_ckpt.")
    print(f"Export: out/{args.out_name} (fragmentos <= {args.chunk_mb} MB)")

    cmd = [
        "reason",
        "--work_dir", work_dir,
        "--base_ckpt", base_ckpt,
        "--out_name", args.out_name,
        "--steps", str(args.steps),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--think_weight", str(args.think_weight),
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, args.out_name)
        print("")
        print("Siguiente paso recomendado: 16_eval_comparativo.py (perfil razonamiento) o 12_reason_r1_largo.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
