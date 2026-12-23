#!/usr/bin/env python3
"""43 - Data Factory en espanol: dedup MinHash/LSH, naturalidad y sinteticos.

Objetivo:
    Ejecutar `millm_studio data-factory` sobre las salidas propias de las recetas
    22/26/33, los exports de MiLLM-Web y las salidas curadas de la receta 45 (o las
    rutas pasadas con --input) para producir pares SFT limpios, multi-turno de
    seguimiento y un reporte por etapas. Sin --input, autodetecta archivos
    conocidos en <work_dir>/data; si no encuentra ninguno, la factory usa un set
    semilla determinista.

Base requerida:
    Ninguna obligatoria. Opcional en <work_dir>/data/sft_razonamiento_es_multiturno.jsonl,
    curriculum_estrecho_sft.jsonl, dpo_preferencias_es.jsonl,
    preferencias_arena_dpo.jsonl, sft_curado_es.jsonl, propios/sft_propio_es.jsonl
    y propios/dpo_propio_es.jsonl.

Salida:
    <out_dir>/sft_factory_es.jsonl
    <out_dir>/sft_factory_multiturn_es.jsonl
    <out_dir>/factory_report.json

Costo aproximado:
    < 1 segundo en CPU para decenas de miles de pares (Python puro).
    Con --with_synthetic se agregan verificaciones en subproceso aislado.

Orden recomendado:
    Paso 43 de 45. Despues de 22/26/33 y antes de 44_sft_1epoca_y_dpo_seguimiento.py.

Uso:
    python3 training_scripts/43_data_factory_es.py --work_dir /content/mi_llm --dry_run
    python3 training_scripts/43_data_factory_es.py --work_dir /content/mi_llm --with_synthetic --with_followups
"""

import os

import _common as common


AUTO_INPUTS = (
    ("sft", "sft_razonamiento_es_multiturno.jsonl"),
    ("sft", "curriculum_estrecho_sft.jsonl"),
    ("dpo", "dpo_preferencias_es.jsonl"),
    ("dpo", "preferencias_arena_dpo.jsonl"),
    ("sft", "sft_curado_es.jsonl"),
    ("sft", os.path.join("propios", "sft_propio_es.jsonl")),
    ("dpo", os.path.join("propios", "dpo_propio_es.jsonl")),
)


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("43 - Data Factory en espanol (dedup, naturalidad y sinteticos).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base.")
    parser.add_argument(
        "--out_dir",
        default="",
        help="Carpeta de salida (default <work_dir>/data/factory).",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="TIPO:RUTA",
        help="Entrada JSONL repetible (ej. sft:data/curriculum_estrecho_sft.jsonl).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista (default 42).")
    parser.add_argument(
        "--no_synthetic",
        action="store_true",
        help="No generar pares sinteticos verificados (ES por rubrica + Python por AST/tests).",
    )
    parser.add_argument(
        "--no_followups",
        action="store_true",
        help="No generar preguntas de seguimiento multi-turno.",
    )
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("43 - Data Factory en espanol")
    common.check_repo(args.dry_run)
    if args.seed < 0:
        common.fail("--seed debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(work_dir, "data", "factory")

    cmd = [
        "data-factory",
        "--work_dir", work_dir,
        "--out_dir", out_dir,
        "--seed", str(args.seed),
    ]
    if not args.no_synthetic:
        cmd.append("--with_synthetic")
    if not args.no_followups:
        cmd.append("--with_followups")

    if args.input:
        for spec in args.input:
            if not str(spec).strip():
                common.fail("--input no puede estar vacio.")
            cmd.extend(["--input", str(spec)])
        print(f"Entradas explicitas: {len(args.input)}")
    else:
        detected = []
        data_dir = os.path.join(work_dir, "data")
        for kind, filename in AUTO_INPUTS:
            path = os.path.join(data_dir, filename)
            if os.path.isfile(path):
                detected.append(f"{kind}:{path}")
        if detected:
            for spec in detected:
                cmd.extend(["--input", spec])
            print(f"Entradas autodetectadas: {len(detected)}")
        else:
            print("Sin entradas locales: la factory usara el set semilla determinista.")

    print(f"Salida: {out_dir}")
    print(
        f"Sinteticos: {'no' if args.no_synthetic else 'si'} | "
        f"seguimiento multi-turno: {'no' if args.no_followups else 'si'}"
    )
    common.run_millm(cmd, args.dry_run)
    if not args.dry_run:
        print("")
        print("Siguiente paso recomendado: 44_sft_1epoca_y_dpo_seguimiento.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
