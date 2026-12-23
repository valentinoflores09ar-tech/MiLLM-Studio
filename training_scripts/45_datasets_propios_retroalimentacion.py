#!/usr/bin/env python3
"""45 - Datasets propios curados ES + codigo con retroalimentacion.

Objetivo:
    Ejecutar `millm_studio feedback-datasets` para juntar los votos DPO de Arena,
    el SFT curado de MiLLM-Web, los pares DPO de la receta 33, los mensajes de las
    recetas 22/26 y las correcciones humanas futuras. Aplica dedup global,
    filtro de naturalidad ES, prioridad humana > Arena > export SFT > plantilla y
    separa los pares con codigo Python valido. Sin archivos, usa el set semilla.

Base requerida:
    Ninguna obligatoria. Opcional en <work_dir>/data:
    preferencias_arena_dpo.jsonl, sft_curado_es.jsonl, dpo_preferencias_es.jsonl,
    sft_razonamiento_es_multiturno.jsonl, curriculum_estrecho_sft.jsonl y
    correcciones.jsonl; o rutas explicitas con --arena/--sft/--dpo/--messages/--corrections.
    --messages es repetible: en autodeteccion se pasan ambos archivos de mensajes.

Salida:
    <out_dir>/sft_propio_es.jsonl
    <out_dir>/dpo_propio_es.jsonl
    <out_dir>/code_propio_es.jsonl
    <out_dir>/feedback_report.json

Costo aproximado:
    < 1 segundo en CPU para decenas de miles de pares (Python puro + NumPy indirecto).

Orden recomendado:
    Paso 45 de 45. Antes de 44_sft_1epoca_y_dpo_seguimiento.py; puede repetirse
    cada vez que MiLLM-Web exporte nuevos votos o correcciones.

Uso:
    python3 training_scripts/45_datasets_propios_retroalimentacion.py --work_dir /content/mi_llm --dry_run
    python3 training_scripts/45_datasets_propios_retroalimentacion.py --work_dir /content/mi_llm --arena /ruta/preferencias_arena_dpo.jsonl
"""

import os

import _common as common


AUTO_SOURCES = (
    ("--arena", "preferencias_arena_dpo.jsonl"),
    ("--sft", "sft_curado_es.jsonl"),
    ("--dpo", "dpo_preferencias_es.jsonl"),
    ("--messages", "sft_razonamiento_es_multiturno.jsonl"),
    ("--messages", "curriculum_estrecho_sft.jsonl"),
    ("--corrections", "correcciones.jsonl"),
)


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("45 - Datasets propios curados ES + codigo (retroalimentacion).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base.")
    parser.add_argument(
        "--out_dir",
        default="",
        help="Carpeta de salida (default <work_dir>/data/propios).",
    )
    parser.add_argument("--arena", default="", help="JSONL de preferencias_arena_dpo.jsonl.")
    parser.add_argument("--sft", default="", help="JSONL de sft_curado_es.jsonl.")
    parser.add_argument("--dpo", default="", help="JSONL DPO de la receta 33.")
    parser.add_argument(
        "--messages",
        action="append",
        default=[],
        help="JSONL de mensajes (recetas 22/26); repetible.",
    )
    parser.add_argument("--corrections", default="", help="JSONL de correcciones humanas (contrato futuro).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista (default 42).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("45 - Datasets propios curados ES + codigo")
    common.check_repo(args.dry_run)
    if args.seed < 0:
        common.fail("--seed debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(work_dir, "data", "propios")
    cmd = [
        "feedback-datasets",
        "--work_dir", work_dir,
        "--out_dir", out_dir,
        "--seed", str(args.seed),
    ]

    explicit = []
    for flag, value in (
        ("--arena", args.arena),
        ("--sft", args.sft),
        ("--dpo", args.dpo),
        ("--corrections", args.corrections),
    ):
        if value:
            explicit.append((flag, value))
    for value in args.messages:
        if value:
            explicit.append(("--messages", value))
    if explicit:
        for flag, value in explicit:
            cmd.extend([flag, os.path.abspath(value)])
        print("Fuentes explicitas: " + ", ".join(flag for flag, _value in explicit))
    else:
        data_dir = os.path.join(work_dir, "data")
        found = []
        for flag, filename in AUTO_SOURCES:
            path = os.path.join(data_dir, filename)
            if not os.path.isfile(path):
                continue
            # --messages acepta tanto {messages} como {user, assistant} y es repetible.
            cmd.extend([flag, path])
            found.append(filename)
        if found:
            print("Fuentes autodetectadas: " + ", ".join(found))
        else:
            print("Sin fuentes locales: se usara el set semilla determinista.")

    print(f"Salida: {out_dir}")
    common.run_millm(cmd, args.dry_run)
    if not args.dry_run:
        print("")
        print("Siguiente paso recomendado: 44_sft_1epoca_y_dpo_seguimiento.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
