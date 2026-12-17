#!/usr/bin/env python3
"""34 - Alineacion de preferencias DPO en espanol (Direct Preference Optimization).

Objetivo:
    Ejecutar `millm_studio dpo` sobre un checkpoint SFT o fusionado para reforzar
    saludos variados, identidad honesta, codigo Python seguro, razonamiento <think>
    genuino y abstencion honesta. Usa --data si se especifica, o
    <work_dir>/data/dpo_preferencias_es.jsonl si existe (salvo --use_builtin, que
    omite --data para usar el starter set interno de train_dpo.py).

Base requerida:
    <work_dir>/tokenizer.json y --base_ckpt (default <work_dir>/out/millm_sft_fp16.pt).
    Opcional recomendado: <work_dir>/data/dpo_preferencias_es.jsonl (receta 33).

Salida:
    <work_dir>/out/<out_name> (default millm_dpo_fp16.pt) + .partN <= --chunk_mb MB.

Costo aproximado T4:
    10-20 minutos (150 pasos x batch 2 x grad_accum 4, en bf16/fp16).

Orden recomendado:
    Paso 34 de 40. Despues de 33_datos_preferencias_dpo_es.py (y SFT o merge).
    Antes de 38_eval_golden_y_val_bpb.py y 39_exportar_release_hf_ollama.py.

Uso:
    python3 training_scripts/34_dpo_alineacion_es.py --work_dir /content/mi_llm [--dry_run]
    python3 training_scripts/34_dpo_alineacion_es.py --work_dir /content/mi_llm --use_builtin --dry_run
"""

import os

import _common as common


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("34 - Alineacion DPO en espanol (millm_studio dpo).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir del modelo.")
    parser.add_argument(
        "--base_ckpt",
        default="",
        help="Checkpoint base .pt (default <work_dir>/out/millm_sft_fp16.pt; 'chat' es alias).",
    )
    parser.add_argument(
        "--data",
        default="",
        help="Ruta JSONL de pares {prompt, chosen, rejected} (default <work_dir>/data/dpo_preferencias_es.jsonl si existe).",
    )
    parser.add_argument(
        "--use_builtin",
        action="store_true",
        help="Omite --data para usar el starter set interno de millm_studio/train_dpo.py.",
    )
    parser.add_argument("--steps", type=int, default=150, help="Pasos de DPO (default 150).")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate DPO (default 5e-6).")
    parser.add_argument("--beta", type=float, default=0.1, help="Parametro beta DPO (default 0.1).")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--out_name", default="millm_dpo_fp16.pt", help="Nombre del archivo dentro de out/.")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("34 - Alineacion de preferencias DPO en espanol")
    common.check_repo(args.dry_run)
    if args.steps < 1:
        common.fail("--steps debe ser >= 1.")
    if args.lr <= 0.0:
        common.fail("--lr debe ser > 0.")
    if args.beta <= 0.0:
        common.fail("--beta debe ser > 0.")
    if args.batch_size < 1 or args.grad_accum < 1:
        common.fail("--batch_size y --grad_accum deben ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")
    if not str(args.out_name).strip():
        common.fail("--out_name no puede estar vacio.")

    work_dir = os.path.abspath(args.work_dir)
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    default_base = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    if not args.base_ckpt or args.base_ckpt == "chat":
        base_ckpt = default_base
    else:
        base_ckpt = os.path.abspath(args.base_ckpt)

    default_data = os.path.join(work_dir, "data", "dpo_preferencias_es.jsonl")
    selected_data = ""
    required = [tokenizer, base_ckpt]

    if args.use_builtin:
        if args.data:
            common.warn("Se ignora --data porque se paso --use_builtin.")
        print("Dataset DPO: starter set interno de train_dpo.py (--use_builtin).")
    elif args.data:
        selected_data = os.path.abspath(args.data)
        required.append(selected_data)
        print(f"Dataset DPO (explicito): {selected_data}")
    elif os.path.isfile(default_data):
        selected_data = default_data
        required.append(selected_data)
        print(f"Dataset DPO (receta 33): {selected_data} ({common.count_lines(selected_data):,} pares)")
    else:
        print(f"AVISO: no existe {default_data}; se usara el starter set interno de train_dpo.py.")
        if args.dry_run:
            print("[dry-run] Para entrenar con >= 120 pares en espanol, corre antes 33_datos_preferencias_dpo_es.py.")

    common.require_paths(
        required,
        args.dry_run,
        hint="Verifica --work_dir (tokenizer.json y out/millm_sft_fp16.pt) o corre 33_datos_preferencias_dpo_es.py.",
    )

    out_pt = os.path.join(work_dir, "out", args.out_name)
    print(f"Base ckpt: {base_ckpt} ({common.file_size_mb(base_ckpt):.1f} MB)")
    print(
        f"DPO: steps={args.steps} | lr={args.lr:g} | beta={args.beta:g} | "
        f"batch={args.batch_size} x grad_accum={args.grad_accum} | dtype={args.dtype}"
    )
    print(f"Export: {out_pt} (fragmentos <= {args.chunk_mb} MB)")

    cmd = [
        "dpo",
        "--work_dir", work_dir,
        "--base_ckpt", base_ckpt,
    ]
    if selected_data:
        cmd.extend(["--data", selected_data])
    cmd.extend([
        "--steps", str(args.steps),
        "--lr", str(args.lr),
        "--beta", str(args.beta),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--dtype", str(args.dtype),
        "--out_name", str(args.out_name),
        "--chunk_mb", str(args.chunk_mb),
    ])

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, args.out_name)
        print("")
        print("Siguiente paso recomendado: 38_eval_golden_y_val_bpb.py (Release Gate) o 39_exportar_release_hf_ollama.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
