#!/usr/bin/env python3
"""18 - Fusion linear ponderada de las ramas (chat + code1 + code2 + razon) -> modelo final.

Objetivo:
    Combinar los checkpoints de las ramas con `millm_studio merge --method linear`
    y pesos por checkpoint: por defecto chat 0.40, code1 0.25, code2 0.20 y
    razon (largo) 0.15. Los pesos se normalizan dentro de la CLI.

Base requerida:
    Los .pt locales en --work_dir (alias --models_dir) con los nombres planos:
      chat    -> millm_sft_fp16.pt
      code1   -> millm_code_sft_fp16.pt
      code2   -> millm_code_grpo_fp16.pt
      reason  -> millm_reason_largo_fp16.pt
      reason_corto -> millm_reason_corto_fp16.pt
      base    -> millm_pretrain_fp16.pt
    Tambien podes pasar rutas absolutas a .pt directamente en --ckpts.

Salida:
    <out> (default <work_dir>/millm_final_linear_fp16.pt) + .partN <= --chunk_mb MB.

Costo aproximado T4:
    Receta LOCAL (PC con Python + NumPy; no requiere torch ni GPU): ~10-30 segundos.

Orden recomendado:
    Paso 18 de 20. Despues de 02-12 y de descargar los checkpoints a la PC.

Uso (PC):
    python3 training_scripts/18_merge_linear.py --work_dir ./modelos_locales
    python3 training_scripts/18_merge_linear.py --models_dir ./modelos_locales --weights 0.5 0.2 0.15 0.15
    python3 training_scripts/18_merge_linear.py --work_dir ./modelos_locales --ckpts chat code1 --weights 0.6 0.4 --out millm_chat_code.pt --dry_run
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("18 - Fusion linear ponderada (merge --method linear).")
    parser.add_argument("--work_dir", "--models_dir", dest="work_dir", default=".", help="Carpeta donde estan los .pt locales (default .).")
    parser.add_argument("--ckpts", nargs="+", default=["chat", "code1", "code2", "reason"], help="Tokens (chat, code1, code2, reason, base, reason_corto) o rutas a .pt.")
    parser.add_argument("--weights", nargs="+", default=["0.40", "0.25", "0.20", "0.15"], help="Pesos por checkpoint (mismo orden que --ckpts).")
    parser.add_argument("--out", default="millm_final_linear_fp16.pt", help="Archivo de salida (relativo a --work_dir si no es absoluto).")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("18 - Fusion linear de ramas (merge linear)")
    common.check_repo(args.dry_run)
    if len(args.ckpts) < 2:
        common.fail("hace falta al menos 2 checkpoints en --ckpts.")
    if len(args.weights) != len(args.ckpts):
        common.fail(f"--weights tiene {len(args.weights)} valores y --ckpts {len(args.ckpts)} entradas; deben coincidir.")
    try:
        weights = [float(item) for item in args.weights]
    except ValueError:
        common.fail("--weights debe ser una lista de numeros, por ejemplo: --weights 0.4 0.25 0.2 0.15")
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        common.fail("los pesos deben ser >= 0 y sumar mas que 0.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    models_dir = os.path.abspath(args.work_dir)
    paths = common.resolve_local_ckpts(args.ckpts, models_dir, args.dry_run)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(models_dir, args.out)

    print(f"Carpeta de modelos: {models_dir}")
    for token, path, weight in zip(args.ckpts, paths, weights):
        print(f"  - {token} -> {os.path.basename(path)} (peso {weight:g})")
    print(f"Salida: {out_path} (fragmentos <= {args.chunk_mb} MB)")
    print("Nota: esta receta es LOCAL (NumPy); si la corres en Colab, pasa --work_dir /content y rutas/planas o absolutas.")

    cmd = ["merge", "--method", "linear", "--ckpts"] + paths + ["--weights"] + [str(w) for w in weights] + ["--out", out_path, "--chunk_mb", str(args.chunk_mb)]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_path, os.path.basename(out_path))
        print("")
        print("Proba el modelo fusionado con `python -m millm_studio chat --mode local --model_dir <carpeta con tokenizer.json> --ckpt " + os.path.basename(out_path) + "`")
        print("o generalo con 16_eval_comparativo.py --ckpts " + out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
