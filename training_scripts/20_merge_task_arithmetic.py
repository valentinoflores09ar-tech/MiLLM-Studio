#!/usr/bin/env python3
"""20 - Fusion task arithmetic: base + suma ponderada de tareas (chat, code1, code2, razon).

Objetivo:
    Aplicar `millm_studio merge --method task_arithmetic`:
        resultado = base + sum_i scales[i] * (ckpt_i - base)
    con base = millm_pretrain_fp16.pt, las ramas chat, code1, code2 y razon (largo),
    y escalas por defecto 0.50, 0.40, 0.40, 0.25.

    OJO con el doble conteo de chat: razon (reason_largo) se entreno desde el chat
    SFT, asi que su delta ya incluye parte del cambio de chat. Por eso scale de
    chat (0.50) es mayor que el de razon (0.25): baja el scale de chat si notas
    sobre-ajuste conversacional, o subi razon si queres mas trazas de pensamiento.

Base requerida:
    Los .pt locales en --work_dir (alias --models_dir):
      base   -> millm_pretrain_fp16.pt
      chat   -> millm_sft_fp16.pt
      code1  -> millm_code_sft_fp16.pt
      code2  -> millm_code_grpo_fp16.pt
      reason -> millm_reason_largo_fp16.pt
    o rutas absolutas a .pt en --base / --ckpts.

Salida:
    <out> (default <work_dir>/millm_final_ta_fp16.pt) + .partN <= --chunk_mb MB.

Costo aproximado T4:
    Receta LOCAL (PC con NumPy; no requiere torch ni GPU): ~10-30 segundos.

Orden recomendado:
    Paso 20 de 20. Es la ultima receta; comparar su salida con 18 (linear) y 19 (slerp).

Uso (PC):
    python3 training_scripts/20_merge_task_arithmetic.py --work_dir ./modelos_locales
    python3 training_scripts/20_merge_task_arithmetic.py --work_dir ./modelos_locales --scales 0.4 0.35 0.35 0.3 --out millm_final_ta_v2_fp16.pt
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("20 - Fusion task arithmetic (merge --method task_arithmetic).")
    parser.add_argument("--work_dir", "--models_dir", dest="work_dir", default=".", help="Carpeta donde estan los .pt locales (default .).")
    parser.add_argument("--base", default="base", help="Checkpoint base: token (base) o ruta a .pt (obligatorio para task arithmetic).")
    parser.add_argument("--ckpts", nargs="+", default=["chat", "code1", "code2", "reason"], help="Ramas a sumar (tokens o rutas a .pt).")
    parser.add_argument("--scales", nargs="+", default=["0.50", "0.40", "0.40", "0.25"], help="Escala por rama (mismo orden que --ckpts).")
    parser.add_argument("--out", default="millm_final_ta_fp16.pt", help="Archivo de salida (relativo a --work_dir si no es absoluto).")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("20 - Fusion task arithmetic (merge task_arithmetic)")
    common.check_repo(args.dry_run)
    if len(args.ckpts) < 1:
        common.fail("hace falta al menos 1 rama en --ckpts.")
    if len(args.scales) != len(args.ckpts):
        common.fail(f"--scales tiene {len(args.scales)} valores y --ckpts {len(args.ckpts)} entradas; deben coincidir.")
    try:
        scales = [float(item) for item in args.scales]
    except ValueError:
        common.fail("--scales debe ser una lista de numeros, por ejemplo: --scales 0.50 0.40 0.40 0.25")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    models_dir = os.path.abspath(args.work_dir)
    base_path = common.resolve_local_ckpt(args.base, models_dir)
    if not os.path.exists(base_path):
        if args.dry_run:
            print(f"[dry-run] Aviso: faltaria el base {base_path}")
        else:
            common.fail(f"no existe el checkpoint base: {base_path}. Revisa --base y --work_dir.")
    paths = common.resolve_local_ckpts(args.ckpts, models_dir, args.dry_run)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(models_dir, args.out)

    print(f"Carpeta de modelos: {models_dir}")
    print(f"  - base: {args.base} -> {os.path.basename(base_path)}")
    for token, path, scale in zip(args.ckpts, paths, scales):
        print(f"  - {token} -> {os.path.basename(path)} (escala {scale:g})")
    print(f"Salida: {out_path} (fragmentos <= {args.chunk_mb} MB)")
    print("Recorda: reason parte de chat SFT; su delta ya incluye el cambio de chat (doble conteo intencional).")
    print("Nota: esta receta es LOCAL (NumPy); si la corres en Colab, pasa --work_dir /content y rutas/planas o absolutas.")

    cmd = [
        "merge", "--method", "task_arithmetic",
        "--base", base_path,
        "--ckpts",
    ] + paths + [
        "--scales",
    ] + [str(s) for s in scales] + [
        "--out", out_path,
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_path, os.path.basename(out_path))
        print("")
        print("Compara linear (18), slerp (19) y task arithmetic (20) con 16_eval_comparativo.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
