#!/usr/bin/env python3
"""19 - Fusion SLERP entre dos ramas (por defecto chat SFT + especialista de codigo 1).

Objetivo:
    Interpolar esfericamente dos checkpoints con `millm_studio merge --method slerp`.
    Con --t 0.45 el resultado queda mas cerca de la segunda rama (code1). SLERP
    exige exactamente 2 checkpoints y suele dar mejores resultados que una media
    lineal cuando las ramas divergieron mucho (por ejemplo chat + code1).

Base requerida:
    Los .pt locales en --work_dir (alias --models_dir):
      chat  -> millm_sft_fp16.pt
      code1 -> millm_code_sft_fp16.pt
    o rutas absolutas a .pt en --ckpts.

Salida:
    <out> (default <work_dir>/millm_slerp_chat_code_fp16.pt) + .partN <= --chunk_mb MB.

Costo aproximado T4:
    Receta LOCAL (PC con NumPy; no requiere torch ni GPU): ~10-30 segundos.

Orden recomendado:
    Paso 19 de 20. Alternativa/complemento a 18 (linear) y 20 (task arithmetic).

Uso (PC):
    python3 training_scripts/19_merge_slerp.py --work_dir ./modelos_locales
    python3 training_scripts/19_merge_slerp.py --work_dir ./modelos_locales --ckpts chat code2 --t 0.5 --out millm_slerp_chat_code2.pt
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("19 - Fusion SLERP de 2 checkpoints (merge --method slerp).")
    parser.add_argument("--work_dir", "--models_dir", dest="work_dir", default=".", help="Carpeta donde estan los .pt locales (default .).")
    parser.add_argument("--ckpts", nargs="+", default=["chat", "code1"], help="Exactamente 2 tokens (chat, code1, code2, reason, base, reason_corto) o rutas a .pt.")
    parser.add_argument("--t", type=float, default=0.45, help="Factor de interpolacion 0..1 (default 0.45; mas cerca de la 2da rama).")
    parser.add_argument("--out", default="millm_slerp_chat_code_fp16.pt", help="Archivo de salida (relativo a --work_dir si no es absoluto).")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("19 - Fusion SLERP (merge slerp)")
    common.check_repo(args.dry_run)
    if len(args.ckpts) != 2:
        common.fail(f"SLERP exige exactamente 2 checkpoints en --ckpts (recibidos {len(args.ckpts)}).")
    if not (0.0 <= args.t <= 1.0):
        common.fail("--t debe estar entre 0 y 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    models_dir = os.path.abspath(args.work_dir)
    paths = common.resolve_local_ckpts(args.ckpts, models_dir, args.dry_run)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(models_dir, args.out)

    print(f"Carpeta de modelos: {models_dir}")
    print(f"  - rama A: {args.ckpts[0]} -> {os.path.basename(paths[0])}")
    print(f"  - rama B: {args.ckpts[1]} -> {os.path.basename(paths[1])}")
    print(f"  - t = {args.t:g} (0 = A puro, 1 = B puro)")
    print(f"Salida: {out_path} (fragmentos <= {args.chunk_mb} MB)")
    print("Nota: esta receta es LOCAL (NumPy); si la corres en Colab, pasa --work_dir /content y rutas/planas o absolutas.")

    cmd = ["merge", "--method", "slerp", "--ckpts", paths[0], paths[1], "--t", str(args.t), "--out", out_path, "--chunk_mb", str(args.chunk_mb)]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_path, os.path.basename(out_path))
        print("")
        print("Comparalo con el linear (18) usando 16_eval_comparativo.py y los perfiles general, codigo y razonamiento.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
