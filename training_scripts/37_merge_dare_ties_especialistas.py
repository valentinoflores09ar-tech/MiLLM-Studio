#!/usr/bin/env python3
"""37 - Fusion DARE-TIES de especialistas BTM (Drop And REscale + TIES-Merging).

Objetivo:
    Combinar ramas especialistas entrenadas desde un mismo checkpoint base
    mediante `millm_studio merge --method dare_ties`: primero aplica mascara
    aleatoria Bernoulli(1 - drop_rate) con reescalado 1/(1 - drop_rate) sobre
    los deltas (DARE) para reducir interferencia entre ramas, y luego ejecuta
    TIES (Trim top-k por --density, signo mayoritario y media disjunta por --scales).
    Soporta nombres logicos BTM (base, chat, code1, code2, reason, reason_corto,
    reason_largo, knowledge, writing) o rutas directas a .pt/.safetensors.

Base requerida:
    Checkpoint --base (default token 'base' -> millm_pretrain_fp16.pt) y ramas
    especialistas en --work_dir (alias --models_dir) o rutas directas.

Salida:
    <out> (default <work_dir>/millm_final_dare_ties_fp16.pt) + .partN si --chunk_mb > 0.

Costo aproximado:
    Receta LOCAL (NumPy puro float32 tensor-a-tensor): ~25-75s en 53.5M.
    AVISO RAM: en PC de 4 GB entra comodo 53.5M; para 120M-250M correr en Colab
    o equipo con 8-16 GB de RAM.

Orden recomendado:
    Paso 37 de 40. Alternativa recomendada a 36_merge_ties_especialistas.py.
    Antes de 34_dpo_alineacion_es.py o 38_eval_golden_y_val_bpb.py.

Uso:
    python3 training_scripts/37_merge_dare_ties_especialistas.py --work_dir ./modelos_locales [--dry_run]
    python3 training_scripts/37_merge_dare_ties_especialistas.py --work_dir ./modelos_locales --ckpts chat code1 code2 reason knowledge writing --drop_rate 0.3 --dry_run
"""

import math
import os
from typing import Dict, List

import _common as common


EXTRA_ARTIFACTS: Dict[str, tuple] = {
    "knowledge": ("millm_knowledge", "out/millm_sft_fp16.pt"),
    "writing": ("millm_writing", "out/millm_sft_fp16.pt"),
}

EXTRA_LOCAL_NAMES: Dict[str, str] = {
    "knowledge": "millm_knowledge_sft_fp16.pt",
    "writing": "millm_writing_sft_fp16.pt",
}

DEFAULT_SCALES_BY_TOKEN: Dict[str, float] = {
    "chat": 0.45,
    "code1": 0.35,
    "code2": 0.35,
    "reason": 0.25,
    "reason_largo": 0.25,
    "reason_corto": 0.25,
    "knowledge": 0.30,
    "writing": 0.30,
}


def resolve_btm_ckpt(token: str, work_dir: str) -> str:
    """Resuelve token BTM (planos locales o subcarpetas Colab) o ruta directa."""
    if os.path.exists(token):
        return os.path.abspath(token)
    if token in common.ARTIFACTS:
        sub, rel = common.ARTIFACTS[token]
        colab_candidate = os.path.join(work_dir, sub, rel)
        if os.path.exists(colab_candidate):
            return colab_candidate
    if token in EXTRA_ARTIFACTS:
        sub, rel = EXTRA_ARTIFACTS[token]
        colab_candidate = os.path.join(work_dir, sub, rel)
        if os.path.exists(colab_candidate):
            return colab_candidate
    if token in EXTRA_LOCAL_NAMES:
        return os.path.join(work_dir, EXTRA_LOCAL_NAMES[token])
    return common.resolve_local_ckpt(token, work_dir)


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("37 - Fusion DARE-TIES de especialistas BTM.")
    parser.add_argument(
        "--work_dir",
        "--models_dir",
        dest="work_dir",
        default=".",
        help="Carpeta con checkpoints locales o raiz Colab con subcarpetas de ramas (default .).",
    )
    parser.add_argument(
        "--base",
        default="base",
        help="Checkpoint base: token ('base') o ruta a .pt/.safetensors (obligatorio para DARE-TIES).",
    )
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=["chat", "code1", "code2", "reason"],
        help="Tokens BTM (chat, code1, code2, reason, knowledge, writing, ...) o rutas a checkpoints.",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        default=None,
        help="Escalas >= 0 por rama (mismo largo que --ckpts; si se omite, asigna defaults por token).",
    )
    parser.add_argument("--density", type=float, default=0.5, help="Fraccion top-k de magnitud a conservar (0 < density <= 1).")
    parser.add_argument("--drop_rate", type=float, default=0.3, help="Tasa de descarte Bernoulli en DARE (0 <= drop_rate < 1).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla deterministica RNG para DARE-TIES.")
    parser.add_argument("--out", default="millm_final_dare_ties_fp16.pt", help="Archivo de salida (relativo a --work_dir si no es absoluto).")
    parser.add_argument("--chunk_mb", type=int, default=0, help="MB maximos por archivo .partN (default 0 = sin fragmentos).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("37 - Fusion DARE-TIES de especialistas (merge dare_ties)")
    common.check_repo(args.dry_run)
    if len(args.ckpts) < 1:
        common.fail("Hace falta al menos 1 especialista en --ckpts.")
    if not math.isfinite(args.density) or args.density <= 0.0 or args.density > 1.0:
        common.fail("--density debe estar en (0, 1].")
    if not math.isfinite(args.drop_rate) or args.drop_rate < 0.0 or args.drop_rate >= 1.0:
        common.fail("--drop_rate debe estar en [0, 1).")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    if args.scales is None:
        scales = [DEFAULT_SCALES_BY_TOKEN.get(tok, 0.30) for tok in args.ckpts]
    else:
        if len(args.scales) != len(args.ckpts):
            common.fail(
                f"--scales tiene {len(args.scales)} valores y --ckpts {len(args.ckpts)} entradas; deben coincidir."
            )
        try:
            scales = [float(item) for item in args.scales]
        except ValueError:
            common.fail("--scales debe ser una lista numerica, por ejemplo: --scales 0.45 0.35 0.35 0.25")
        if any((not math.isfinite(s)) or s < 0.0 for s in scales):
            common.fail("Todas las escalas para DARE-TIES deben ser finitas y >= 0.")

    models_dir = os.path.abspath(args.work_dir)
    base_path = resolve_btm_ckpt(args.base, models_dir)
    ckpt_paths: List[str] = [resolve_btm_ckpt(tok, models_dir) for tok in args.ckpts]
    out_path = args.out if os.path.isabs(args.out) else os.path.join(models_dir, args.out)

    missing = [p for p in [base_path] + ckpt_paths if not os.path.exists(p)]
    if missing:
        if args.dry_run:
            print("[dry-run] Aviso: faltarian estos checkpoints:")
            for p in missing:
                print(f"    - {p}")
        else:
            common.fail(
                "Faltan checkpoints para DARE-TIES:\n  - "
                + "\n  - ".join(missing)
                + f"\nRevisa --base, --ckpts y --work_dir ({models_dir})."
            )

    print("AVISO RAM: en PC de 4 GB entra 53.5M (NumPy float32); para 120M-250M correr en Colab o equipo de 8-16 GB.")
    print(f"Carpeta de modelos: {models_dir}")
    print(f"  - base    : {args.base} -> {base_path}")
    for tok, path, sc in zip(args.ckpts, ckpt_paths, scales):
        print(f"  - {tok:<8}: {path} (escala {sc:g})")
    print(
        f"Parametros DARE-TIES: density={args.density:g} | drop_rate={args.drop_rate:g} | "
        f"seed={args.seed} | salida={out_path} | chunk_mb={args.chunk_mb}"
    )

    cmd = [
        "merge",
        "--method", "dare_ties",
        "--base", base_path,
        "--ckpts",
    ] + ckpt_paths + [
        "--scales",
    ] + [str(s) for s in scales] + [
        "--density", str(args.density),
        "--drop_rate", str(args.drop_rate),
        "--seed", str(args.seed),
        "--out", out_path,
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_path, os.path.basename(out_path))
        print("")
        print("Siguiente paso recomendado: alinear con 34_dpo_alineacion_es.py o evaluar con 38_eval_golden_y_val_bpb.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
