#!/usr/bin/env python3
"""14 - Ablacion de arquitectura: sin QK-Norm y sin z-Loss vs control Muon (/content/millm_abl_muon).

Objetivo:
    Medir el aporte de QK-Norm y z-Loss en el pre-entrenamiento. Corre una variante
    de 800 pasos identica al control de la receta 13 (mismo presupuesto, semilla y
    schedule) pero con --use_qk_norm 0 --z_loss 0, en /content/millm_abl_sin_qknorm.
    El control (/content/millm_abl_muon) se reutiliza si ya existe; si no, se entrena.

Base requerida:
    <source_work_dir>/data/pretrain_tokens.bin y tokenizer.json (receta 02).

Salida:
    /content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt (variante)
    /content/millm_abl_muon/out/millm_pretrain_fp16.pt (control, si faltaba)

Costo aproximado T4:
    15-25 minutos (variante); +15-25 minutos si tiene que entrenar el control.

Orden recomendado:
    Paso 14 de 20. Despues de 13 (o en lugar de 13 si solo te interesa esta ablacion).

Uso:
    python3 /content/training_scripts/14_ablacion_sin_qknorm_zloss.py [--steps 800] [--dry_run]
"""

import os

import _common as common


def pretrain_cmd(work_dir, steps, use_qk_norm, z_loss, chunk_mb):
    return [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--use_qk_norm", str(use_qk_norm),
        "--z_loss", str(z_loss),
        "--vocab_size", "16384",
        "--hidden_size", "640",
        "--num_layers", "10",
        "--target_steps", str(steps),
        "--total_steps", str(steps),
        "--batch_size", "16",
        "--grad_accum", "4",
        "--seq_len", "512",
        "--lr", "0.0006",
        "--muon_lr", "0.02",
        "--min_lr", "6e-5",
        "--warmup_steps", str(max(10, min(50, steps // 8))),
        "--save_every", str(max(1, steps // 4)),
        "--log_every", "50",
        "--chunk_mb", str(chunk_mb),
    ]


def main():
    common.utf8_stdout()
    parser = common.make_parser("14 - Ablacion sin QK-Norm y sin z-Loss (800 pasos vs control Muon).")
    parser.add_argument("--work_dir", default="/content/millm_abl_sin_qknorm", help="Work_dir de la variante sin QK-Norm/z-Loss.")
    parser.add_argument("--control_dir", default="/content/millm_abl_muon", help="Work_dir del control Muon (receta 13).")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base de datos/tokenizer (02).")
    parser.add_argument("--steps", type=int, default=800, help="Pasos (default 800, igual que el control).")
    parser.add_argument("--chunk_mb", type=int, default=0, help="0 = sin .partN (default en ablaciones).")
    parser.add_argument("--skip_control", action="store_true", help="No entrena el control aunque falte.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("14 - Ablacion sin QK-Norm + sin z-Loss")
    common.check_repo(args.dry_run)
    if args.steps < 1:
        common.fail("--steps debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    source_work_dir = os.path.abspath(args.source_work_dir)
    control_dir = os.path.abspath(args.control_dir)
    variant_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(source_work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    common.require_paths([tokens_bin, tokenizer], args.dry_run, hint="Corre 02_datos_base_es.py primero.")

    control_ckpt = os.path.join(control_dir, "out", "millm_pretrain_fp16.pt")
    variant_ckpt = os.path.join(variant_dir, "out", "millm_pretrain_fp16.pt")
    print(f"Control: {control_dir} (use_qk_norm=1, z_loss=1e-4, Muon+AdamW, {args.steps} pasos)")
    print(f"Variante: {variant_dir} (use_qk_norm=0, z_loss=0, Muon+AdamW, {args.steps} pasos)")

    if args.skip_control:
        print("\n[control] omitido por --skip_control.")
    elif os.path.exists(control_ckpt) and not args.dry_run:
        print(f"\n[control] ya existe {control_ckpt}; se reutiliza.")
    else:
        print("\n[control] preparando work_dir y corriendo control Muon...")
        common.prepare_specialist_work_dir(control_dir, source_work_dir, dry_run=args.dry_run, link_data=True, link_pretrain=False)
        common.reset_checkpoint(control_dir, common.RESUME_PRETRAIN, args.dry_run)
        common.run_millm(pretrain_cmd(control_dir, args.steps, 1, "1e-4", args.chunk_mb), args.dry_run)

    print("\n[variante] preparando work_dir y corriendo sin QK-Norm ni z-Loss...")
    common.prepare_specialist_work_dir(variant_dir, source_work_dir, dry_run=args.dry_run, link_data=True, link_pretrain=False)
    common.reset_checkpoint(variant_dir, common.RESUME_PRETRAIN, args.dry_run)
    common.run_millm(pretrain_cmd(variant_dir, args.steps, 0, "0", args.chunk_mb), args.dry_run)

    if not args.dry_run:
        print("")
        common.report_artifact(control_ckpt, "abl_muon_control_fp16.pt")
        common.report_artifact(variant_ckpt, "abl_sin_qknorm_fp16.pt")
    print("")
    print("Para comparar en eval (perfil general):")
    print("  python3 /content/training_scripts/16_eval_comparativo.py \\")
    print(f"      --ckpts {control_ckpt} {variant_ckpt} --out_md /content/reportes/eval_abl_qknorm_zloss.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
