#!/usr/bin/env python3
"""13 - Ablacion de optimizador: Muon+AdamW (control) vs AdamW puro (800 pasos c/u).

Objetivo:
    Medir el aporte del optimizador Muon en el pre-entrenamiento. Corre dos
    entrenamientos identicos de 800 pasos desde cero (misma semilla, datos,
    arquitectura y schedule, chunk_mb=0):
      - Control Muon+AdamW  -> /content/millm_abl_muon/out/millm_pretrain_fp16.pt
      - Variante AdamW puro -> /content/millm_abl_adamw/out/millm_pretrain_fp16.pt
    Luego se comparan con 16_eval_comparativo.py pasando las rutas absolutas de
    ambos checkpoints en --ckpts. El control se reutiliza en las recetas 14 y 15.

Base requerida:
    <source_work_dir>/data/pretrain_tokens.bin y tokenizer.json (receta 02).

Salida:
    /content/millm_abl_muon/out/millm_pretrain_fp16.pt (control, se omite si ya existe)
    /content/millm_abl_adamw/out/millm_pretrain_fp16.pt (variante)

Costo aproximado T4:
    15-25 minutos por corrida (800 pasos x 32.768 tokens/paso).

Orden recomendado:
    Paso 13 de 20. En paralelo con 02/05; puede correr una sola vez antes de 14 y 15.

Uso:
    python3 /content/training_scripts/13_ablacion_adamw.py [--steps 800] [--skip_control] [--dry_run]
"""

import os

import _common as common


def pretrain_cmd(work_dir, steps, optimizer, lr, muon_lr, min_lr, warmup_steps, chunk_mb):
    return [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", optimizer,
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", "16384",
        "--hidden_size", "640",
        "--num_layers", "10",
        "--target_steps", str(steps),
        "--total_steps", str(steps),
        "--batch_size", "16",
        "--grad_accum", "4",
        "--seq_len", "512",
        "--lr", str(lr),
        "--muon_lr", str(muon_lr),
        "--min_lr", str(min_lr),
        "--warmup_steps", str(warmup_steps),
        "--save_every", str(max(1, steps // 4)),
        "--log_every", "50",
        "--chunk_mb", str(chunk_mb),
    ]


def main():
    common.utf8_stdout()
    parser = common.make_parser("13 - Ablacion Muon vs AdamW (800 pasos cada uno).")
    parser.add_argument("--work_dir", default="/content/millm_abl_adamw", help="Work_dir de la variante AdamW.")
    parser.add_argument("--control_dir", default="/content/millm_abl_muon", help="Work_dir del control Muon+AdamW.")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base de datos/tokenizer (02).")
    parser.add_argument("--steps", type=int, default=800, help="Pasos de cada corrida (default 800).")
    parser.add_argument("--chunk_mb", type=int, default=0, help="0 = sin .partN (default en ablaciones).")
    parser.add_argument("--skip_control", action="store_true", help="No corre el control Muon (solo la variante AdamW).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("13 - Ablacion AdamW puro vs Muon+AdamW (control)")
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

    lr = 6e-4
    muon_lr = 0.02
    min_lr = 6e-5
    warmup = max(10, min(50, args.steps // 8))

    control_ckpt = os.path.join(control_dir, "out", "millm_pretrain_fp16.pt")
    variant_ckpt = os.path.join(variant_dir, "out", "millm_pretrain_fp16.pt")
    print(f"Control Muon+AdamW: {control_dir} -> out/millm_pretrain_fp16.pt | lr={lr:g} muon_lr={muon_lr:g} min_lr={min_lr:g}")
    print(f"Variante AdamW puro: {variant_dir} -> out/millm_pretrain_fp16.pt | lr={lr:g} min_lr={min_lr:g} (muon_lr se ignora)")
    print(f"Pasos por corrida: {args.steps} | warmup {warmup} | chunk_mb {args.chunk_mb}")

    # --- Control Muon ---
    if args.skip_control:
        print("\n[control] omitido por --skip_control.")
    elif os.path.exists(control_ckpt) and not args.dry_run:
        print(f"\n[control] ya existe {control_ckpt}; se reutiliza sin re-entrenar.")
    else:
        print("\n[control] preparando work_dir y corriendo Muon+AdamW...")
        common.prepare_specialist_work_dir(control_dir, source_work_dir, dry_run=args.dry_run, link_data=True, link_pretrain=False)
        common.reset_checkpoint(control_dir, common.RESUME_PRETRAIN, args.dry_run)
        common.run_millm(
            pretrain_cmd(control_dir, args.steps, "muon", lr, muon_lr, min_lr, warmup, args.chunk_mb),
            args.dry_run,
        )

    # --- Variante AdamW puro ---
    print("\n[variante] preparando work_dir y corriendo AdamW puro...")
    common.prepare_specialist_work_dir(variant_dir, source_work_dir, dry_run=args.dry_run, link_data=True, link_pretrain=False)
    common.reset_checkpoint(variant_dir, common.RESUME_PRETRAIN, args.dry_run)
    common.run_millm(
        pretrain_cmd(variant_dir, args.steps, "adamw", lr, muon_lr, min_lr, warmup, args.chunk_mb),
        args.dry_run,
    )

    if not args.dry_run:
        print("")
        common.report_artifact(control_ckpt, "abl_muon_control_fp16.pt")
        common.report_artifact(variant_ckpt, "abl_adamw_fp16.pt")
    print("")
    print("Para comparar en eval (perfil general):")
    print("  python3 /content/training_scripts/16_eval_comparativo.py \\")
    print(f"      --ckpts {control_ckpt} {variant_ckpt} --out_md /content/reportes/eval_abl_adamw.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
