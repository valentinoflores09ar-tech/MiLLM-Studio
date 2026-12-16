#!/usr/bin/env python3
"""15 - Ablacion de learning rate: barrido de lr AdamW (3e-4, 6e-4, 1.2e-3) con Muon escalado.

Objetivo:
    Comparar tres learning rates de pre-entrenamiento (400 pasos cada uno, mismo
    presupuesto y datos) en /content/millm_abl_lr/<tag>:
      - lr=3e-4  -> muon_lr=0.01   | min_lr=3e-5
      - lr=6e-4  -> muon_lr=0.02   | min_lr=6e-5   (receta base)
      - lr=1.2e-3 -> muon_lr=0.04  | min_lr=1.2e-4
    muon_lr escala proporcionalmente (0.02 * lr / 6e-4) y min_lr = lr / 10.

Base requerida:
    <source_work_dir>/data/pretrain_tokens.bin y tokenizer.json (receta 02).

Salida:
    /content/millm_abl_lr/lr_<tag>/out/millm_pretrain_fp16.pt por cada lr.

Costo aproximado T4:
    10-15 minutos por corrida (400 pasos); ~30-45 minutos en total.

Orden recomendado:
    Paso 15 de 20. Despues de 02 (independiente de 13/14).

Uso:
    python3 /content/training_scripts/15_ablacion_lr.py [--lrs 3e-4 6e-4 1.2e-3] [--steps 400] [--dry_run]
"""

import os

import _common as common


def lr_tag(lr):
    return "lr_" + ("%g" % lr).replace(".", "p")


def pretrain_cmd(work_dir, steps, lr, muon_lr, min_lr, warmup_steps, chunk_mb):
    return [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", "muon",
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
        "--save_every", str(max(1, steps // 2)),
        "--log_every", "50",
        "--chunk_mb", str(chunk_mb),
    ]


def main():
    common.utf8_stdout()
    parser = common.make_parser("15 - Ablacion de learning rate (barrido Muon+AdamW, 400 pasos por lr).")
    parser.add_argument("--work_dir", default="/content/millm_abl_lr", help="Carpeta raiz del barrido.")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base de datos/tokenizer (02).")
    parser.add_argument("--lrs", nargs="+", default=["3e-4", "6e-4", "1.2e-3"], help="Learning rates AdamW a probar.")
    parser.add_argument("--steps", type=int, default=400, help="Pasos por corrida (default 400).")
    parser.add_argument("--chunk_mb", type=int, default=0, help="0 = sin .partN (default en ablaciones).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("15 - Ablacion de learning rate (barrido)")
    common.check_repo(args.dry_run)
    if args.steps < 1:
        common.fail("--steps debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")
    try:
        lrs = [float(item) for item in args.lrs]
    except ValueError:
        common.fail("--lrs debe ser una lista de numeros, por ejemplo: --lrs 3e-4 6e-4 1.2e-3")
    if any(lr <= 0 for lr in lrs):
        common.fail("todos los --lrs deben ser > 0.")

    source_work_dir = os.path.abspath(args.source_work_dir)
    root_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(source_work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    common.require_paths([tokens_bin, tokenizer], args.dry_run, hint="Corre 02_datos_base_es.py primero.")

    warmup = max(10, min(50, args.steps // 8))
    runs = []
    for lr in lrs:
        muon_lr = 0.02 * (lr / 6e-4)
        min_lr = lr / 10.0
        tag = lr_tag(lr)
        runs.append((lr, muon_lr, min_lr, tag))

    print(f"Pasos por corrida: {args.steps} | warmup {warmup} | chunk_mb {args.chunk_mb}")
    print("Corridas planificadas:")
    for lr, muon_lr, min_lr, tag in runs:
        print(f"  - {tag}: lr={lr:g} | muon_lr={muon_lr:g} | min_lr={min_lr:g} -> {os.path.join(root_dir, tag, 'out', 'millm_pretrain_fp16.pt')}")

    for lr, muon_lr, min_lr, tag in runs:
        run_dir = os.path.join(root_dir, tag)
        print("\n" + "-" * 72)
        print(f"Corrida {tag} (lr={lr:g}, muon_lr={muon_lr:g}, min_lr={min_lr:g})")
        print("-" * 72)
        common.prepare_specialist_work_dir(run_dir, source_work_dir, dry_run=args.dry_run, link_data=True, link_pretrain=False)
        common.reset_checkpoint(run_dir, common.RESUME_PRETRAIN, args.dry_run)
        common.run_millm(pretrain_cmd(run_dir, args.steps, lr, muon_lr, min_lr, warmup, args.chunk_mb), args.dry_run)
        if not args.dry_run:
            common.report_artifact(os.path.join(run_dir, "out", "millm_pretrain_fp16.pt"), f"abl_{tag}_fp16.pt")

    print("")
    print("Para comparar en eval (perfil general):")
    ckpts = " ".join(os.path.join(root_dir, tag, "out", "millm_pretrain_fp16.pt") for _, _, _, tag in runs)
    print("  python3 /content/training_scripts/16_eval_comparativo.py \\")
    print(f"      --ckpts {ckpts} --out_md /content/reportes/eval_abl_lr.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
