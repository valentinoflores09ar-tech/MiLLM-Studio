#!/usr/bin/env python3
"""17 - Smoke test del pipeline completo con un modelo chico (hidden 256, 4 capas, seq 128).

Objetivo:
    Verificar de punta a punta que la CLI y los datos funcionan antes de gastar
    horas de T4: prepara /content/millm_smoke con enlaces a los datos base y corre
    pretrain (30 pasos) -> sft (10 pasos, 200 ejemplos) -> reason (10 pasos) ->
    grpo (2 pasos, grupo 2) -> eval local (2 prompts, 40 tokens). Usa chunk_mb=0
    (sin .partN) y un modelo diminuto; no sirve como modelo de produccion.

Base requerida:
    <source_work_dir>/tokenizer.json, data/pretrain_tokens.bin y data/sft_chat.jsonl (receta 02).

Salida:
    /content/millm_smoke/out/{millm_pretrain_fp16.pt, millm_sft_fp16.pt, millm_smoke_reason_fp16.pt, millm_grpo_fp16.pt}
    /content/millm_smoke/reporte_smoke.md

Costo aproximado T4:
    10-20 minutos (pipeline completo con modelo chico y muy pocos pasos).

Orden recomendado:
    Paso 17 de 20. Despues de 02; ideal antes de lanzar 05 y el resto.

Uso:
    python3 /content/training_scripts/17_smoke_test_pipeline.py [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("17 - Smoke test del pipeline (modelo chico, 30/10/10/2 pasos).")
    parser.add_argument("--work_dir", default="/content/millm_smoke", help="Work_dir del smoke test.")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base con datos y tokenizer (02).")
    parser.add_argument("--chunk_mb", type=int, default=0, help="Chunk MB para exports (default 0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("17 - Smoke test del pipeline (modelo chico)")
    common.check_repo(args.dry_run)
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    source_work_dir = os.path.abspath(args.source_work_dir)
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    tokens_bin = os.path.join(source_work_dir, "data", "pretrain_tokens.bin")
    sft_data = os.path.join(source_work_dir, "data", "sft_chat.jsonl")
    common.require_paths(
        [tokenizer, tokens_bin, sft_data],
        args.dry_run,
        hint="Corre 02_datos_base_es.py primero (el smoke test reutiliza tokens, SFT y tokenizer base).",
    )

    print("Configuracion smoke: hidden=256, layers=4, seq_len=128, vocab=16384, chunk_mb=%d" % args.chunk_mb)
    # Staging: tokenizer + data/ desde la base; sin pretrain enlazado (el smoke entrena desde cero).
    common.prepare_specialist_work_dir(work_dir, source_work_dir, dry_run=args.dry_run, link_data=True, link_pretrain=False)
    for name in (common.RESUME_PRETRAIN, common.RESUME_SFT):
        common.reset_checkpoint(work_dir, name, args.dry_run)

    pretrain_pt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    sft_pt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    reason_pt = os.path.join(work_dir, "out", "millm_smoke_reason_fp16.pt")
    grpo_pt = os.path.join(work_dir, "out", "millm_grpo_fp16.pt")
    report_md = os.path.join(work_dir, "reporte_smoke.md")

    steps = [
        ("1/5 Pretrain chico (30 pasos)", [
            "pretrain",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--use_qk_norm", "1",
            "--z_loss", "1e-4",
            "--vocab_size", "16384",
            "--hidden_size", "256",
            "--num_layers", "4",
            "--target_steps", "30",
            "--total_steps", "30",
            "--batch_size", "8",
            "--grad_accum", "1",
            "--seq_len", "128",
            "--lr", "6e-4",
            "--muon_lr", "0.02",
            "--min_lr", "6e-5",
            "--warmup_steps", "5",
            "--save_every", "30",
            "--log_every", "10",
            "--chunk_mb", str(args.chunk_mb),
        ]),
        ("2/5 SFT chico (10 pasos, 200 ejemplos)", [
            "sft",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--epochs", "1",
            "--batch_size", "4",
            "--grad_accum", "1",
            "--lr", "1e-4",
            "--muon_lr", "0.005",
            "--max_samples", "200",
            "--target_steps", "10",
            "--log_every", "5",
            "--save_every", "10",
            "--chunk_mb", str(args.chunk_mb),
        ]),
        ("3/5 Razonamiento chico (10 pasos)", [
            "reason",
            "--work_dir", work_dir,
            "--base_ckpt", sft_pt,
            "--out_name", "millm_smoke_reason_fp16.pt",
            "--steps", "10",
            "--batch_size", "2",
            "--grad_accum", "1",
            "--lr", "5e-5",
            "--think_weight", "2.0",
            "--chunk_mb", str(args.chunk_mb),
        ]),
        ("4/5 GRPO chico (2 pasos, grupo 2)", [
            "grpo",
            "--work_dir", work_dir,
            "--steps", "2",
            "--group_size", "2",
            "--lr", "1e-5",
            "--kl_beta", "0.04",
            "--verifier_timeout", "10",
            "--chunk_mb", str(args.chunk_mb),
        ]),
        ("5/5 Eval local chico (2 prompts, 40 tokens)", [
            "eval",
            "--mode", "local",
            "--model_dir", work_dir,
            "--ckpts", "millm_sft_fp16.pt", "millm_smoke_reason_fp16.pt",
            "--out_md", report_md,
            "--temperature", "0.7",
            "--top_p", "0.9",
            "--max_new_tokens", "40",
            "--repetition_penalty", "1.15",
            "--prompts", "Hola, quien sos?", "Escribi una funcion sumar(a, b) en Python.",
        ]),
    ]

    for title, cmd in steps:
        print("\n" + "=" * 72)
        print("SMOKE " + title)
        print("=" * 72, flush=True)
        common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        expected = [pretrain_pt, sft_pt, reason_pt, grpo_pt, report_md]
        missing = [p for p in expected if not os.path.exists(p)]
        print("")
        if missing:
            print("SMOKE TEST CON FALTANTES:")
            for path in missing:
                print(f"  - {path}")
            return 1
        print("SMOKE TEST OK: se generaron todos los artefactos del pipeline.")
        for path in expected:
            print(f"  - {path} ({common.file_size_mb(path):.2f} MB)")
    print("")
    print("Siguiente paso recomendado: si el smoke paso, lanzar 05_pretrain_base_53m.py con el modelo 53M.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
