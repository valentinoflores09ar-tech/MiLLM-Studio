#!/usr/bin/env python3
"""29 - Pre-entrenamiento MiLLM-ES 250M (246,982,016 params, 2048 ctx, A100 bf16).

Objetivo:
    Entrenar desde cero el modelo grande MiLLM-ES 250M (246,982,016 parametros:
    vocab=32000, hidden=1024, 19 capas, 16 cabezas Q, 4 cabezas KV, SwiGLU 2816,
    seq_len=2048, rope_theta=100000, Muon + AdamW, QK-Norm, z-Loss=1e-4, bf16,
    gradient checkpointing, eval held-out y metrics.jsonl) en tramos reanudables.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin y <work_dir>/tokenizer.json con vocab_size=32000
    (generados con 25_datos_v2_heldout_es.py --vocab_size 32000 o 27_tokenizer_bpe_custom.py --preset 32k).
    HARDWARE: requiere GPU A100 (40/80 GB VRAM) y 8-16 GB de RAM para merge fp32
    (NO entra en PCs de 4 GB de RAM para merge fp32).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/out/metrics.jsonl
    <work_dir>/checkpoints/pretrain_resume.pt

Costo aproximado A100:
    Requiere A100 (40/80 GB VRAM): ~2-3 h por tramo de 5.000 pasos en bf16 + --compile.
    Para merge fp32 local requiere 8-16 GB de RAM (no entra en 4 GB de RAM).

Orden recomendado:
    Paso 29 de 40. Despues de 25 (--vocab_size 32000) o 27 (--preset 32k).
    Antes de 32_sft_lora_eficiente.py o export GGUF/Safetensors.

Uso:
    python3 training_scripts/29_pretrain_250m_es.py --work_dir /content/mi_llm_250m --compile --dry_run
"""

import os

import _common as common


PARAMS_250M = 246_982_016


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("29 - Pre-entrenamiento MiLLM-ES 250M (246,982,016 params, requiere A100).")
    parser.add_argument("--work_dir", default="/content/mi_llm_250m", help="Work_dir base 250M.")
    parser.add_argument("--target_steps", type=int, default=5000, help="Pasos objetivo de esta corrida.")
    parser.add_argument("--total_steps", type=int, default=30000, help="Horizonte del cosine schedule.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--rope_theta", type=float, default=100000.0)
    parser.add_argument("--lr", type=float, default=3e-4, help="LR de AdamW.")
    parser.add_argument("--muon_lr", type=float, default=0.012, help="LR de Muon.")
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=400)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=500, help="Evaluar held-out cada N pasos (0 = off).")
    parser.add_argument("--eval_blocks", type=int, default=32, help="Bloques maximos en evaluacion held-out.")
    parser.add_argument("--metrics_out", default="", help="JSONL de metricas (default <work_dir>/out/metrics.jsonl).")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (0 = sin .partN).")
    parser.add_argument("--init_from", default=None, help="Checkpoint .pt opcional para inicializar pesos.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile en A100.")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt antes de iniciar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"29 - Pre-entrenamiento MiLLM-ES 250M ({PARAMS_250M:,} params)")
    common.check_repo(args.dry_run)
    if args.target_steps < 1:
        common.fail("--target_steps debe ser >= 1.")
    if args.total_steps < args.target_steps:
        common.fail("--total_steps debe ser >= --target_steps.")
    if args.eval_every < 0:
        common.fail("--eval_every debe ser >= 0.")
    if args.eval_blocks < 1:
        common.fail("--eval_blocks debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    out_pt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    metrics_out = os.path.abspath(args.metrics_out) if args.metrics_out else os.path.join(work_dir, "out", "metrics.jsonl")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_PRETRAIN)

    common.require_paths(
        [tokens_bin, tokenizer],
        args.dry_run,
        hint="Genera el dataset con vocab_size=32000 (receta 25 --vocab_size 32000 o 27 --preset 32k).",
    )
    if args.init_from:
        common.require_paths([args.init_from], args.dry_run, hint="Revisa la ruta pasada en --init_from.")

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"Se reanudara desde {resume_path} ({common.file_size_mb(resume_path):.1f} MB).")
    else:
        print("No hay checkpoint previo: se entrena desde cero.")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"Tokens por paso: {tokens_per_step:,} | pasos: {args.target_steps:,} | total: {args.total_steps:,}")
    print(
        f"Modelo 250M ({PARAMS_250M:,} params): vocab=32000 hidden=1024 capas=19 heads=16 "
        f"kv_heads=4 ffn=2816 seq={args.seq_len} theta={args.rope_theta:g} dtype={args.dtype}"
    )
    print(
        "REQUISITOS DE HARDWARE: este modelo requiere GPU A100 para pre-entrenar y "
        "8-16 GB de RAM para merge fp32 (no entra en PCs de 4 GB de RAM para merge)."
    )

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", "32000",
        "--hidden_size", "1024",
        "--num_layers", "19",
        "--num_heads", "16",
        "--num_kv_heads", "4",
        "--intermediate_size", "2816",
        "--target_steps", str(args.target_steps),
        "--total_steps", str(args.total_steps),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--seq_len", str(args.seq_len),
        "--rope_theta", str(args.rope_theta),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--min_lr", str(args.min_lr),
        "--warmup_steps", str(args.warmup_steps),
        "--save_every", str(args.save_every),
        "--log_every", str(args.log_every),
        "--eval_every", str(args.eval_every),
        "--eval_blocks", str(args.eval_blocks),
        "--metrics_out", metrics_out,
        "--dtype", str(args.dtype),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")
    if args.init_from:
        cmd.extend(["--init_from", os.path.abspath(args.init_from)])

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Recorda: para merge fp32 de checkpoints 250M usa una maquina con 8-16 GB de RAM.")
        print("Siguiente paso recomendado: 32_sft_lora_eficiente.py o export GGUF/Safetensors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
