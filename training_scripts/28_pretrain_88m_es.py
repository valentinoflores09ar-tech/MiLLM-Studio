#!/usr/bin/env python3
"""28 - Pre-entrenamiento MiLLM-ES 88M (85,741,824 params, 1024 ctx, Muon + QK-Norm + z-Loss).

Objetivo:
    Entrenar desde cero el modelo equilibrado MiLLM-ES 88M (85,741,824 parametros:
    vocab=16384, hidden=768, 12 capas, 12 cabezas Q, 2 cabezas KV, SwiGLU 2048,
    seq_len=1024, rope_theta=100000, Muon + AdamW, QK-Norm, z-Loss=1e-4,
    gradient checkpointing, eval held-out y metrics.jsonl) en tramos reanudables.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin y <work_dir>/tokenizer.json (receta 02 o 25).
    Opcional: data/val_tokens.bin y data/val_meta.json para val_bpb en vivo.

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/out/metrics.jsonl
    <work_dir>/checkpoints/pretrain_resume.pt

Costo aproximado T4 / L4:
    T4 (fp16 + grad_checkpoint): ~3.5-5 h por tramo de 5.000 pasos.
    L4 (bf16 + grad_checkpoint): ~1.5-2.2 h por tramo de 5.000 pasos.
    Entra comodo en PC de 4 GB RAM para merge fp32 y export GGUF.

Orden recomendado:
    Paso 28 de 40. Despues de 25_datos_v2_heldout_es.py. Antes de 30 (contexto largo),
    31 (cooldown WSD) o 32 (SFT LoRA).

Uso:
    python3 training_scripts/28_pretrain_88m_es.py --work_dir /content/mi_llm_88m [--compile] [--dry_run]
"""

import os

import _common as common


PARAMS_88M = 85_741_824


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("28 - Pre-entrenamiento MiLLM-ES 88M (85,741,824 params).")
    parser.add_argument("--work_dir", default="/content/mi_llm_88m", help="Work_dir base 88M.")
    parser.add_argument("--target_steps", type=int, default=5000, help="Pasos objetivo de esta corrida.")
    parser.add_argument("--total_steps", type=int, default=15000, help="Horizonte del cosine schedule.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--rope_theta", type=float, default=100000.0)
    parser.add_argument("--lr", type=float, default=5e-4, help="LR de AdamW.")
    parser.add_argument("--muon_lr", type=float, default=0.018, help="LR de Muon.")
    parser.add_argument("--min_lr", type=float, default=5e-5)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=500, help="Evaluar held-out cada N pasos (0 = off).")
    parser.add_argument("--eval_blocks", type=int, default=32, help="Bloques maximos en evaluacion held-out.")
    parser.add_argument("--metrics_out", default="", help="JSONL de metricas (default <work_dir>/out/metrics.jsonl).")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (0 = sin .partN).")
    parser.add_argument("--init_from", default=None, help="Checkpoint .pt opcional para inicializar pesos.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt antes de iniciar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"28 - Pre-entrenamiento MiLLM-ES 88M ({PARAMS_88M:,} params)")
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
        hint="Corre 25_datos_v2_heldout_es.py (o 02_datos_base_es.py) en --work_dir primero.",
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
        f"Modelo 88M ({PARAMS_88M:,} params): vocab=16384 hidden=768 capas=12 heads=12 "
        f"kv_heads=2 ffn=2048 seq={args.seq_len} theta={args.rope_theta:g} dtype={args.dtype}"
    )

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", "16384",
        "--hidden_size", "768",
        "--num_layers", "12",
        "--num_heads", "12",
        "--num_kv_heads", "2",
        "--intermediate_size", "2048",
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
        print("Siguiente paso recomendado: 31_pretrain_cooldown_wsd.py o 32_sft_lora_eficiente.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
