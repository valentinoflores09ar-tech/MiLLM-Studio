#!/usr/bin/env python3
"""46 - Pipeline completo MiLLM-ES 250M (A100 40/80 GB) en espanol + razonamiento.

Objetivo:
    Orquestar el mismo ciclo de la receta 23 pero para el modelo grande de
    246,982,016 parametros (vocab 32000, hidden 1024, 19 capas, GQA 16:4,
    SwiGLU 2816, seq_len 2048, rope_theta 100000):
      data (BPE 32k + held-out) -> pretrain (bf16+compile) -> sft (1 epoca)
      -> reason (multi-turno) -> export-gguf (q8_0).

Hardware:
    Requiere GPU NVIDIA A100 (40/80 GB VRAM) en Colab Pro+/A100. No entra en
    T4/L4 ni en PCs de 4 GB de RAM. El merge fp32 final necesita 8-16 GB RAM.

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt
    <work_dir>/out/millm_sft_fp16.pt
    <work_dir>/out/millm_es_250m_reason_fp16.pt
    <work_dir>/out/millm_es_250m_reason_q8_0.gguf
    <work_dir>/checkpoints/{pretrain,sft,reason}_resume.pt

Uso:
    python3 training_scripts/46_pipeline_250m_a100_es.py --work_dir /content/mi_llm_250m --stage all --dry_run
"""

import os
import subprocess
import sys
from typing import Dict

import _common as common

PARAMS_250M = 246_982_016

CFG: Dict[str, object] = {
    "vocab_size": 32000,
    "hidden_size": 1024,
    "num_layers": 19,
    "num_heads": 16,
    "num_kv_heads": 4,
    "intermediate_size": 2816,
    "seq_len": 2048,
    "rope_theta": 100000.0,
}


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("46 - Pipeline MiLLM-ES 250M (A100, espanol + razonamiento).")
    parser.add_argument("--work_dir", default="/content/mi_llm_250m", help="Work_dir destino (default /content/mi_llm_250m).")
    parser.add_argument("--stage", choices=["all", "data", "pretrain", "sft", "reason", "gguf"], default="all")
    parser.add_argument("--creator_name", default="Valentino", help="Nombre del creador en datos de identidad.")
    parser.add_argument("--target_steps", type=int, default=5000, help="Pasos objetivo de esta corrida de pretrain.")
    parser.add_argument("--total_steps", type=int, default=30000, help="Horizonte del cosine schedule.")
    parser.add_argument("--wiki_mb", type=int, default=320, help="MB de texto ES/codigo a construir en etapa data.")
    parser.add_argument("--val_mb", type=float, default=4.0, help="MB reservados held-out (0 = desactivar).")
    parser.add_argument("--es_mb", type=int, default=60, help="MB maximos de espanol para entrenar el BPE 32k.")
    parser.add_argument("--code_mb", type=int, default=60, help="MB maximos de codigo para entrenar el BPE 32k.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch de pretrain (A100).")
    parser.add_argument("--grad_accum", type=int, default=8, help="Grad accum de pretrain.")
    parser.add_argument("--sft_epochs", type=int, default=1, help="Epocas de SFT (default 1).")
    parser.add_argument("--sft_batch_size", type=int, default=2)
    parser.add_argument("--sft_grad_accum", type=int, default=8)
    parser.add_argument("--sft_lr", type=float, default=8e-5)
    parser.add_argument("--sft_muon_lr", type=float, default=0.004)
    parser.add_argument("--reason_steps", type=int, default=800)
    parser.add_argument("--reason_batch_size", type=int, default=2)
    parser.add_argument("--reason_grad_accum", type=int, default=8)
    parser.add_argument("--reason_lr", type=float, default=2e-5)
    parser.add_argument("--think_weight", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-4, help="LR AdamW de pretrain.")
    parser.add_argument("--muon_lr", type=float, default=0.012, help="LR Muon de pretrain.")
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=400)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile (muy recomendado en A100).")
    parser.add_argument("--hf_mix", action="store_true", help="Suma dialogos ES abiertos de HF a la receta 22.")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"46 - Pipeline MiLLM-ES 250M (A100, {PARAMS_250M:,} params)")
    common.check_repo(args.dry_run)

    if args.target_steps < 1:
        common.fail("--target_steps debe ser >= 1.")
    if args.total_steps < args.target_steps:
        common.fail("--total_steps debe ser >= --target_steps.")
    if args.sft_epochs < 1:
        common.fail("--sft_epochs debe ser >= 1.")
    if args.reason_steps < 1:
        common.fail("--reason_steps debe ser >= 1.")
    if args.wiki_mb < 1 or args.es_mb < 1 or args.code_mb < 1:
        common.fail("--wiki_mb, --es_mb y --code_mb deben ser >= 1.")
    if args.val_mb < 0:
        common.fail("--val_mb debe ser >= 0.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")
    if min(args.batch_size, args.grad_accum, args.sft_batch_size, args.sft_grad_accum, args.reason_batch_size, args.reason_grad_accum) < 1:
        common.fail("Los batch_size y grad_accum deben ser >= 1.")

    work_dir = os.path.abspath(args.work_dir)
    tokenizer_path = os.path.join(work_dir, "tokenizer.json")
    reason_jsonl = os.path.join(work_dir, "data", "sft_razonamiento_es_multiturno.jsonl")
    pretrain_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    sft_ckpt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    reason_name = "millm_es_250m_reason_fp16.pt"
    reason_ckpt = os.path.join(work_dir, "out", reason_name)
    gguf_out = os.path.join(work_dir, "out", "millm_es_250m_reason_q8_0.gguf")
    metrics_out = os.path.join(work_dir, "out", "metrics.jsonl")
    sft_metrics_out = os.path.join(work_dir, "out", "sft_metrics.jsonl")
    reason_metrics_out = os.path.join(work_dir, "out", "reason_metrics.jsonl")

    print(
        f"Modelo 250M ({PARAMS_250M:,} params): vocab={CFG['vocab_size']} hidden={CFG['hidden_size']} "
        f"capas={CFG['num_layers']} heads={CFG['num_heads']}:{CFG['num_kv_heads']} "
        f"ffn={CFG['intermediate_size']} seq={CFG['seq_len']} theta={CFG['rope_theta']:g} dtype={args.dtype}"
    )
    print(
        "REQUISITOS DE HARDWARE: A100 40/80 GB VRAM para entrenar y 8-16 GB de RAM para el merge fp32. "
        "En T4/L4 o PCs de 4 GB de RAM no entra."
    )

    stages = ["data", "pretrain", "sft", "reason", "gguf"] if args.stage == "all" else [args.stage]

    if "data" in stages:
        common.run_millm(
            [
                "data",
                "--work_dir", work_dir,
                "--vocab_size", str(CFG["vocab_size"]),
                "--profile", "v2",
                "--wiki_mb", str(args.wiki_mb),
                "--val_mb", str(args.val_mb),
                "--es_mb", str(args.es_mb),
                "--code_mb", str(args.code_mb),
            ],
            args.dry_run,
        )
        script_22 = os.path.join(common.SCRIPT_DIR, "22_datos_razonamiento_es.py")
        cmd_22 = [
            sys.executable,
            "-B",
            script_22,
            "--work_dir", work_dir,
            "--out", reason_jsonl,
            "--creator_name", args.creator_name,
            "--model_name", "MiLLM-ES 250M",
        ]
        if args.hf_mix:
            cmd_22.append("--hf_mix")
        if args.dry_run:
            print(f"[dry-run] Ejecutar: {' '.join(cmd_22)}", flush=True)
        else:
            subprocess.run(cmd_22, check=True, env=common.build_env())

    if "pretrain" in stages:
        if args.stage == "pretrain":
            common.require_paths([os.path.join(work_dir, "data", "pretrain_tokens.bin"), tokenizer_path], args.dry_run)
        cmd_pre = [
            "pretrain",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--use_qk_norm", "1",
            "--z_loss", "1e-4",
            "--vocab_size", str(CFG["vocab_size"]),
            "--hidden_size", str(CFG["hidden_size"]),
            "--num_layers", str(CFG["num_layers"]),
            "--num_heads", str(CFG["num_heads"]),
            "--num_kv_heads", str(CFG["num_kv_heads"]),
            "--intermediate_size", str(CFG["intermediate_size"]),
            "--target_steps", str(args.target_steps),
            "--total_steps", str(args.total_steps),
            "--batch_size", str(args.batch_size),
            "--grad_accum", str(args.grad_accum),
            "--seq_len", str(CFG["seq_len"]),
            "--rope_theta", str(CFG["rope_theta"]),
            "--lr", str(args.lr),
            "--muon_lr", str(args.muon_lr),
            "--min_lr", str(args.min_lr),
            "--warmup_steps", str(args.warmup_steps),
            "--save_every", "500",
            "--log_every", "100",
            "--eval_every", "500",
            "--eval_blocks", "32",
            "--metrics_out", metrics_out,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_pre.append("--compile")
        common.run_millm(cmd_pre, args.dry_run)

    if "sft" in stages:
        if args.stage == "sft":
            common.require_paths([pretrain_ckpt, os.path.join(work_dir, "data", "sft_chat.jsonl"), tokenizer_path], args.dry_run)
        cmd_sft = [
            "sft",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--epochs", str(args.sft_epochs),
            "--batch_size", str(args.sft_batch_size),
            "--grad_accum", str(args.sft_grad_accum),
            "--lr", str(args.sft_lr),
            "--muon_lr", str(args.sft_muon_lr),
            "--max_samples", "50000",
            "--save_every", "200",
            "--metrics_out", sft_metrics_out,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_sft.append("--compile")
        common.run_millm(cmd_sft, args.dry_run)

    if "reason" in stages:
        if args.stage == "reason":
            common.require_paths([sft_ckpt, reason_jsonl, tokenizer_path], args.dry_run)
        cmd_reason = [
            "reason",
            "--work_dir", work_dir,
            "--base_ckpt", sft_ckpt,
            "--data", reason_jsonl,
            "--out_name", reason_name,
            "--steps", str(args.reason_steps),
            "--batch_size", str(args.reason_batch_size),
            "--grad_accum", str(args.reason_grad_accum),
            "--lr", str(args.reason_lr),
            "--think_weight", str(args.think_weight),
            "--save_every", "100",
            "--metrics_out", reason_metrics_out,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_reason.append("--compile")
        common.run_millm(cmd_reason, args.dry_run)

    if "gguf" in stages:
        if args.stage == "gguf":
            common.require_paths([reason_ckpt, tokenizer_path], args.dry_run)
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", reason_ckpt,
                "--tokenizer", tokenizer_path,
                "--out", gguf_out,
                "--quant", "q8_0",
                "--name", "MiLLM-ES-250M-Reason",
            ],
            args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
