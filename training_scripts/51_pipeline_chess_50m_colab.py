#!/usr/bin/env python3
"""51 - Pipeline completo MiLLM-Chess 50M (Colab T4/L4/A100, ajedrez UCI validado).

Objetivo:
    Entrenar desde cero un modelo especialista en ajedrez (~50M parametros, vocab 2048
    donde 1 jugada UCI = 1 token) con partidas abiertas de Lichess (CC0, Elo >= 1800)
    validadas jugada a jugada con `python-chess` (0 % jugadas ilegales en corpus):
      1) data        : genera tokenizer UCI 2048 + pretrain_tokens.bin + sft_tactics.jsonl.
      2) pretrain    : Muon + AdamW, QK-Norm, SwiGLU, z-Loss 1e-4, seq_len 512.
      3) sft_tactics : ajuste fino sobre continuaciones tacticas de medio juego.
      4) export      : exporta .safetensors + GGUF q8_0/q4_0 (+ .mia ultra si existe `mia`).

Base requerida:
    Archivo PGN abierto de Lichess CC0 (`--pgn_file`) y GPU T4/L4/A100 en Colab.

Salida:
    <work_dir>/tokenizer.json
    <work_dir>/data/chess_data_report.json
    <work_dir>/out/millm_pretrain_fp16.pt
    <work_dir>/out/millm_sft_fp16.pt
    <work_dir>/out/millm-chess-50m.safetensors
    <work_dir>/out/millm-chess-50m-q8_0.gguf
    <work_dir>/out/millm-chess-50m-q4_0.gguf

Costo aproximado (Colab L4/T4):
    data: 5-15 min | pretrain (4k pasos): 25-55 min | sft_tactics: 10-20 min | export: 2 min.

Orden recomendado:
    Paso 51 de 51. Especialista MiLLM-Chess 50M (evaluar luego con eval/chess_gate.py).

Uso:
    python3 training_scripts/51_pipeline_chess_50m_colab.py --work_dir /content/millm_chess_50m --pgn_file /content/lichess.pgn --dry_run
"""

import os
import sys
from typing import Dict

import _common as common

# Exacto contra millm_studio/model.py (tied embeddings + QK-Norm + GQA 10:2 + SwiGLU 1728):
#   vocab=2048, hidden=640, layers=10, heads=10:2, ffn=1728, seq=512 (~44.3M unicos, clase 50M)
CFG: Dict[str, object] = {
    "vocab_size": 2048,
    "hidden_size": 640,
    "num_layers": 10,
    "num_heads": 10,
    "num_kv_heads": 2,
    "intermediate_size": 1728,
    "seq_len": 512,
    "rope_theta": 10000.0,
}

STAGES = ("data", "pretrain", "sft", "export")


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser(
        "51 - Pipeline completo MiLLM-Chess 50M (Lichess CC0 validado + UCI 2048 + export GGUF)."
    )
    parser.add_argument("--work_dir", default="/content/millm_chess_50m")
    parser.add_argument("--pgn_file", default="/content/lichess_games.pgn")
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--min_elo", type=int, default=1800)
    parser.add_argument("--min_plies", type=int, default=16)
    parser.add_argument("--max_games", type=int, default=50000)
    parser.add_argument("--target_steps", type=int, default=4000)
    parser.add_argument("--total_steps", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--muon_lr", type=float, default=0.015)
    parser.add_argument("--min_lr", type=float, default=4e-5)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--sft_epochs", type=int, default=1)
    parser.add_argument("--sft_batch_size", type=int, default=8)
    parser.add_argument("--sft_grad_accum", type=int, default=2)
    parser.add_argument("--sft_lr", type=float, default=8e-5)
    parser.add_argument("--sft_muon_lr", type=float, default=0.004)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=0)
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("51 - Pipeline MiLLM-Chess 50M (Ajedrez UCI validado)")
    common.check_repo(args.dry_run)

    work_dir = os.path.abspath(args.work_dir)
    tokenizer_path = os.path.join(work_dir, "tokenizer.json")
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    sft_tactics = os.path.join(work_dir, "data", "sft_tactics.jsonl")
    pretrain_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    sft_ckpt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    sf_out = os.path.join(work_dir, "out", "millm-chess-50m.safetensors")
    gguf_q8 = os.path.join(work_dir, "out", "millm-chess-50m-q8_0.gguf")
    gguf_q4 = os.path.join(work_dir, "out", "millm-chess-50m-q4_0.gguf")

    stages = list(STAGES) if args.stage == "all" else [args.stage]

    if "data" in stages:
        cmd_data = [
            sys.executable,
            "-B",
            "-m",
            "millm_studio.chess_data",
            "--work_dir", work_dir,
            "--pgn_file", args.pgn_file,
            "--min_elo", str(args.min_elo),
            "--min_plies", str(args.min_plies),
            "--max_games", str(args.max_games),
            "--vocab_size", str(CFG["vocab_size"]),
        ]
        common.run_cmd(cmd_data, dry_run=args.dry_run)

    if "pretrain" in stages:
        if args.stage == "pretrain":
            common.require_paths([tokens_bin, tokenizer_path], args.dry_run)
        common.run_millm(
            [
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
                "--seq_len", str(CFG["seq_len"]),
                "--rope_theta", str(CFG["rope_theta"]),
                "--target_steps", str(args.target_steps),
                "--total_steps", str(args.total_steps),
                "--batch_size", str(args.batch_size),
                "--grad_accum", str(args.grad_accum),
                "--lr", str(args.lr),
                "--muon_lr", str(args.muon_lr),
                "--min_lr", str(args.min_lr),
                "--warmup_steps", str(args.warmup_steps),
                "--save_every", "500",
                "--log_every", "100",
                "--dtype", str(args.dtype),
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )

    if "sft" in stages:
        if args.stage == "sft":
            common.require_paths([pretrain_ckpt, sft_tactics, tokenizer_path], args.dry_run)
        common.run_millm(
            [
                "sft",
                "--work_dir", work_dir,
                "--optimizer", "muon",
                "--epochs", str(args.sft_epochs),
                "--batch_size", str(args.sft_batch_size),
                "--grad_accum", str(args.sft_grad_accum),
                "--lr", str(args.sft_lr),
                "--muon_lr", str(args.sft_muon_lr),
                "--dtype", str(args.dtype),
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )

    if "export" in stages:
        if args.stage == "export":
            common.require_paths([sft_ckpt, tokenizer_path], args.dry_run)
        common.run_millm(
            [
                "export-safetensors",
                "--ckpt", sft_ckpt,
                "--out", sf_out,
                "--dtype", "f16",
            ],
            args.dry_run,
        )
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", sf_out,
                "--tokenizer", tokenizer_path,
                "--out", gguf_q8,
                "--quant", "q8_0",
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", sf_out,
                "--tokenizer", tokenizer_path,
                "--out", gguf_q4,
                "--quant", "q4_0",
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )
        print(
            "Nota: para comprimir a ~15-22 MB, ejecutá luego: "
            f"mia compress --input {sf_out} --output {os.path.join(work_dir, 'out', 'millm-chess-50m.mia')} "
            f"--profile ultra --tokenizer {tokenizer_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
