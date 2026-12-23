#!/usr/bin/env python3
"""23 - Pipeline completo MiLLM-ES <=150M para hablar espanol y razonar (<think>).

Objetivo:
    Orquestar todo el flujo de un modelo propio MiLLM-ES con tope estricto <= 150M
    parametros (preset por defecto '150m': 148,667,264 params con 1024 de contexto,
    GQA 14:2, rope_theta 100000, gradient checkpointing y bf16):
      data -> pretrain -> sft -> reason (multi-turno <think>) -> export-gguf (q8_0).

Base requerida:
    Paquete millm_studio y receta 22_datos_razonamiento_es.py en training_scripts/.

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt
    <work_dir>/out/millm_sft_fp16.pt
    <work_dir>/out/millm_es_150m_reason_fp16.pt
    <work_dir>/out/millm_es_150m_reason_q8_0.gguf

Costo aproximado (L4 / A100 en Colab Pro):
    1 tramo de pretrain (5.000 pasos) + SFT + Reason: ~1.5-2 h en A100 o ~4-5 h en L4.

Orden recomendado:
    Paso 23 de 23. Se puede correr completo (--stage all) o etapa por etapa (--stage data|pretrain|sft|reason|gguf).

Uso:
    python3 /content/training_scripts/23_pipeline_razonamiento_es_150m.py --work_dir /content/mi_llm_150m --creator_name Valentino [--dry_run]
"""

import os
import subprocess
import sys
from typing import Any, Dict

import _common as common

MAX_PARAMS_LIMIT = 150_000_000

PRESETS: Dict[str, Dict[str, Any]] = {
    "150m": {
        "vocab_size": 16384,
        "hidden_size": 896,
        "num_layers": 16,
        "num_heads": 14,
        "num_kv_heads": 2,
        "intermediate_size": 2432,
        "seq_len": 1024,
        "rope_theta": 100000.0,
    },
    "120m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 16,
        "num_heads": 12,
        "num_kv_heads": 4,
        "intermediate_size": 2304,
        "seq_len": 1024,
        "rope_theta": 100000.0,
    },
}


def count_millm_params(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    intermediate_size: int,
    qk_norm: bool = True,
) -> int:
    """Calcula la cantidad exacta de parametros unicos segun MiLLM en millm_studio/model.py."""
    if hidden_size <= 0 or num_layers <= 0 or num_heads <= 0 or num_kv_heads <= 0 or intermediate_size <= 0:
        raise ValueError("Las dimensiones del modelo deben ser enteros positivos.")
    if hidden_size % num_heads != 0:
        raise ValueError("hidden_size debe ser divisible por num_heads.")
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads debe ser divisible por num_kv_heads.")
    head_dim = hidden_size // num_heads
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim debe ser par para RoPE (recibido {head_dim}).")

    embed = vocab_size * hidden_size
    per_layer = (
        (2 * hidden_size * hidden_size)
        + (2 * hidden_size * num_kv_heads * head_dim)
        + ((2 * head_dim) if qk_norm else 0)
        + (2 * hidden_size)
        + (3 * hidden_size * intermediate_size)
    )
    return embed + (num_layers * per_layer) + hidden_size


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("23 - Pipeline completo MiLLM-ES <=150M (espanol + razonamiento <think>).")
    parser.add_argument("--work_dir", default="/content/mi_llm_150m", help="Work_dir destino.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="150m", help="Preset base <=150M (default 150m).")
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--num_kv_heads", type=int, default=None)
    parser.add_argument("--intermediate_size", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--rope_theta", type=float, default=None)
    parser.add_argument("--stage", choices=["all", "data", "pretrain", "sft", "reason", "gguf"], default="all")
    parser.add_argument("--creator_name", default="Valentino", help="Nombre del creador en datos de identidad.")
    parser.add_argument("--target_steps", type=int, default=5000)
    parser.add_argument("--total_steps", type=int, default=25000)
    parser.add_argument("--sft_epochs", type=int, default=1, help="Epocas de SFT (default 1).")
    parser.add_argument("--reason_steps", type=int, default=800)
    parser.add_argument("--wiki_mb", type=int, default=320, help="MB de texto ES/codigo a construir en etapa data (default 320).")
    parser.add_argument("--val_mb", type=float, default=4.0, help="MB reservados held-out en etapa data (default 4.0; 0 = desactivar).")
    parser.add_argument("--think_weight", type=float, default=2.0)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile en L4/A100.")
    parser.add_argument("--hf_mix", action="store_true", help="Activa mezcla con dialogos ES abiertos en etapa data.")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("23 - Pipeline MiLLM-ES <=150M (Espanol + Razonamiento <think>)")
    common.check_repo(args.dry_run)

    cfg = dict(PRESETS[args.preset])
    for key in ("hidden_size", "num_layers", "num_heads", "num_kv_heads", "intermediate_size", "seq_len", "rope_theta"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    try:
        unique_params = count_millm_params(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            num_heads=int(cfg["num_heads"]),
            num_kv_heads=int(cfg["num_kv_heads"]),
            intermediate_size=int(cfg["intermediate_size"]),
            qk_norm=True,
        )
    except ValueError as exc:
        common.fail(str(exc))

    if unique_params > MAX_PARAMS_LIMIT:
        common.fail(
            f"La arquitectura elegida tiene {unique_params:,} parametros y supera el maximo permitido de {MAX_PARAMS_LIMIT:,} (150M)."
        )

    work_dir = os.path.abspath(args.work_dir)
    reason_jsonl = os.path.join(work_dir, "data", "sft_razonamiento_es_multiturno.jsonl")
    pretrain_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    sft_ckpt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    reason_name = "millm_es_150m_reason_fp16.pt"
    reason_ckpt = os.path.join(work_dir, "out", reason_name)
    tokenizer_path = os.path.join(work_dir, "tokenizer.json")
    gguf_out = os.path.join(work_dir, "out", "millm_es_150m_reason_q8_0.gguf")
    model_label = "MiLLM-ES 150M" if args.preset == "150m" else "MiLLM-ES 120M"

    print(
        f"Preset '{args.preset}': {unique_params:,} parametros unicos (tope <= {MAX_PARAMS_LIMIT:,} OK)\n"
        f"Arquitectura: hidden={cfg['hidden_size']} capas={cfg['num_layers']} "
        f"heads={cfg['num_heads']}:{cfg['num_kv_heads']} ffn={cfg['intermediate_size']} "
        f"seq={cfg['seq_len']} rope_theta={cfg['rope_theta']:g} dtype={args.dtype}"
    )

    stages = ["data", "pretrain", "sft", "reason", "gguf"] if args.stage == "all" else [args.stage]

    if "data" in stages:
        common.run_millm(
            [
                "data",
                "--work_dir", work_dir,
                "--vocab_size", str(cfg["vocab_size"]),
                "--profile", "v2",
                "--wiki_mb", str(args.wiki_mb),
                "--val_mb", str(args.val_mb),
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
            "--model_name", model_label,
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
            "--vocab_size", str(cfg["vocab_size"]),
            "--hidden_size", str(cfg["hidden_size"]),
            "--num_layers", str(cfg["num_layers"]),
            "--num_heads", str(cfg["num_heads"]),
            "--num_kv_heads", str(cfg["num_kv_heads"]),
            "--intermediate_size", str(cfg["intermediate_size"]),
            "--target_steps", str(args.target_steps),
            "--total_steps", str(args.total_steps),
            "--batch_size", "8",
            "--grad_accum", "8",
            "--seq_len", str(cfg["seq_len"]),
            "--rope_theta", str(cfg["rope_theta"]),
            "--lr", "3.5e-4",
            "--muon_lr", "0.015",
            "--min_lr", "3.5e-5",
            "--warmup_steps", "300",
            "--save_every", "500",
            "--log_every", "100",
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
            "--batch_size", "4",
            "--grad_accum", "8",
            "--lr", "8e-5",
            "--muon_lr", "0.004",
            "--max_samples", "50000",
            "--save_every", "200",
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
            "--batch_size", "4",
            "--grad_accum", "8",
            "--lr", "4e-5",
            "--think_weight", str(args.think_weight),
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
                "--name", "MiLLM-ES-150M-Reason",
            ],
            args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
