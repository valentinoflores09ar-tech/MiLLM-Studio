#!/usr/bin/env python3
"""Calculadora de parámetros, huella RAM y presupuesto GPU para MiLLM."""

import argparse
import json
import sys
from typing import Any, Dict

PRESETS: Dict[str, Dict[str, Any]] = {
    "53m": {
        "vocab_size": 16384,
        "hidden_size": 640,
        "num_layers": 10,
        "num_heads": 10,
        "num_kv_heads": 2,
        "intermediate_size": 1728,
        "seq_len": 512,
        "qk_norm": True,
        "recommended_gpu": "T4 (fp16, ~2.8 cu/h total con High-RAM)",
    },
    "88m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 2048,
        "seq_len": 1024,
        "qk_norm": True,
        "recommended_gpu": "L4 o T4 con --grad_checkpoint",
    },
    "120m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 16,
        "num_heads": 12,
        "num_kv_heads": 4,
        "intermediate_size": 2304,
        "seq_len": 1024,
        "qk_norm": True,
        "recommended_gpu": "A100 (~45-70 min/5k pasos) o L4 (~2.5-3.5 h/5k pasos) con bf16 + --grad_checkpoint",
    },
    "150m": {
        "vocab_size": 16384,
        "hidden_size": 896,
        "num_layers": 16,
        "num_heads": 14,
        "num_kv_heads": 2,
        "intermediate_size": 2432,
        "seq_len": 1024,
        "qk_norm": True,
        "recommended_gpu": "A100 (~50-80 min/5k pasos) o L4 (~3-4 h/5k pasos) con bf16 + --grad_checkpoint",
    },
    "250m": {
        "vocab_size": 32000,
        "hidden_size": 1024,
        "num_layers": 19,
        "num_heads": 16,
        "num_kv_heads": 4,
        "intermediate_size": 2816,
        "seq_len": 2048,
        "qk_norm": True,
        "recommended_gpu": "A100 (bf16 + --grad_checkpoint + --compile + backup Drive)",
    },
    "300m": {
        "vocab_size": 32000,
        "hidden_size": 1024,
        "num_layers": 24,
        "num_heads": 16,
        "num_kv_heads": 4,
        "intermediate_size": 2816,
        "seq_len": 2048,
        "qk_norm": True,
        "recommended_gpu": "A100 40/80 GB (bf16 + --grad_checkpoint + --compile + backup Drive)",
    },
    "500m": {
        "vocab_size": 32000,
        "hidden_size": 1280,
        "num_layers": 26,
        "num_heads": 20,
        "num_kv_heads": 4,
        "intermediate_size": 3584,
        "seq_len": 2048,
        "qk_norm": True,
        "recommended_gpu": "A100 40/80 GB (bf16 + --grad_checkpoint + --compile + backup Drive multi-sesion)",
    },
}


def compute_millm_budget(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    intermediate_size: int,
    seq_len: int,
    qk_norm: bool = True,
    recommended_gpu: str = "L4 / A100",
) -> Dict[str, Any]:
    """Calcula parámetros únicos exactos según MiLLM en model.py y huella en memoria."""
    if hidden_size % num_heads != 0:
        raise ValueError("hidden_size debe ser divisible por num_heads.")
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads debe ser divisible por num_kv_heads.")

    head_dim = hidden_size // num_heads
    if head_dim % 2 != 0:
        raise ValueError("head_dim debe ser par para RoPE.")

    embed_params = vocab_size * hidden_size  # lm_head comparte peso con embed_tokens
    q_proj = hidden_size * hidden_size
    k_proj = hidden_size * (num_kv_heads * head_dim)
    v_proj = hidden_size * (num_kv_heads * head_dim)
    o_proj = hidden_size * hidden_size
    attn_norms = (2 * head_dim) if qk_norm else 0
    block_norms = 2 * hidden_size
    mlp_params = 3 * hidden_size * intermediate_size
    per_layer = q_proj + k_proj + v_proj + o_proj + attn_norms + block_norms + mlp_params
    final_norm = hidden_size

    unique_params = embed_params + (num_layers * per_layer) + final_norm
    fp16_mb = (unique_params * 2) / (1024 * 1024)
    fp32_mb = (unique_params * 4) / (1024 * 1024)
    gguf_q8_mb = (unique_params * 1.06) / (1024 * 1024)
    gguf_q4_mb = (unique_params * 0.58) / (1024 * 1024)

    # KV-cache: 2 (K,V) * layers * kv_heads * seq_len * head_dim * 4 bytes (fp32)
    kv_bytes_per_tok = 2 * num_layers * num_kv_heads * head_dim * 4
    kv_fp32_mib = (kv_bytes_per_tok * seq_len) / (1024 * 1024)
    kv_int8_mib = kv_fp32_mib / 2.0

    # Enlaces GGUF q8_0 caben muy holgados en PCs de 4 GB RAM
    fits_4gb_ram = (gguf_q8_mb + kv_fp32_mib) < 1200.0
    chinchilla_tokens = unique_params * 20

    return {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "seq_len": seq_len,
        "unique_params": unique_params,
        "params_per_layer": per_layer,
        "fp16_mb": round(fp16_mb, 2),
        "fp32_mb": round(fp32_mb, 2),
        "gguf_q8_0_est_mb": round(gguf_q8_mb, 2),
        "gguf_q4_est_mb": round(gguf_q4_mb, 2),
        "kv_fp32_mib_at_seq": round(kv_fp32_mib, 2),
        "kv_int8_mib_at_seq": round(kv_int8_mib, 2),
        "chinchilla_20x_tokens": chinchilla_tokens,
        "fits_4gb_pc_gguf": fits_4gb_ram,
        "recommended_gpu": recommended_gpu,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Calculadora de parámetros y presupuesto Colab/RAM para MiLLM."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="120m",
        help="Preset base (53m, 88m, 120m, 150m, 250m, 300m, 500m).",
    )
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--num_kv_heads", type=int, default=None)
    parser.add_argument("--intermediate_size", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--no_qk_norm", action="store_true")
    parser.add_argument("--json", action="store_true", help="Imprime salida JSON estructurada.")
    args = parser.parse_args()

    cfg = dict(PRESETS[args.preset])
    for key in (
        "vocab_size",
        "hidden_size",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "intermediate_size",
        "seq_len",
    ):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    if args.no_qk_norm:
        cfg["qk_norm"] = False

    res = compute_millm_budget(**cfg)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    print(f"=== Presupuesto MiLLM ({args.preset}) ===")
    print(
        f"Arquitectura: hidden={res['hidden_size']} | layers={res['num_layers']} | "
        f"heads={res['num_heads']}:{res['num_kv_heads']} (head_dim={res['head_dim']}) | "
        f"ffn={res['intermediate_size']} | vocab={res['vocab_size']} | seq={res['seq_len']}"
    )
    print(f"Parámetros únicos : {res['unique_params']:,}")
    print(f"Peso fp16 / fp32  : {res['fp16_mb']} MB / {res['fp32_mb']} MB")
    print(f"GGUF q8_0 / Q4 est: {res['gguf_q8_0_est_mb']} MB / {res['gguf_q4_est_mb']} MB")
    print(f"KV-Cache @seq     : {res['kv_fp32_mib_at_seq']} MiB (fp32) | {res['kv_int8_mib_at_seq']} MiB (int8)")
    print(f"Meta Chinchilla   : {res['chinchilla_20x_tokens']:,} tokens (~20x params)")
    print(f"Apto PC 4 GB GGUF : {'SI' if res['fits_4gb_pc_gguf'] else 'NO'}")
    print(f"GPU sugerida      : {res['recommended_gpu']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
