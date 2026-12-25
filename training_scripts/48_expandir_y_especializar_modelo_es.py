#!/usr/bin/env python3
"""48 - Expandir parametros (Block Expansion / MoE Upcycling) o crear especialista.

Objetivo:
    Partir de un modelo base existente (un checkpoint local MiLLM .safetensors/.pt o un
    modelo Hugging Face como `Qwen/Qwen2.5-1.5B-Instruct`) y sumarle parametros reales
    mediante Block Expansion (estilo Llama-Pro, identidad exacta `o_proj=0`/`down_proj=0`
    sin olvido catastrofico) o Sparse MoE Upcycling, generando ademas el dataset semilla
    del dominio elegido (ej. ciberseguridad defensiva, programacion Rust/Python). Tambien
    permite iniciar un especialista desde cero (`--mode scratch`).

Base requerida:
    - En `--mode expand` (default): checkpoint local `<base_model>` o ID de Hugging Face.
    - En `--mode scratch`: `data/pretrain_tokens.bin` y `tokenizer.json` en `<work_dir>`.

Salida:
    <out_dir>/expanded_model.safetensors (o carpeta Hugging Face guardada)
    <out_dir>/domain_seed_sft.jsonl
    <out_dir>/expansion_report.json

Costo aproximado:
    - Expansion estructural MiLLM local (NumPy): < 3 segundos en CPU (< 250 MB RAM).
    - Expansion Qwen 1.5B-4B (+500M a +2B params) en Colab GPU (L4/A100): ~1-3 minutos.

Orden recomendado:
    Paso 48 de 49. Usalo desde el panel «Entrenar y Crear» de `millm.exe` o en Google Colab.

Uso:
    python3 training_scripts/48_expandir_y_especializar_modelo_es.py --dry_run
    python3 training_scripts/48_expandir_y_especializar_modelo_es.py --base_model Qwen/Qwen2.5-1.5B-Instruct --strategy block_expansion --add_params_m 2000 --domain ciberseguridad_defensiva
"""

import os

import _common as common

SCRATCH_PRESETS = {
    "53m": (16384, 640, 10, 10, 2, 1728, 512, 10000.0),
    "88m": (16384, 768, 12, 12, 2, 2048, 1024, 10000.0),
    "120m": (16384, 768, 16, 12, 4, 2304, 1024, 10000.0),
    "150m": (16384, 896, 16, 14, 2, 2432, 1024, 10000.0),
    "250m": (32000, 1024, 19, 16, 4, 2816, 2048, 100000.0),
    "300m": (32000, 1024, 24, 16, 4, 2816, 2048, 100000.0),
    "500m": (32000, 1280, 26, 20, 4, 3584, 2048, 100000.0),
}


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser(
        "48 - Expandir parametros de un modelo existente (Block Expansion / MoE) o crear desde cero."
    )
    parser.add_argument(
        "--mode",
        choices=["expand", "scratch"],
        default="expand",
        help="expand = partir de modelo existente y sumarle capacidad; scratch = pre-entrenar desde cero.",
    )
    parser.add_argument(
        "--work_dir",
        default="/content/mi_llm_expand",
        help="Carpeta base de trabajo (default: /content/mi_llm_expand).",
    )
    parser.add_argument(
        "--base_model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Checkpoint local (.safetensors/.pt) o ID Hugging Face para --mode expand.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(SCRATCH_PRESETS.keys()),
        default="88m",
        help="Preset de arquitectura cuando --mode scratch (default: 88m).",
    )
    parser.add_argument(
        "--strategy",
        choices=["block_expansion", "moe_upcycling", "lora", "continual_sft"],
        default="block_expansion",
        help="Estrategia de expansion en --mode expand (default: block_expansion).",
    )
    parser.add_argument(
        "--add_params_m",
        type=float,
        default=500.0,
        help="Millones de parametros nuevos a sumar en block_expansion (ej. 2000 = +2B).",
    )
    parser.add_argument(
        "--num_experts",
        type=int,
        default=4,
        help="Expertos totales cuando --strategy moe_upcycling (default: 4).",
    )
    parser.add_argument(
        "--domain",
        default="ciberseguridad_defensiva",
        help="Dominio de especializacion (default: ciberseguridad_defensiva).",
    )
    parser.add_argument(
        "--goal",
        default="Especialista tecnico preciso en espanol y codigo seguro.",
        help="Objetivo en lenguaje natural para el dataset semilla.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1500,
        help="Pasos objetivo de entrenamiento/especializacion (default: 1500).",
    )
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("48 - Expansion y Especializacion de Modelos (MiLLM-Studio)")
    common.check_repo(args.dry_run)

    if args.steps <= 0:
        common.fail("--steps debe ser > 0.")

    work_dir = os.path.abspath(args.work_dir)
    out_dir = os.path.join(work_dir, "out", "expanded")

    if args.mode == "expand":
        cmd = [
            "expand",
            "--base_model",
            args.base_model,
            "--strategy",
            args.strategy,
            "--add_params_m",
            str(args.add_params_m),
            "--num_experts",
            str(args.num_experts),
            "--domain",
            args.domain,
            "--goal",
            args.goal,
            "--steps",
            str(args.steps),
            "--out_dir",
            out_dir,
        ]
        print(f"Modo: expansion sobre '{args.base_model}' ({args.strategy}, +{args.add_params_m}M params)")
        print(f"Dominio: {args.domain} | Salida: {out_dir}")
        common.run_millm(cmd, args.dry_run)
    else:
        vocab, hidden, layers, heads, kv, inter, seq_len, theta = SCRATCH_PRESETS[args.preset]
        data_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
        out_ckpt = os.path.join(work_dir, "out", f"millm_{args.preset}_scratch_fp16.pt")
        cmd = [
            "pretrain",
            "--data_bin",
            data_bin,
            "--out_ckpt",
            out_ckpt,
            "--vocab_size",
            str(vocab),
            "--hidden_size",
            str(hidden),
            "--num_layers",
            str(layers),
            "--num_heads",
            str(heads),
            "--num_kv_heads",
            str(kv),
            "--intermediate_size",
            str(inter),
            "--seq_len",
            str(seq_len),
            "--rope_theta",
            str(theta),
            "--target_steps",
            str(args.steps),
            "--total_steps",
            str(max(args.steps, 5000)),
        ]
        print(f"Modo: nuevo desde cero ({args.preset}) | Objetivo: {args.goal}")
        common.run_millm(cmd, args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
