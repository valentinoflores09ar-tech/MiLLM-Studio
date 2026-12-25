#!/usr/bin/env python3
"""49 - Abliteracion Direccional Multi-Rango (ARA) y Steering de Pesos (100 % MIT).

Objetivo:
    Modificar directamente los pesos de un modelo (un checkpoint local MiLLM en NumPy
    o un modelo Hugging Face como `Qwen/Qwen2.5-1.5B-Instruct` en PyTorch/GPU) sin
    reentrenar, proyectando ortogonalmente las matrices `o_proj` y `down_proj`
    (`W' = W - alpha * U * U^T * W`) sobre direcciones contrastivas (abliteracion de
    sobre-rechazos, eliminacion de slop/relleno, supresion de adulacion o concision),
    midiendo divergencia KL sobre prompts ancla para preservar calidad.

Base requerida:
    Un checkpoint local (`--ckpt`) o un modelo Hugging Face (`--hf_model`).

Salida:
    Archivo `.safetensors` modificado (para `--ckpt`) o carpeta Hugging Face (para `--hf_model`),
    mas paquete opcional `--save_directions` compatible con `millm.exe steer` (Rust streaming).

Costo aproximado:
    - Modelo MiLLM compacto en CPU (NumPy puro, sin PyTorch): ~2-15 segundos (< 250 MB RAM).
    - Modelo Qwen / Llama 1.5B-7B en Colab GPU (T4/L4): ~30-90 segundos.

Orden recomendado:
    Paso 49 de 49. Post-proceso sin entrenamiento antes de `export-gguf` y `eval --golden`.

Uso:
    python3 training_scripts/49_steering_abliteracion_es.py --dry_run
    python3 training_scripts/49_steering_abliteracion_es.py --hf_model Qwen/Qwen2.5-1.5B-Instruct --preset abliterate --alpha 1.0 --rank 2
"""

import os

import _common as common


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser(
        "49 - Abliteracion Direccional Multi-Rango (ARA) y Steering de Pesos sin entrenar (MIT)."
    )
    parser.add_argument(
        "--work_dir",
        default="/content/mi_llm_steer",
        help="Carpeta base de trabajo (default: /content/mi_llm_steer).",
    )
    parser.add_argument(
        "--ckpt",
        default="",
        help="Checkpoint local MiLLM (.safetensors o .pt) para ejecutar en NumPy sin PyTorch.",
    )
    parser.add_argument(
        "--hf_model",
        default="",
        help="ID Hugging Face (ej. Qwen/Qwen2.5-1.5B-Instruct). Si no se pasa --ckpt ni --hf_model, usa Qwen/Qwen2.5-1.5B-Instruct.",
    )
    parser.add_argument(
        "--preset",
        choices=["abliterate", "anti_slop", "anti_sycophancy", "concise"],
        default="abliterate",
        help="Preset de modificacion de pesos (default: abliterate).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Intensidad de proyeccion (1.0 = abliteracion ortogonal exacta; default: 1.0).",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=2,
        help="Rango SVD / ARA por capa (default: 2).",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Ruta de salida opcional (por defecto dentro de <work_dir>/out/).",
    )
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("49 - Abliteracion y Weight Steering Multi-Rango (ARA MIT)")
    common.check_repo(args.dry_run)

    if args.ckpt and args.hf_model:
        common.fail("Pasa solo uno de --ckpt o --hf_model.")

    work_dir = os.path.abspath(args.work_dir)
    directions_out = os.path.join(work_dir, "out", f"directions_{args.preset}.safetensors")

    cmd = [
        "steer",
        "--preset",
        args.preset,
        "--alpha",
        str(args.alpha),
        "--rank",
        str(args.rank),
        "--save_directions",
        directions_out,
    ]

    if args.ckpt:
        out_path = os.path.abspath(args.out) if args.out else os.path.join(
            work_dir, "out", f"millm_{args.preset}.safetensors"
        )
        cmd.extend(["--ckpt", args.ckpt, "--out", out_path])
        target_desc = f"local MiLLM '{args.ckpt}'"
    else:
        hf_id = args.hf_model.strip() or "Qwen/Qwen2.5-1.5B-Instruct"
        out_path = os.path.abspath(args.out) if args.out else os.path.join(
            work_dir, "out", f"hf_{args.preset}"
        )
        cmd.extend(["--hf_model", hf_id, "--out", out_path])
        target_desc = f"Hugging Face '{hf_id}'"

    print(f"Objetivo: {target_desc} | preset={args.preset} | alpha={args.alpha} | rank={args.rank}")
    print(f"Salida: {out_path}")
    common.run_millm(cmd, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
