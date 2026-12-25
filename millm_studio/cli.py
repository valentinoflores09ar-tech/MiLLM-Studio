"""CLI unificada de MiLLM-Studio."""

import argparse
import importlib.util
import os
import sys

from . import __version__
from .colab_runner import find_colab_exe, status as colab_status, stop_session

MODEL_DIR_NAMES = (
    "mi-llm-pro-53m",
    "mi-llm-pro-88m",
    "mi-llm-desde-cero",
    "minimind-modelo-entrenado",
)


def default_model_dirs() -> tuple:
    """Carpetas de modelos por defecto, configurables con MILLM_MODEL_DIRS."""
    env = os.environ.get("MILLM_MODEL_DIRS", "").strip()
    if env:
        items = [p.strip() for p in env.split(os.pathsep) if p.strip()]
        if items:
            return tuple(items)
    base = os.path.join(os.path.expanduser("~"), ".gemini", "antigravity", "scratch")
    return tuple(os.path.join(base, name) for name in MODEL_DIR_NAMES)


MODEL_DIRS = default_model_dirs()


def cmd_info() -> int:
    print(f"MiLLM-Studio v{__version__}")
    print("Arquitectura: Transformer Decoder propio (GQA + RoPE/scaling + SwiGLU + QK-Norm + z-Loss)")
    print("Optimizador: Híbrido Muon (Newton-Schulz 5 pasos en 2D) + AdamW | AMP fp16/bf16 y --compile")
    print("Tokenizador: Byte-Level BPE propio (16.384 tokens, español + código) y perfiles data v1/v2")
    print("Post-entrenamiento: SFT (completo o LoRA liviano --lora_rank), DPO (dpo) y GRPO (40 tareas Python)")
    print("Expansión y Steering MIT: Block Expansion / MoE Upcycling (expand) y Abliteración ARA sin entrenar (steer)")
    print("Razonamiento visible: bloques <think> (/pensar), traza token-a-token (/debug) y SFT R1 (reason)")
    print("Fusión, safetensors y GGUF v3: Linear/SLERP/TA/TIES/DARE-TIES + export-safetensors + export-gguf (f32/f16/q8_0/q4_0 + Modelfile)")
    print("Evaluación y monitoreo: val_bpb, perplejidad, rúbrica golden (--golden) y dashboard TUI (watch)")
    print("Motor offline NumPy: inferencia CPU sin PyTorch en fp32 / int8 (--mode auto|numpy)")
    print("Chat terminal y Web UI: python -m millm_studio chat | python -m millm_studio ui")
    return 0


def cmd_check() -> int:
    print(f"Python: {sys.version.split()[0]}")
    colab = find_colab_exe()
    print(f"Colab CLI: {colab or 'NO ENCONTRADO'}")
    for pkg in ("torch", "tokenizers", "datasets", "numpy"):
        ok = importlib.util.find_spec(pkg) is not None
        print(f"Paquete local '{pkg}': {'instalado' if ok else 'no instalado (entrena en Colab)'}")
    for mdir in default_model_dirs():
        if os.path.isdir(mdir):
            files = sorted(os.listdir(mdir))
            print(f"Carpeta modelo '{mdir}': {', '.join(files) if files else 'vacía'}")
        else:
            print(f"Carpeta modelo '{mdir}': aún no creada")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="millm_studio", description="MiLLM-Studio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Muestra las mejoras y arquitectura de MiLLM-Studio")
    sub.add_parser("check", help="Verifica entorno local, paquetes y modelos guardados")

    p_st = sub.add_parser("colab-status", help="Estado de la sesión de Colab")
    p_st.add_argument("--session", default="millm-pro")

    p_stop = sub.add_parser("colab-stop", help="Apaga la sesión de Colab")
    p_stop.add_argument("--session", default="millm-pro")

    for name in (
        "data",
        "tokenizer",
        "pretrain",
        "sft",
        "dpo",
        "grpo",
        "reason",
        "merge",
        "export-gguf",
        "export-safetensors",
        "eval",
        "watch",
        "chat",
        "ui",
        "data-factory",
        "feedback-datasets",
        "expand",
        "steer",
    ):
        sub.add_parser(name, add_help=False, help=f"Ejecuta módulo {name} (usa --help tras el subcomando)")

    args, rest = parser.parse_known_args(argv)
    cmd = args.command

    if cmd == "info":
        return cmd_info()
    if cmd == "check":
        return cmd_check()
    if cmd == "colab-status":
        return colab_status(args.session)
    if cmd == "colab-stop":
        return stop_session(args.session)
    if cmd == "data":
        from .data_pipeline import main as sub_main
        return sub_main(rest) or 0
    if cmd == "tokenizer":
        from .tokenizer_train import main as sub_main
        return sub_main(rest) or 0
    if cmd == "pretrain":
        from .train_pretrain import main as sub_main
        return sub_main(rest) or 0
    if cmd == "sft":
        from .train_sft import main as sub_main
        return sub_main(rest) or 0
    if cmd == "dpo":
        from .train_dpo import main as sub_main
        return sub_main(rest) or 0
    if cmd == "grpo":
        from .train_grpo import main as sub_main
        return sub_main(rest) or 0
    if cmd == "reason":
        from .train_reasoning import main as sub_main
        return sub_main(rest) or 0
    if cmd == "merge":
        from .merge_models import main as sub_main
        return sub_main(rest) or 0
    if cmd == "export-gguf":
        from .export_gguf import main as sub_main
        return sub_main(rest) or 0
    if cmd == "export-safetensors":
        from .safetensors_io import main as sub_main
        return sub_main(rest) or 0
    if cmd == "eval":
        from .benchmark import main as sub_main
        return sub_main(rest) or 0
    if cmd == "watch":
        from .tui_dashboard import main as sub_main
        return sub_main(rest) or 0
    if cmd == "chat":
        from .chat_cli import main as sub_main
        return sub_main(rest) or 0
    if cmd == "ui":
        from .web_ui import main as sub_main
        return sub_main(rest) or 0
    if cmd == "data-factory":
        from .data_factory import main as sub_main
        return sub_main(rest) or 0
    if cmd == "feedback-datasets":
        from .feedback_datasets import main as sub_main
        return sub_main(rest) or 0
    if cmd == "expand":
        from .model_expansion import main as sub_main
        return sub_main(rest) or 0
    if cmd == "steer":
        from .steering import main as sub_main
        return sub_main(rest) or 0
    return 1
