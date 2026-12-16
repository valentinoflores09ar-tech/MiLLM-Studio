#!/usr/bin/env python3
"""01 - Verificacion del entorno de entrenamiento (Colab T4 o PC local).

Objetivo:
    Comprobar version de Python, paquetes (torch, tokenizers, datasets, numpy),
    GPU disponible, espacio en disco y que el paquete millm_studio se pueda
    importar desde la raiz del repo. Con --install instala tokenizers y datasets.

Base requerida:
    Ninguna. Solo el repo MiLLM-Studio subido a /content (millm_studio/ +
    training_scripts/) o la variable MILLM_REPO apuntando al repo.

Salida:
    Diagnostico por pantalla. No escribe checkpoints.

Costo aproximado T4:
    1-2 minutos (con --install suma ~1 minuto).

Orden recomendado:
    Paso 1 de 20. Ejecutar antes de cualquier otra receta.

Uso:
    python3 /content/training_scripts/01_preparar_entorno.py [--work_dir /content/mi_llm] [--install] [--dry_run]
"""

import importlib
import importlib.util
import os
import platform
import shutil
import sys

import _common as common


def _nearest_existing_dir(path):
    current = os.path.abspath(path)
    while current and not os.path.isdir(current):
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return current if os.path.isdir(current) else os.getcwd()


def _package_version(name):
    try:
        module = importlib.import_module(name)
        return str(getattr(module, "__version__", "instalado"))
    except Exception as exc:  # noqa: BLE001 - diagnostico best-effort
        return f"error al importar: {exc}"


def main():
    common.utf8_stdout()
    parser = common.make_parser(__doc__.splitlines()[0])
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Carpeta de trabajo prevista (solo para el diagnostico).")
    parser.add_argument("--install", action="store_true", help="Instala tokenizers y datasets con pip.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("01 - Diagnostico del entorno MiLLM-Studio")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"Ejecutable: {sys.executable}")
    print(f"Raiz del repo detectada: {common.REPO_ROOT}")
    if not os.path.isfile(os.path.join(common.REPO_ROOT, "millm_studio", "cli.py")):
        print("AVISO: no se encontro millm_studio/cli.py en la raiz detectada.")
        print("       Subi millm_studio/ junto a training_scripts/ o defini MILLM_REPO.")

    print("")
    print("Paquetes:")
    for name in ("torch", "tokenizers", "datasets", "numpy"):
        if importlib.util.find_spec(name) is None:
            print(f"  - {name}: NO instalado")
        else:
            print(f"  - {name}: {_package_version(name)}")

    print("")
    print("GPU (si hay PyTorch):")
    if importlib.util.find_spec("torch") is None:
        print("  - torch no disponible: se omite el chequeo de CUDA.")
    else:
        try:
            import torch  # import local y opcional

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = props.total_memory / (1024.0 ** 3)
                print(f"  - GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram_gb:.1f} GB | CUDA {torch.version.cuda}")
            else:
                print("  - CUDA no disponible: se entrenaria en CPU (muy lento).")
        except Exception as exc:  # noqa: BLE001
            print(f"  - no se pudo consultar torch: {exc}")

    print("")
    disk_dir = _nearest_existing_dir(os.path.dirname(os.path.abspath(args.work_dir)) or args.work_dir)
    try:
        usage = shutil.disk_usage(disk_dir)
        free_gb = usage.free / (1024.0 ** 3)
        total_gb = usage.total / (1024.0 ** 3)
        print(f"Disco ({disk_dir}): {free_gb:.1f} GB libres de {total_gb:.1f} GB")
        if free_gb < 4.0:
            print("AVISO: menos de 4 GB libres; los checkpoints fp16 pesan ~122 MB cada uno y los .partN duplican espacio.")
    except OSError as exc:
        print(f"Disco: no se pudo consultar ({exc})")

    work_dir = args.work_dir
    if os.path.isdir(work_dir):
        print(f"Carpeta de trabajo '{work_dir}': ya existe")
    else:
        print(f"Carpeta de trabajo '{work_dir}': aun no existe (la crea la receta 02)")

    if args.install:
        print("")
        print("Instalando dependencias livianas (tokenizers, datasets)...")
        common.run_cmd([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "datasets"], dry_run=args.dry_run)
        if not args.dry_run:
            importlib.invalidate_caches()
            for name in ("tokenizers", "datasets"):
                estado = "OK" if importlib.util.find_spec(name) is not None else "FALTA"
                print(f"  - {name}: {estado}")

    print("")
    print("Siguiente paso recomendado: 02_datos_base_es.py (datos + tokenizer BPE 16.384).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
