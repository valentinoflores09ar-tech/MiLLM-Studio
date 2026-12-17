#!/usr/bin/env python3
"""27 - Entrenar tokenizador Byte-Level BPE propio (presets 8k / 12k / 16k / 32k).

Objetivo:
    Entrenar un tokenizador Byte-Level BPE propio via `python -m millm_studio tokenizer`
    a partir de archivos UTF-8 locales (--inputs o deteccion automatica en <work_dir>/data/)
    con preset 8k/12k/16k/32k (sobreescribible con --vocab_size). Cuando no es --dry_run
    y `tokenizers` esta instalado, reporta la razon bytes/token en una muestra corta de
    espanol y de codigo Python.

Base requerida:
    Archivos UTF-8 en --inputs o en <work_dir>/data/ (por ejemplo data/val_heldout.txt,
    data/curriculum_estrecho_es.txt o cualquier data/*.txt).

Salida:
    <work_dir>/tokenizer.json (o la ruta pasada en --output).

Costo aproximado T4:
    5-60 segundos en CPU segun tamano del corpus (no requiere GPU).

Orden recomendado:
    Paso 27 de 40. Despues de 25 o 26 (datos); antes de pre-entrenar con vocabulario propio.

Uso:
    python3 training_scripts/27_tokenizer_bpe_custom.py --work_dir /content/mi_llm --preset 16k --dry_run
    python3 training_scripts/27_tokenizer_bpe_custom.py --inputs data/curriculum_estrecho_es.txt --preset 8k --dry_run
"""

import glob
import os
from typing import List

import _common as common


VOCAB_PRESETS = {
    "8k": 8192,
    "12k": 12288,
    "16k": 16384,
    "32k": 32000,
}

_SAMPLE_ES = (
    "El modelo de lenguaje aprende a estructurar oraciones claras en espanol, "
    "manteniendo coherencia entre la idea principal y los detalles cotidianos."
)
_SAMPLE_CODE = (
    "def suma_pares(numeros):\n"
    "    return sum(n for n in numeros if n % 2 == 0)\n"
)


def _discover_inputs(work_dir: str) -> List[str]:
    data_dir = os.path.join(work_dir, "data")
    if not os.path.isdir(data_dir):
        return []
    all_txts = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    if not all_txts:
        return []
    train_txts = [p for p in all_txts if "heldout" not in os.path.basename(p).lower()]
    if train_txts:
        return train_txts
    val_heldout = os.path.join(data_dir, "val_heldout.txt")
    if os.path.isfile(val_heldout):
        return [val_heldout]
    return all_txts


def _report_compression(tok_path: str) -> None:
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("Nota: paquete 'tokenizers' no disponible para calcular bytes/token.")
        return

    if not os.path.isfile(tok_path):
        return
    tok = Tokenizer.from_file(tok_path)
    es_ids = tok.encode(_SAMPLE_ES).ids
    code_ids = tok.encode(_SAMPLE_CODE).ids
    es_bytes = len(_SAMPLE_ES.encode("utf-8"))
    code_bytes = len(_SAMPLE_CODE.encode("utf-8"))
    tot_bytes = es_bytes + code_bytes
    tot_toks = max(1, len(es_ids) + len(code_ids))
    print("")
    print("Razon de compresion (bytes/token):")
    print(f"  espanol: {es_bytes / max(1, len(es_ids)):.3f} bytes/token ({es_bytes} B / {len(es_ids)} tok)")
    print(f"  codigo:  {code_bytes / max(1, len(code_ids)):.3f} bytes/token ({code_bytes} B / {len(code_ids)} tok)")
    print(f"  global:  {tot_bytes / tot_toks:.3f} bytes/token")


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("27 - Entrenar tokenizador Byte-Level BPE propio (8k/12k/16k/32k).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir destino (default /content/mi_llm).")
    parser.add_argument("--inputs", nargs="+", default=None, help="Archivos UTF-8 de entrenamiento (default: data/*.txt).")
    parser.add_argument("--output", default="", help="Ruta de salida (default <work_dir>/tokenizer.json).")
    parser.add_argument("--preset", choices=["8k", "12k", "16k", "32k"], default="16k", help="Tamano preset (default 16k).")
    parser.add_argument("--vocab_size", type=int, default=None, help="Sobreescribe el vocab_size del preset.")
    parser.add_argument("--min_frequency", type=int, default=2, help="Frecuencia minima de pares BPE (default 2).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("27 - Tokenizador Byte-Level BPE propio")
    common.check_repo(args.dry_run)

    vocab_size = args.vocab_size if args.vocab_size is not None else VOCAB_PRESETS[args.preset]
    if vocab_size < 264:
        common.fail("--vocab_size debe ser >= 264.")
    if args.min_frequency < 1:
        common.fail("--min_frequency debe ser >= 1.")

    work_dir = os.path.abspath(args.work_dir)
    out_path = os.path.abspath(args.output) if args.output else os.path.join(work_dir, "tokenizer.json")

    if args.inputs:
        inputs = [os.path.abspath(p) for p in args.inputs]
        common.require_paths(inputs, args.dry_run, hint="Verifica las rutas pasadas en --inputs.")
    else:
        discovered = _discover_inputs(work_dir)
        if discovered:
            inputs = discovered
        else:
            fallback = os.path.join(work_dir, "data", "val_heldout.txt")
            msg = (
                f"No se encontraron archivos .txt en {os.path.join(work_dir, 'data')}. "
                "Genera datos con 25/26 o pasa rutas en --inputs."
            )
            if args.dry_run:
                print(f"[dry-run] Aviso: {msg}")
                inputs = [fallback]
            else:
                common.fail(msg)

    print(
        f"Preset={args.preset} | vocab_size={vocab_size:,} | min_frequency={args.min_frequency} | "
        f"inputs={len(inputs)} | salida={out_path}"
    )
    common.ensure_dir(os.path.dirname(out_path), args.dry_run)

    cmd = [
        "tokenizer",
        "--inputs",
        *inputs,
        "--output", out_path,
        "--vocab_size", str(vocab_size),
        "--min_frequency", str(args.min_frequency),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.require_paths([out_path], hint="Revisa la salida de `millm_studio tokenizer`.")
        print(f"Tokenizador guardado: {out_path} ({common.file_size_mb(out_path):.2f} MB)")
        _report_compression(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
