#!/usr/bin/env python3
"""02 - Construir el dataset base (espanol + codigo) y el tokenizer BPE de 16.384 tokens.

Objetivo:
    Ejecutar `python -m millm_studio data` para descargar Wikipedia ES + Alpaca ES +
    datasets de codigo, entrenar el tokenizer Byte-Level BPE propio (16.384 tokens)
    y empaquetar todo en:
      <work_dir>/data/pretrain_tokens.bin   (uint16 memmap para pretrain)
      <work_dir>/data/sft_chat.jsonl        (~96k pares {"user","assistant","source"})
      <work_dir>/tokenizer.json

Base requerida:
    Ninguna (descarga todo en Colab). Opcional: un JSONL propio con lineas
    {"user": "...", "assistant": "..."} pasado con --custom_jsonl (se repite x10
    y se agrega tanto a pretrain como a SFT).

Salida:
    <work_dir>/data/pretrain_tokens.bin, <work_dir>/data/sft_chat.jsonl y
    <work_dir>/tokenizer.json. Default de work_dir: /content/mi_llm.

Costo aproximado T4:
    25-50 minutos (descarga en streaming + entrenamiento del tokenizer + tokenizado).

Orden recomendado:
    Paso 2 de 20 (despues de 01_preparar_entorno.py; antes de 03 y 05).

Uso:
    python3 /content/training_scripts/02_datos_base_es.py --work_dir /content/mi_llm [--wiki_mb 220] [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("02 - Datos base (espanol + codigo) y tokenizer BPE 16.384.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Carpeta de trabajo base.")
    parser.add_argument("--wiki_mb", type=int, default=220, help="MB de Wikipedia ES a usar (default 220).")
    parser.add_argument("--vocab_size", type=int, default=16384, help="Vocab del tokenizer BPE (default 16384).")
    parser.add_argument("--custom_jsonl", default="", help="Opcional: JSONL propio {user, assistant} para sumar al dataset.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("02 - Datos base + tokenizer BPE")
    common.check_repo(args.dry_run)
    if args.vocab_size != 16384:
        common.warn("el plan usa vocab_size=16384; un vocab distinto cambia los checkpoints y no es compatible con los especialistas.")
    if args.wiki_mb <= 0:
        common.fail("--wiki_mb debe ser > 0.")
    if args.custom_jsonl:
        common.require_paths([args.custom_jsonl], args.dry_run, hint="Corregi --custom_jsonl o quitalo.")

    work_dir = os.path.abspath(args.work_dir)
    cmd = [
        "data",
        "--work_dir", work_dir,
        "--wiki_mb", str(args.wiki_mb),
        "--vocab_size", str(args.vocab_size),
    ]
    if args.custom_jsonl:
        cmd += ["--custom_jsonl", os.path.abspath(args.custom_jsonl)]

    print("Se construiran: data/pretrain_tokens.bin, data/sft_chat.jsonl y tokenizer.json")
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        tokenizer = os.path.join(work_dir, "tokenizer.json")
        bin_path = os.path.join(work_dir, "data", "pretrain_tokens.bin")
        sft_path = os.path.join(work_dir, "data", "sft_chat.jsonl")
        common.require_paths([tokenizer, bin_path, sft_path], hint="Revisa la salida de `millm_studio data`.")
        tokens = os.path.getsize(bin_path) // 2
        print("")
        print(f"tokenizer.json: {common.file_size_mb(tokenizer):.2f} MB")
        print(f"pretrain_tokens.bin: {common.file_size_mb(bin_path):.1f} MB (~{tokens:,} tokens)")
        print(f"sft_chat.jsonl: {common.file_size_mb(sft_path):.1f} MB ({common.count_lines(sft_path):,} ejemplos)")
        print("")
        print("Siguiente paso recomendado: 03_datos_codigo_jsonl.py y 04_curar_sft_codigo.py (datos de codigo),")
        print("luego 05_pretrain_base_53m.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
