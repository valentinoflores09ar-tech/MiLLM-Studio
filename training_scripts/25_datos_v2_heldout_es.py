#!/usr/bin/env python3
"""25 - Construir dataset v2 en espanol + codigo con split held-out (val_tokens.bin / val_meta.json).

Objetivo:
    Orquestar `python -m millm_studio data` con perfil `v2` (FineWeb-2 spa_Latn +
    Wikipedia ES + UltraChat/SmolTalk ES + OASST1/2 ES + SpanishCasualChat + codigo)
    y reserva deterministica held-out (`--val_mb`, default 4.0 MB; `--wiki_mb`, default 320 MB) para medir
    val_bpb y val_ppl sin fuga entre train y validacion.

Base requerida:
    Ninguna (descarga en streaming en Colab o local con internet + datasets/tokenizers).
    Opcional: --custom_jsonl con lineas {"user": "...", "assistant": "..."}.

Salida:
    <work_dir>/data/pretrain_tokens.bin   (uint16 memmap para pretrain)
    <work_dir>/data/sft_chat.jsonl        (pares user/assistant para SFT)
    <work_dir>/data/val_tokens.bin        (split held-out si --val_mb > 0)
    <work_dir>/data/val_meta.json         (bytes UTF-8 reales y bytes_per_token)
    <work_dir>/data/val_heldout.txt       (texto held-out para comparar vocabs)
    <work_dir>/tokenizer.json             (Byte-Level BPE entrenado sobre train)

Costo aproximado T4:
    30-60 minutos (streaming FineWeb-2/Wikipedia/datasets + BPE + tokenizado).

Orden recomendado:
    Paso 25 de 40. Despues de 01_preparar_entorno.py. Antes de 28/29 (pretrain 88M/250M) y 24/16 (eval).

Uso:
    python3 training_scripts/25_datos_v2_heldout_es.py --work_dir /content/mi_llm [--vocab_size 16384] [--dry_run]
"""

import json
import math
import os

import _common as common


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("25 - Dataset v2 en espanol + codigo con split held-out (val_bpb).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Carpeta de trabajo destino.")
    parser.add_argument("--profile", choices=["v1", "v2"], default="v2", help="Perfil de fuentes (default v2).")
    parser.add_argument("--wiki_mb", type=int, default=320, help="MB objetivo de texto ES base (default 320).")
    parser.add_argument("--vocab_size", type=int, default=16384, help="Tamano del vocabulario BPE (default 16384).")
    parser.add_argument("--val_mb", type=float, default=4.0, help="MB reservados como held-out (0 = desactivar; default 4.0).")
    parser.add_argument("--custom_jsonl", default="", help="Opcional: JSONL propio {user, assistant} para sumar al dataset.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("25 - Dataset v2 (espanol + codigo) + split held-out")
    common.check_repo(args.dry_run)
    if args.wiki_mb <= 0:
        common.fail("--wiki_mb debe ser > 0.")
    if args.vocab_size < 264:
        common.fail("--vocab_size debe ser >= 264.")
    if not math.isfinite(args.val_mb) or args.val_mb < 0.0:
        common.fail("--val_mb debe ser finito y >= 0.")
    if args.custom_jsonl:
        common.require_paths([args.custom_jsonl], args.dry_run, hint="Corregi --custom_jsonl o quitalo.")

    work_dir = os.path.abspath(args.work_dir)
    cmd = [
        "data",
        "--work_dir", work_dir,
        "--profile", str(args.profile),
        "--wiki_mb", str(args.wiki_mb),
        "--vocab_size", str(args.vocab_size),
        "--val_mb", str(args.val_mb),
    ]
    if args.custom_jsonl:
        cmd.extend(["--custom_jsonl", os.path.abspath(args.custom_jsonl)])

    print(
        f"Perfil={args.profile} | wiki_mb={args.wiki_mb} | vocab_size={args.vocab_size} | "
        f"val_mb={args.val_mb:g}"
    )
    print("Se construiran: data/pretrain_tokens.bin, data/sft_chat.jsonl, tokenizer.json y split held-out.")
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        tokenizer = os.path.join(work_dir, "tokenizer.json")
        bin_path = os.path.join(work_dir, "data", "pretrain_tokens.bin")
        sft_path = os.path.join(work_dir, "data", "sft_chat.jsonl")
        val_bin = os.path.join(work_dir, "data", "val_tokens.bin")
        val_meta = os.path.join(work_dir, "data", "val_meta.json")
        val_txt = os.path.join(work_dir, "data", "val_heldout.txt")

        common.require_paths([tokenizer, bin_path, sft_path], hint="Revisa la salida de `millm_studio data`.")
        tokens = os.path.getsize(bin_path) // 2
        print("")
        print(f"tokenizer.json: {common.file_size_mb(tokenizer):.2f} MB")
        print(f"pretrain_tokens.bin: {common.file_size_mb(bin_path):.1f} MB (~{tokens:,} tokens)")
        print(f"sft_chat.jsonl: {common.file_size_mb(sft_path):.1f} MB ({common.count_lines(sft_path):,} ejemplos)")
        if args.val_mb > 0.0 and os.path.isfile(val_bin):
            print(f"val_tokens.bin: {common.file_size_mb(val_bin):.2f} MB ({os.path.getsize(val_bin) // 2:,} tokens)")
            if os.path.isfile(val_meta):
                with open(val_meta, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                print(
                    f"val_meta.json: bytes_per_token={meta.get('bytes_per_token')} | "
                    f"val_docs={meta.get('val_docs')} | val_utf8_bytes={meta.get('val_utf8_bytes')}"
                )
            if os.path.isfile(val_txt):
                print(f"val_heldout.txt: {common.file_size_mb(val_txt):.2f} MB")
        print("")
        print("Siguiente paso recomendado: 28_pretrain_88m_es.py (o 29_pretrain_250m_es.py si vocab=32000).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
