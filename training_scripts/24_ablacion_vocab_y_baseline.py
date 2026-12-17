#!/usr/bin/env python3
"""24 - Ablacion de linea base (AdamW vs Muon+QK-Norm+z-Loss) y vocabularios por val_bpb.

Objetivo:
    1) Medir de forma controlada el salto de calidad entre una linea base simple
       (--optimizer adamw --use_qk_norm 0 --z_loss 0) y la configuracion estable
       de MiLLM (--optimizer muon --use_qk_norm 1 --z_loss 1e-4) sobre los mismos
       datos y presupuesto de pasos, evaluando ambos con eval --mode numpy y
       val_tokens.bin (val_bpb / val_ppl).
    2) Opcionalmente (--compare_vocabs 8192 12288 16384), comparar tamanos de
       vocabulario BPE sobre los mismos bytes UTF-8 held-out (val_heldout.txt)
       usando val_bpb, que es invariante al vocabulario.

Base requerida:
    <source_work_dir>/data/pretrain_tokens.bin y <source_work_dir>/tokenizer.json
    (idealmente generados con 'millm_studio data --profile v2 --val_mb 2.0' para
    contar con val_tokens.bin, val_meta.json y val_heldout.txt).

Salida:
    <work_dir>/millm_abl_adamw_base/out/millm_pretrain_fp16.pt
    <work_dir>/millm_abl_muon_qknorm/out/millm_pretrain_fp16.pt
    <work_dir>/millm_abl_vocab_<V>/out/millm_pretrain_fp16.pt (si --compare_vocabs)
    <work_dir>/reportes/eval_abl_*.json y .md

Costo aproximado T4:
    15-25 minutos por corrida (800 pasos x batch efectivo 64 x seq_len 512).

Orden recomendado:
    Paso 24 de 24. Despues de 02 (datos base con --val_mb > 0).

Uso:
    python3 training_scripts/24_ablacion_vocab_y_baseline.py --dry_run
    python3 training_scripts/24_ablacion_vocab_y_baseline.py --compare_vocabs 8192 12288 16384 --dry_run
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import _common as common


def _detect_tokenizer_vocab_size(tokenizer_path: str, default: int = 16384) -> int:
    if not os.path.isfile(tokenizer_path):
        return default
    try:
        with open(tokenizer_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        vocab = (data.get("model") or {}).get("vocab") or {}
        added = data.get("added_tokens") or []
        ids = [int(v) for v in vocab.values()] + [int(a["id"]) for a in added if "id" in a]
        if ids:
            return max(ids) + 1
    except Exception:
        pass
    return default


def _reconstruct_corpus_from_bin(
    tokens_bin_path: str,
    tokenizer_path: str,
    out_txt_path: str,
    max_bytes: int = 90 * 1024 * 1024,
) -> str:
    """Reconstruye texto delimitado por <|eos|> desde pretrain_tokens.bin cuando faltan .txt."""
    if common.REPO_ROOT not in sys.path:
        sys.path.insert(0, common.REPO_ROOT)
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id("<|eos|>")
    tokens = np.memmap(tokens_bin_path, dtype=np.uint16, mode="r")

    parent = os.path.dirname(os.path.abspath(out_txt_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = out_txt_path + ".tmp"
    written = 0
    chunk_size = 65536

    with open(tmp_path, "w", encoding="utf-8") as fh:
        cur: List[int] = []
        for start in range(0, len(tokens), chunk_size):
            if written >= max_bytes:
                break
            block = tokens[start : start + chunk_size].tolist()
            for tid in block:
                if eos_id is not None and tid == eos_id:
                    if cur:
                        txt = tok.decode(cur, skip_special_tokens=True).strip()
                        cur = []
                        if txt:
                            line = txt + "\n<|eos|>\n"
                            fh.write(line)
                            written += len(line.encode("utf-8"))
                            if written >= max_bytes:
                                break
                else:
                    cur.append(int(tid))
        if cur and written < max_bytes:
            txt = tok.decode(cur, skip_special_tokens=True).strip()
            if txt:
                fh.write(txt + "\n<|eos|>\n")
    os.replace(tmp_path, out_txt_path)
    return out_txt_path


def _encode_corpus_for_vocab(
    input_txts: Sequence[str],
    tokenizer_path: str,
    out_bin_path: str,
) -> int:
    """Codifica archivos de texto UTF-8 a pretrain_tokens.bin uint16 con el tokenizador dado."""
    if common.REPO_ROOT not in sys.path:
        sys.path.insert(0, common.REPO_ROOT)
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id("<|eos|>")
    parent = os.path.dirname(os.path.abspath(out_bin_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_bin = out_bin_path + ".tmp"
    total_tokens = 0
    buf: List[str] = []

    def _flush(batch: List[str], fout) -> None:
        nonlocal total_tokens
        flat: List[int] = []
        for enc in tok.encode_batch(batch):
            flat.extend(enc.ids)
            if eos_id is not None:
                flat.append(int(eos_id))
        if flat:
            np.asarray(flat, dtype=np.uint16).tofile(fout)
            total_tokens += len(flat)

    with open(tmp_bin, "wb") as fout:
        for path in input_txts:
            if not os.path.isfile(path):
                continue
            cur: List[str] = []
            with open(path, "r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    if line == "<|eos|>\n":
                        doc = "".join(cur).strip()
                        cur = []
                        if doc:
                            buf.append(doc)
                            if len(buf) >= 2048:
                                _flush(buf, fout)
                                buf = []
                    else:
                        cur.append(line)
            if cur:
                doc = "".join(cur).strip()
                if doc:
                    buf.append(doc)
            if buf:
                _flush(buf, fout)
                buf = []
    os.replace(tmp_bin, out_bin_path)
    return total_tokens


def pretrain_cmd(
    work_dir: str,
    steps: int,
    seq_len: int,
    optimizer: str,
    use_qk_norm: int,
    z_loss: str,
    vocab_size: int,
    lr: float,
    muon_lr: float,
    min_lr: float,
    warmup_steps: int,
    chunk_mb: int,
) -> List[str]:
    eval_every = max(50, steps // 4)
    return [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", optimizer,
        "--use_qk_norm", str(use_qk_norm),
        "--z_loss", str(z_loss),
        "--vocab_size", str(vocab_size),
        "--hidden_size", "640",
        "--num_layers", "10",
        "--target_steps", str(steps),
        "--total_steps", str(steps),
        "--batch_size", "16",
        "--grad_accum", "4",
        "--seq_len", str(seq_len),
        "--lr", str(lr),
        "--muon_lr", str(muon_lr),
        "--min_lr", str(min_lr),
        "--warmup_steps", str(warmup_steps),
        "--save_every", str(max(1, steps // 4)),
        "--log_every", "50",
        "--eval_every", str(eval_every),
        "--chunk_mb", str(chunk_mb),
    ]


def eval_numpy_cmd(
    model_dir: str,
    ckpt_name: str,
    seq_len: int,
    out_json: str,
    out_md: str,
    val_bin: Optional[str] = None,
    val_meta: Optional[str] = None,
    val_text: Optional[str] = None,
) -> List[str]:
    cmd = [
        "eval",
        "--mode", "numpy",
        "--model_dir", model_dir,
        "--ckpts", ckpt_name,
        "--val_seq_len", str(seq_len),
        "--prompts", "Hola, ¿quién sos?",
        "--out_json", out_json,
        "--out_md", out_md,
    ]
    if val_bin:
        cmd.extend(["--val_bin", val_bin])
        if val_meta:
            cmd.extend(["--val_meta", val_meta])
    if val_text:
        cmd.extend(["--val_text", val_text])
    return cmd


def _read_first_eval_row(json_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        rows = payload.get("results") or []
        if rows and isinstance(rows[0], dict):
            return rows[0]
    except Exception:
        return None
    return None


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser(
        "24 - Ablacion de linea base (AdamW vs Muon+QK-Norm+z-Loss) y comparacion de vocabularios."
    )
    parser.add_argument(
        "--work_dir",
        default="/content",
        help="Carpeta raiz donde se crean los work_dirs de ablacion y reportes/ (default /content).",
    )
    parser.add_argument(
        "--source_work_dir",
        default="/content/mi_llm",
        help="Work_dir base con data/ y tokenizer.json (receta 02).",
    )
    parser.add_argument("--steps", type=int, default=800, help="Pasos por corrida (default 800).")
    parser.add_argument("--seq_len", type=int, default=512, help="Longitud de secuencia (default 512).")
    parser.add_argument(
        "--compare_vocabs",
        type=int,
        nargs="+",
        default=None,
        help="Tamanos de vocabulario a comparar con val_bpb (ej. 8192 12288 16384).",
    )
    parser.add_argument(
        "--skip_baseline",
        action="store_true",
        help="Omite la parte 1 (AdamW base vs Muon+QK-Norm+z-Loss).",
    )
    parser.add_argument(
        "--skip_vocab",
        action="store_true",
        help="Omite la parte 2 (comparacion de vocabularios).",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=0,
        help="MB maximos por .partN al exportar (default 0 = sin fragmentos en ablaciones).",
    )
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("24 - Ablacion Baseline (AdamW vs Muon+QK-Norm) y Vocabularios (val_bpb)")
    common.check_repo(args.dry_run)
    if args.steps < 1:
        common.fail("--steps debe ser >= 1.")
    if args.seq_len < 16:
        common.fail("--seq_len debe ser >= 16.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")
    if args.compare_vocabs is not None:
        for vocab_val in args.compare_vocabs:
            if vocab_val < 264:
                common.fail(f"Cada vocabulario en --compare_vocabs debe ser >= 264 (recibido: {vocab_val}).")

    work_dir = os.path.abspath(args.work_dir)
    source_work_dir = os.path.abspath(args.source_work_dir)
    src_data_dir = os.path.join(source_work_dir, "data")
    tokens_bin = os.path.join(src_data_dir, "pretrain_tokens.bin")
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    val_bin = os.path.join(src_data_dir, "val_tokens.bin")
    val_meta = os.path.join(src_data_dir, "val_meta.json")
    val_heldout = os.path.join(src_data_dir, "val_heldout.txt")
    report_dir = os.path.join(work_dir, "reportes")

    lr = 6e-4
    muon_lr = 0.02
    min_lr = 6e-5
    warmup = max(10, min(50, args.steps // 8))
    src_vocab = _detect_tokenizer_vocab_size(tokenizer, default=16384)

    summary_rows: List[Dict[str, Any]] = []

    # ----------------------------------------------------------------------- #
    # Parte 1: Linea base AdamW sin QK-Norm/z-Loss vs Muon + QK-Norm + z-Loss
    # ----------------------------------------------------------------------- #
    if args.skip_baseline:
        print("[parte 1] omitida por --skip_baseline.", flush=True)
    else:
        common.print_header("Parte 1: AdamW base vs Muon + QK-Norm + z-Loss")
        common.require_paths(
            [tokens_bin, tokenizer],
            args.dry_run,
            hint="Corre 02_datos_base_es.py (o python -m millm_studio data --profile v2 --val_mb 2.0) primero.",
        )

        baseline_specs = [
            (
                "adamw_base",
                os.path.join(work_dir, "millm_abl_adamw_base"),
                "adamw",
                0,
                "0",
            ),
            (
                "muon_qknorm",
                os.path.join(work_dir, "millm_abl_muon_qknorm"),
                "muon",
                1,
                "1e-4",
            ),
        ]

        use_val_bin: Optional[str] = None
        use_val_meta: Optional[str] = None
        if args.dry_run or os.path.isfile(val_bin):
            use_val_bin = val_bin
            if args.dry_run and not os.path.isfile(val_bin):
                print(f"[dry-run] Aviso: si no existe {val_bin}, generar con data --val_mb 2.0.")
            if args.dry_run or os.path.isfile(val_meta):
                use_val_meta = val_meta
        else:
            common.warn(
                f"No se encontro {val_bin}; Parte 1 evaluara solo generacion (--prompts) sin val_bpb."
            )

        common.ensure_dir(report_dir, args.dry_run)
        for tag, run_dir, opt_name, qk_norm, z_loss in baseline_specs:
            print(
                f"\n[{tag}] work_dir={run_dir} | optimizer={opt_name} "
                f"use_qk_norm={qk_norm} z_loss={z_loss} | steps={args.steps} seq_len={args.seq_len}",
                flush=True,
            )
            common.prepare_specialist_work_dir(
                run_dir,
                source_work_dir,
                dry_run=args.dry_run,
                link_data=True,
                link_pretrain=False,
            )
            common.reset_checkpoint(run_dir, common.RESUME_PRETRAIN, args.dry_run)
            common.run_millm(
                pretrain_cmd(
                    work_dir=run_dir,
                    steps=args.steps,
                    seq_len=args.seq_len,
                    optimizer=opt_name,
                    use_qk_norm=qk_norm,
                    z_loss=z_loss,
                    vocab_size=src_vocab,
                    lr=lr,
                    muon_lr=muon_lr,
                    min_lr=min_lr,
                    warmup_steps=warmup,
                    chunk_mb=args.chunk_mb,
                ),
                args.dry_run,
            )

            out_pt = os.path.join(run_dir, "out", "millm_pretrain_fp16.pt")
            eval_ckpt = os.path.join(run_dir, "millm_pretrain_fp16.pt")
            common.link_or_copy(out_pt, eval_ckpt, args.dry_run)

            eval_json = os.path.join(report_dir, f"eval_abl_{tag}.json")
            eval_md = os.path.join(report_dir, f"eval_abl_{tag}.md")
            common.run_millm(
                eval_numpy_cmd(
                    model_dir=run_dir,
                    ckpt_name="millm_pretrain_fp16.pt",
                    seq_len=args.seq_len,
                    out_json=eval_json,
                    out_md=eval_md,
                    val_bin=use_val_bin,
                    val_meta=use_val_meta,
                ),
                args.dry_run,
            )
            if not args.dry_run:
                common.report_artifact(out_pt, f"abl_{tag}_fp16.pt")
                row = _read_first_eval_row(eval_json)
                if row:
                    summary_rows.append({"experimento": tag, "vocab": src_vocab, **row})

    # ----------------------------------------------------------------------- #
    # Parte 2: Comparacion justa de vocabularios con val_bpb sobre val_heldout
    # ----------------------------------------------------------------------- #
    if args.skip_vocab or not args.compare_vocabs:
        if args.skip_vocab:
            print("\n[parte 2] omitida por --skip_vocab.", flush=True)
        else:
            print(
                "\n[parte 2] no se paso --compare_vocabs; para comparar vocabularios usa "
                "ej.: --compare_vocabs 8192 12288 16384",
                flush=True,
            )
    else:
        common.print_header("Parte 2: Comparacion de vocabularios por val_bpb (mismos bytes held-out)")
        cand_es = os.path.join(src_data_dir, "tok_es.txt")
        cand_code = os.path.join(src_data_dir, "tok_code.txt")
        cand_raw = os.path.join(src_data_dir, "pretrain_raw.txt")

        existing_txts = [p for p in (cand_es, cand_code) if os.path.isfile(p)]
        if not existing_txts and os.path.isfile(cand_raw):
            existing_txts = [cand_raw]

        if args.dry_run:
            if existing_txts:
                tok_inputs = existing_txts
            else:
                print(
                    f"[dry-run] Aviso: faltarian {cand_es} / {cand_code} (o {cand_raw}) "
                    "para re-entrenar tokenizadores.",
                    flush=True,
                )
                tok_inputs = [cand_es, cand_code]
            use_val_text: Optional[str] = val_heldout
            if not os.path.isfile(val_heldout):
                print(
                    f"[dry-run] Aviso: faltaria {val_heldout} para --val_text.",
                    flush=True,
                )
        else:
            if not existing_txts:
                if os.path.isfile(tokens_bin) and os.path.isfile(tokenizer):
                    common.warn(
                        "No se encontraron tok_es.txt/tok_code.txt/pretrain_raw.txt (data_pipeline "
                        "los limpia tras empaquetar); reconstruyendo corpus temporal desde pretrain_tokens.bin..."
                    )
                    reconstructed = os.path.join(work_dir, "millm_abl_corpus_reconstructed.txt")
                    _reconstruct_corpus_from_bin(tokens_bin, tokenizer, reconstructed)
                    existing_txts = [reconstructed]
                else:
                    common.fail(
                        f"Faltan textos ({cand_es}, {cand_code}, {cand_raw}) y {tokens_bin} "
                        "en --source_work_dir para re-entrenar tokenizadores."
                    )
            tok_inputs = existing_txts
            if os.path.isfile(val_heldout):
                use_val_text = val_heldout
            else:
                common.warn(f"No se encontro {val_heldout}; eval se ejecutara sin --val_text.")
                use_val_text = None

        common.ensure_dir(report_dir, args.dry_run)
        for vocab_size in args.compare_vocabs:
            vdir = os.path.join(work_dir, f"millm_abl_vocab_{vocab_size}")
            v_tok = os.path.join(vdir, "tokenizer.json")
            v_data = os.path.join(vdir, "data")
            v_out = os.path.join(vdir, "out")
            v_ckpt_dir = os.path.join(vdir, "checkpoints")
            v_bin = os.path.join(v_data, "pretrain_tokens.bin")

            print(f"\n[vocab={vocab_size}] preparando {vdir}...", flush=True)
            common.ensure_dir(vdir, args.dry_run)
            common.ensure_dir(v_data, args.dry_run)
            common.ensure_dir(v_out, args.dry_run)
            common.ensure_dir(v_ckpt_dir, args.dry_run)

            common.run_millm(
                [
                    "tokenizer",
                    "--inputs",
                    *tok_inputs,
                    "--output", v_tok,
                    "--vocab_size", str(vocab_size),
                ],
                args.dry_run,
            )

            if not args.dry_run:
                n_toks = _encode_corpus_for_vocab(tok_inputs, v_tok, v_bin)
                print(f"    corpus codificado para vocab={vocab_size}: {n_toks:,} tokens -> {v_bin}", flush=True)

            common.reset_checkpoint(vdir, common.RESUME_PRETRAIN, args.dry_run)
            common.run_millm(
                pretrain_cmd(
                    work_dir=vdir,
                    steps=args.steps,
                    seq_len=args.seq_len,
                    optimizer="muon",
                    use_qk_norm=1,
                    z_loss="1e-4",
                    vocab_size=vocab_size,
                    lr=lr,
                    muon_lr=muon_lr,
                    min_lr=min_lr,
                    warmup_steps=warmup,
                    chunk_mb=args.chunk_mb,
                ),
                args.dry_run,
            )

            out_pt = os.path.join(v_out, "millm_pretrain_fp16.pt")
            eval_ckpt = os.path.join(vdir, "millm_pretrain_fp16.pt")
            common.link_or_copy(out_pt, eval_ckpt, args.dry_run)

            eval_json = os.path.join(report_dir, f"eval_abl_vocab_{vocab_size}.json")
            eval_md = os.path.join(report_dir, f"eval_abl_vocab_{vocab_size}.md")
            common.run_millm(
                eval_numpy_cmd(
                    model_dir=vdir,
                    ckpt_name="millm_pretrain_fp16.pt",
                    seq_len=args.seq_len,
                    out_json=eval_json,
                    out_md=eval_md,
                    val_text=use_val_text,
                ),
                args.dry_run,
            )
            if not args.dry_run:
                common.report_artifact(out_pt, f"abl_vocab_{vocab_size}_fp16.pt")
                row = _read_first_eval_row(eval_json)
                if row:
                    summary_rows.append({"experimento": f"vocab_{vocab_size}", "vocab": vocab_size, **row})

    if not args.dry_run and summary_rows:
        common.print_header("Resumen comparativo (val_bpb / val_ppl)")
        print("| Experimento | Vocab | val_bpb | val_ppl | val_loss | eval_bytes |", flush=True)
        print("| --- | ---: | ---: | ---: | ---: | ---: |", flush=True)
        for row in summary_rows:
            bpb = f"{row['val_bpb']:.4f}" if row.get("val_bpb") is not None else "-"
            ppl = f"{row['val_ppl']:.2f}" if row.get("val_ppl") is not None else "-"
            vloss = f"{row['val_loss']:.4f}" if row.get("val_loss") is not None else "-"
            ebytes = str(row.get("eval_bytes", "-"))
            print(
                f"| {row['experimento']} | {row['vocab']} | {bpb} | {ppl} | {vloss} | {ebytes} |",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
