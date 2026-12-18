#!/usr/bin/env python3
"""38 - Release Gate v1.4.0: evaluacion con 20 prompts golden + val_bpb/val_ppl.

Objetivo:
    Orquestar la evaluacion integral de calidad (Release Gate) llamando a
    `millm_studio eval` en modo `numpy` (sin torch, ideal PC 4 GB) o `local`
    con los 20 prompts golden con rubrica automatica (--golden: identidad,
    codigo Python ejecutable, razonamiento y conocimiento) y medicion de
    bits-per-byte held-out (--val_bin + --val_meta o --val_text alternativo),
    generando reportes Markdown y JSON completos.

Base requerida:
    <model_dir>/tokenizer.json y al menos un checkpoint (.pt o .safetensors).
    Para val_bpb: <model_dir>/data/val_tokens.bin (+ val_meta.json) o --val_text.

Salida:
    <out_md>   (default <model_dir>/reportes/release_gate.md)
    <out_json> (default <model_dir>/reportes/release_gate.json)

Costo aproximado:
    PC local (--mode numpy [--int8]): ~1-4 min en 53.5M; ~4-12 min en 120M-150M.

Orden recomendado:
    Paso 38 de 40. Despues de entrenar/fusionar/DPO (34, 36 o 37).
    Antes de 39_exportar_release_hf_ollama.py.

Uso:
    python3 training_scripts/38_eval_golden_y_val_bpb.py --model_dir /content/mi_llm [--dry_run]
    python3 training_scripts/38_eval_golden_y_val_bpb.py --model_dir ./mi_modelo --ckpts millm_dpo_fp16.pt --int8 --dry_run
"""

import json
import os
import re
import shutil
from typing import Dict, List, Optional

import _common as common


EXTRA_ARTIFACTS: Dict[str, tuple] = {
    "knowledge": ("millm_knowledge", "out/millm_sft_fp16.pt"),
    "writing": ("millm_writing", "out/millm_sft_fp16.pt"),
}


def _safe_filename(path_or_token: str) -> str:
    base = os.path.basename(path_or_token)
    ext = ".safetensors" if base.endswith(".safetensors") else ".pt"
    stem = base[: -len(ext)] if base.endswith(ext) else base
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "ckpt"
    return cleaned + ext


def _needs_staging(tokens: List[str], model_dir: str) -> bool:
    for tok in tokens:
        if tok == "auto":
            continue
        if tok in common.ARTIFACTS or tok in EXTRA_ARTIFACTS:
            return True
        if os.path.isabs(tok) or "/" in tok or "\\" in tok:
            return True
        direct = os.path.join(model_dir, tok)
        out_cand = os.path.join(model_dir, "out", tok)
        if not os.path.isfile(direct) and os.path.isfile(out_cand):
            return True
    return False


def _stage_file_inside(src: str, dst: str, dry_run: bool = False) -> None:
    """Copia o crea enlace duro dentro de stage_dir para que os.path.realpath quede acotado."""
    if dry_run:
        print(f"[dry-run] stage {dst} <- {src}", flush=True)
        return
    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)
    if src_abs == dst_abs:
        return
    if os.path.lexists(dst_abs):
        if os.path.islink(dst_abs):
            os.unlink(dst_abs)
        elif os.path.samefile(src_abs, dst_abs):
            return
        else:
            os.remove(dst_abs)
    parent = os.path.dirname(dst_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        os.link(src_abs, dst_abs)
    except OSError:
        shutil.copy2(src_abs, dst_abs)


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("38 - Evaluacion Release Gate (20 prompts golden + val_bpb).")
    parser.add_argument("--mode", choices=["numpy", "local"], default="numpy", help="Motor de inferencia (default numpy).")
    parser.add_argument("--model_dir", "--work_dir", dest="model_dir", default="/content/mi_llm", help="Carpeta con tokenizer.json y checkpoints.")
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=["auto"],
        help="Checkpoints (.pt/.safetensors dentro de model_dir, rutas, tokens BTM o 'auto').",
    )
    parser.add_argument("--eval_dir", default="", help="Carpeta temporal para staging si se pasan rutas externas o de out/.")
    parser.add_argument("--val_bin", default="", help="Split held-out val_tokens.bin (default <model_dir>/data/val_tokens.bin si existe).")
    parser.add_argument("--val_meta", default="", help="Archivo val_meta.json opcional asociado a --val_bin.")
    parser.add_argument("--val_text", default="", help="Archivo held-out val_heldout.txt alternativo para comparar vocabs.")
    parser.add_argument("--val_seq_len", type=int, default=512)
    parser.add_argument("--val_max_blocks", type=int, default=32)
    parser.add_argument("--skip_golden", action="store_true", help="Desactiva --golden (solo val_bpb / prompts default).")
    parser.add_argument("--rubric_file", default="", help="JSON alternativo de prompts con rubrica (reemplaza --golden).")
    parser.add_argument("--out_md", default="", help="Reporte Markdown (default <model_dir>/reportes/release_gate.md).")
    parser.add_argument("--out_json", default="", help="Reporte JSON (default <model_dir>/reportes/release_gate.json).")
    parser.add_argument("--temperature", type=float, default=0.45)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--verifier_timeout", type=float, default=5.0)
    parser.add_argument("--int8", action="store_true", help="Activa cuantizacion dinamica int8 en CPU.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("38 - Release Gate v1.4.0 (Golden 20 prompts + val_bpb)")
    common.check_repo(args.dry_run)
    if args.val_seq_len < 8 or args.val_max_blocks < 1:
        common.fail("--val_seq_len debe ser >= 8 y --val_max_blocks >= 1.")
    if args.max_new_tokens < 1 or args.verifier_timeout <= 0.0:
        common.fail("--max_new_tokens debe ser >= 1 y --verifier_timeout > 0.")

    model_dir = os.path.abspath(args.model_dir)
    tokenizer = os.path.join(model_dir, "tokenizer.json")
    out_md = os.path.abspath(args.out_md) if args.out_md else os.path.join(model_dir, "reportes", "release_gate.md")
    out_json = os.path.abspath(args.out_json) if args.out_json else os.path.join(model_dir, "reportes", "release_gate.json")

    required = [tokenizer]
    if args.rubric_file:
        required.append(os.path.abspath(args.rubric_file))
    if args.val_bin:
        required.append(os.path.abspath(args.val_bin))
    if args.val_meta:
        required.append(os.path.abspath(args.val_meta))
    if args.val_text:
        required.append(os.path.abspath(args.val_text))
    common.require_paths(required, args.dry_run, hint="Revisa --model_dir (debe contener tokenizer.json) y rutas de evaluacion.")

    eval_model_dir = model_dir
    eval_ckpts = list(args.ckpts)
    if _needs_staging(eval_ckpts, model_dir):
        stage_dir = os.path.abspath(args.eval_dir) if args.eval_dir else os.path.join(model_dir, "_eval_stage")
        common.ensure_dir(stage_dir, args.dry_run)
        _stage_file_inside(tokenizer, os.path.join(stage_dir, "tokenizer.json"), args.dry_run)
        staged_names: List[str] = []
        used = set()
        for tok in eval_ckpts:
            if tok in common.ARTIFACTS:
                src = common.artifact_path(tok, os.path.dirname(model_dir))
            elif tok in EXTRA_ARTIFACTS:
                sub, rel = EXTRA_ARTIFACTS[tok]
                src = os.path.join(os.path.dirname(model_dir), sub, rel)
            elif os.path.isabs(tok) or "/" in tok or "\\" in tok:
                src = os.path.abspath(tok)
            else:
                out_cand = os.path.join(model_dir, "out", tok)
                src = out_cand if os.path.isfile(out_cand) else os.path.join(model_dir, tok)
            if not args.dry_run and not os.path.isfile(src):
                common.fail(f"No existe el checkpoint a evaluar: {src}")
            dst_name = _safe_filename(tok)
            if dst_name in used:
                stem, ext = os.path.splitext(dst_name)
                idx = 2
                while f"{stem}_{idx}{ext}" in used:
                    idx += 1
                dst_name = f"{stem}_{idx}{ext}"
            used.add(dst_name)
            _stage_file_inside(src, os.path.join(stage_dir, dst_name), args.dry_run)
            staged_names.append(dst_name)
        eval_model_dir = stage_dir
        eval_ckpts = staged_names

    use_val_bin: Optional[str] = None
    use_val_meta: Optional[str] = None
    use_val_text: Optional[str] = os.path.abspath(args.val_text) if args.val_text else None

    if args.val_bin:
        use_val_bin = os.path.abspath(args.val_bin)
        if args.val_meta:
            use_val_meta = os.path.abspath(args.val_meta)
        else:
            cand_meta = os.path.join(os.path.dirname(use_val_bin), "val_meta.json")
            if os.path.isfile(cand_meta) or args.dry_run:
                use_val_meta = cand_meta
    elif not use_val_text:
        default_bin = os.path.join(model_dir, "data", "val_tokens.bin")
        default_meta = os.path.join(model_dir, "data", "val_meta.json")
        if os.path.isfile(default_bin):
            use_val_bin = default_bin
            if os.path.isfile(default_meta):
                use_val_meta = default_meta
        elif args.dry_run and not os.path.isdir(model_dir):
            use_val_bin = default_bin
            use_val_meta = default_meta
            print(f"[dry-run] Aviso: si existe {default_bin}, medira val_bpb/val_ppl automaticamente.")
        else:
            common.warn(f"No se encontro {default_bin}; se evaluara sin val_bpb (pasa --val_bin o --val_text para medirlo).")

    for report_path in (out_md, out_json):
        parent = os.path.dirname(report_path)
        if parent:
            common.ensure_dir(parent, args.dry_run)

    cmd: List[str] = [
        "eval",
        "--mode", str(args.mode),
        "--model_dir", eval_model_dir,
        "--ckpts",
    ] + eval_ckpts + [
        "--out_md", out_md,
        "--out_json", out_json,
        "--temperature", str(args.temperature),
        "--top_p", str(args.top_p),
        "--max_new_tokens", str(args.max_new_tokens),
        "--repetition_penalty", str(args.repetition_penalty),
        "--verifier_timeout", str(args.verifier_timeout),
        "--val_seq_len", str(args.val_seq_len),
        "--val_max_blocks", str(args.val_max_blocks),
    ]
    if args.rubric_file:
        cmd.extend(["--rubric_file", os.path.abspath(args.rubric_file)])
    elif not args.skip_golden:
        cmd.append("--golden")
    if use_val_bin:
        cmd.extend(["--val_bin", use_val_bin])
        if use_val_meta:
            cmd.extend(["--val_meta", use_val_meta])
    if use_val_text:
        cmd.extend(["--val_text", use_val_text])
    if args.int8:
        cmd.append("--int8")

    print(f"Modo: {args.mode} | model_dir: {eval_model_dir} | ckpts: {', '.join(eval_ckpts)}")
    print(f"Reportes: {out_md} | {out_json}")
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run and os.path.isfile(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            rows = payload.get("results") or []
            if rows:
                common.print_header("Resumen Release Gate")
                for row in rows:
                    name = row.get("name", "?")
                    rub = f"{row.get('rubric_passed', 0)}/{row.get('rubric_total', 0)}" if row.get("rubric_total") else "-"
                    cod = f"{row.get('code_passed', 0)}/{row.get('code_total', 0)}" if row.get("code_total") else "-"
                    bpb = f"{row['val_bpb']:.4f}" if row.get("val_bpb") is not None else "-"
                    ppl = f"{row['val_ppl']:.2f}" if row.get("val_ppl") is not None else "-"
                    print(
                        f"  - {name}: rubrica={rub} | codigo={cod} | val_bpb={bpb} | val_ppl={ppl} | "
                        f"distinct_2={row.get('distinct_2', 0):.3f} | max_repeat={row.get('max_repeat', 0)}"
                    )
        except Exception as exc:
            common.warn(f"No se pudo resumir {out_json}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
