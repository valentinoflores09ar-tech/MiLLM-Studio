#!/usr/bin/env python3
"""44 - SFT de 1 epoca + DPO de seguimiento con datasets propios.

Objetivo:
    Orquestar un SFT de una sola epoca (`millm_studio sft --epochs 1`) sobre el
    dataset conversacional curado en <work_dir>/data/sft_chat.jsonl y luego un
    ajuste DPO con los pares propios de <work_dir>/data/propios/dpo_propio_es.jsonl
    (o la ruta de --dpo_data). Si existen salidas de 43 (data/factory/) o de 45
    (data/propios/sft_propio_es.jsonl), o se pasan con --extra_sft, se fusionan
    con data/sft_chat.jsonl (respaldo unico en data/sft_chat.base.jsonl) antes de
    entrenar. El entrenamiento real usa GPU; en local solo se valida --dry_run.

Base requerida:
    <work_dir>/data/sft_chat.jsonl
    <work_dir>/tokenizer.json
    <work_dir>/out/millm_pretrain_fp16.pt
    <work_dir>/data/propios/dpo_propio_es.jsonl (o --dpo_data; --use_builtin usa el starter set)

Salida:
    <work_dir>/out/millm_sft_fp16.pt (+ .partN)
    <work_dir>/out/millm_dpo_fp16.pt (+ .partN)
    <work_dir>/checkpoints/sft_resume.pt
    <work_dir>/data/sft_chat.base.jsonl (solo si hubo fusion: respaldo del original)

Costo aproximado L4 / A100:
    SFT 1 epoca (dataset reducido): ~10-25 minutos.
    DPO 100 pasos: ~5-15 minutos.

Orden recomendado:
    Paso 44 de 45. Despues de 43_data_factory_es.py y 45_datasets_propios_retroalimentacion.py.
    Antes de 38_eval_golden_y_val_bpb.py o 39_exportar_release_hf_ollama.py.

Uso:
    python3 training_scripts/44_sft_1epoca_y_dpo_seguimiento.py --work_dir /content/mi_llm --dry_run
    python3 training_scripts/44_sft_1epoca_y_dpo_seguimiento.py --work_dir /content/mi_llm --extra_sft data/propios/sft_propio_es.jsonl
"""

import json
import os
import shutil

import _common as common


AUTO_SFT_EXTRAS = (
    os.path.join("factory", "sft_factory_es.jsonl"),
    os.path.join("factory", "sft_factory_multiturn_es.jsonl"),
    os.path.join("propios", "sft_propio_es.jsonl"),
)


def _normalize_text(value):
    return " ".join(str("" if value is None else value).strip().casefold().split())


def _row_key(row):
    """Clave estable para deduplicar filas SFT de un turno o multi-turno."""
    if not isinstance(row, dict):
        return None
    messages = row.get("messages")
    if isinstance(messages, list):
        parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or msg.get("from") or "").strip().lower()
            raw = msg.get("content") if msg.get("content") is not None else msg.get("value")
            text = _normalize_text(raw)
            if role and text:
                parts.append(role + ":" + text)
        if not parts:
            return None
        return ("messages", tuple(parts))
    user = _normalize_text(row.get("user"))
    assistant = _normalize_text(row.get("assistant"))
    if not user or not assistant:
        return None
    return ("pair", user, assistant)


def _read_sft_rows(path):
    """Lee JSONL SFT de forma tolerante; devuelve (filas, filas_descartadas)."""
    rows = []
    skipped = 0
    if not os.path.isfile(path):
        return rows, skipped
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except (ValueError, TypeError):
                skipped += 1
                continue
            if _row_key(obj) is None:
                skipped += 1
                continue
            rows.append(obj)
    return rows, skipped


def _write_jsonl_atomic(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def merge_sft_dataset(work_dir, extra_paths, dry_run=False):
    """Fusiona data/sft_chat.jsonl con extras (43/45) deduplicando por contenido.

    Si no hay extras devuelve ``None`` sin tocar el disco. Si hay extras, el
    original se respalda una sola vez en data/sft_chat.base.jsonl y la fusion se
    escribe de forma atomica en data/sft_chat.jsonl (nunca se compone sobre si
    misma). En ``dry_run`` solo informa lo que haria, sin escribir nada.
    """
    data_dir = os.path.join(work_dir, "data")
    base_path = os.path.join(data_dir, "sft_chat.jsonl")
    backup_path = os.path.join(data_dir, "sft_chat.base.jsonl")
    extras = [path for path in extra_paths if path]
    if not extras:
        return None

    source_path = backup_path if os.path.isfile(backup_path) else base_path
    base_rows, skipped_malformed = _read_sft_rows(source_path)
    seen = set()
    merged = []
    for row in base_rows:
        key = _row_key(row)
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)
    base_unique = len(merged)
    duplicates = len(base_rows) - base_unique
    total_extras = 0
    per_file = []
    for path in extras:
        rows, skipped = _read_sft_rows(path)
        skipped_malformed += skipped
        added = 0
        for row in rows:
            key = _row_key(row)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            merged.append(row)
            added += 1
        total_extras += len(rows)
        per_file.append((path, added))
    summary = {
        "base": base_unique,
        "extras_total": total_extras,
        "extras_added": len(merged) - base_unique,
        "duplicates": duplicates,
        "skipped_malformed": skipped_malformed,
        "final": len(merged),
        "per_file": per_file,
    }
    if dry_run:
        print(
            f"[dry-run] fusionaria {summary['base']} filas base + {summary['extras_added']} de extras "
            f"({summary['duplicates']} duplicados, {summary['skipped_malformed']} invalidas) "
            f"-> {summary['final']} filas en {base_path}"
        )
        for path, added in per_file:
            print(f"    - {path}: +{added}")
        return summary

    os.makedirs(data_dir, exist_ok=True)
    if not os.path.isfile(backup_path) and os.path.isfile(base_path):
        shutil.copy2(base_path, backup_path)
    _write_jsonl_atomic(base_path, merged)
    return summary


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("44 - SFT 1 epoca + DPO de seguimiento con datos propios.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base.")
    parser.add_argument(
        "--dpo_data",
        default="",
        help="JSONL de pares DPO (default <work_dir>/data/propios/dpo_propio_es.jsonl).",
    )
    parser.add_argument(
        "--extra_sft",
        action="append",
        default=[],
        help="JSONL SFT extra (un turno o messages) repetible; si se pasa, reemplaza la autodeteccion de 43/45.",
    )
    parser.add_argument(
        "--no_merge",
        action="store_true",
        help="No fusionar --extra_sft ni salidas de 43/45: usar data/sft_chat.jsonl tal cual.",
    )
    parser.add_argument(
        "--use_builtin",
        action="store_true",
        help="Omite --data y usa el starter set interno de train_dpo.py.",
    )
    parser.add_argument("--max_samples", type=int, default=40000, help="Tope de ejemplos SFT (default 40000).")
    parser.add_argument("--sft_batch_size", type=int, default=8, help="Batch SFT (default 8).")
    parser.add_argument("--sft_grad_accum", type=int, default=4, help="Grad accum SFT (default 4).")
    parser.add_argument("--dpo_steps", type=int, default=100, help="Pasos DPO (default 100).")
    parser.add_argument("--dpo_batch_size", type=int, default=2, help="Batch DPO (default 2).")
    parser.add_argument("--dpo_grad_accum", type=int, default=4, help="Grad accum DPO (default 4).")
    parser.add_argument("--lr", type=float, default=1e-4, help="LR SFT (default 1e-4).")
    parser.add_argument("--dpo_lr", type=float, default=5e-6, help="LR DPO (default 5e-6).")
    parser.add_argument("--beta", type=float, default=0.1, help="Beta DPO (default 0.1).")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (default 45).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("44 - SFT 1 epoca + DPO de seguimiento")
    common.check_repo(args.dry_run)
    if args.max_samples < 0:
        common.fail("--max_samples debe ser >= 0.")
    if args.sft_batch_size < 1 or args.sft_grad_accum < 1:
        common.fail("--sft_batch_size y --sft_grad_accum deben ser >= 1.")
    if args.dpo_steps < 1:
        common.fail("--dpo_steps debe ser >= 1.")
    if args.dpo_batch_size < 1 or args.dpo_grad_accum < 1:
        common.fail("--dpo_batch_size y --dpo_grad_accum deben ser >= 1.")
    if args.lr <= 0.0 or args.dpo_lr <= 0.0:
        common.fail("--lr y --dpo_lr deben ser > 0.")
    if args.beta <= 0.0:
        common.fail("--beta debe ser > 0.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")
    if args.no_merge and args.extra_sft:
        common.fail("--no_merge no se puede combinar con --extra_sft.")
    if any(not str(path).strip() for path in args.extra_sft):
        common.fail("--extra_sft no puede estar vacio.")

    work_dir = os.path.abspath(args.work_dir)
    data_dir = os.path.join(work_dir, "data")
    data_path = os.path.join(data_dir, "sft_chat.jsonl")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    base_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    sft_out = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    dpo_out = os.path.join(work_dir, "out", "millm_dpo_fp16.pt")
    dpo_data = (
        os.path.abspath(args.dpo_data)
        if args.dpo_data
        else os.path.join(data_dir, "propios", "dpo_propio_es.jsonl")
    )

    extra_sft = []
    if not args.no_merge:
        if args.extra_sft:
            extra_sft = [os.path.abspath(path) for path in args.extra_sft]
            print("Extras SFT explicitos: " + ", ".join(extra_sft))
        else:
            for rel in AUTO_SFT_EXTRAS:
                candidate = os.path.join(data_dir, rel)
                if os.path.isfile(candidate):
                    extra_sft.append(candidate)
            if extra_sft:
                print(
                    "Extras SFT autodetectados: "
                    + ", ".join(os.path.relpath(path, work_dir) for path in extra_sft)
                )

    required = [data_path, tokenizer, base_ckpt]
    if not args.use_builtin:
        required.append(dpo_data)
    for path in extra_sft:
        if path not in required:
            required.append(path)
    common.require_paths(
        required,
        args.dry_run,
        hint=(
            "Prepara <work_dir>/data/sft_chat.jsonl y corre 43_data_factory_es.py + "
            "45_datasets_propios_retroalimentacion.py para dpo_propio_es.jsonl."
        ),
    )

    if extra_sft:
        summary = merge_sft_dataset(work_dir, extra_sft, dry_run=args.dry_run)
        if summary and not args.dry_run:
            print(
                f"Dataset SFT fusionado: {summary['base']} base + {summary['extras_added']} extras "
                f"- {summary['duplicates']} duplicados = {summary['final']} filas "
                f"(respaldo: {os.path.join(data_dir, 'sft_chat.base.jsonl')})"
            )

    print("")
    print("Etapa 1/2 - SFT de 1 epoca")
    print(f"Dataset SFT: {data_path}")
    print(f"Base: {base_ckpt} | salida: {sft_out}")
    sft_cmd = [
        "sft",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--epochs", "1",
        "--batch_size", str(args.sft_batch_size),
        "--grad_accum", str(args.sft_grad_accum),
        "--lr", str(args.lr),
        "--muon_lr", "0.005",
        "--max_samples", str(args.max_samples),
        "--target_steps", "0",
        "--log_every", "50",
        "--save_every", "200",
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(sft_cmd, args.dry_run)

    print("")
    print("Etapa 2/2 - DPO de seguimiento")
    print(f"Checkpoint base: {sft_out} | salida: {dpo_out}")
    if args.use_builtin:
        print("Dataset DPO: starter set interno (--use_builtin).")
    else:
        print(f"Dataset DPO: {dpo_data}")
    dpo_cmd = [
        "dpo",
        "--work_dir", work_dir,
        "--base_ckpt", sft_out,
        "--steps", str(args.dpo_steps),
        "--lr", str(args.dpo_lr),
        "--beta", str(args.beta),
        "--batch_size", str(args.dpo_batch_size),
        "--grad_accum", str(args.dpo_grad_accum),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if not args.use_builtin:
        dpo_cmd.extend(["--data", dpo_data])
    common.run_millm(dpo_cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(sft_out, "millm_sft_fp16.pt")
        common.report_artifact(dpo_out, "millm_dpo_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 38_eval_golden_y_val_bpb.py para medir el resultado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
