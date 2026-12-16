#!/usr/bin/env python3
"""04 - Curar el dataset SFT de codigo y preparar el work_dir del especialista 1 (/content/millm_code).

Objetivo:
    1. Filtrar del <source_work_dir>/data/sft_chat.jsonl base los pares de codigo
       (fuentes de codigo o respuestas con bloques ```), deduplicar y sumar el JSONL
       propio de 03_datos_codigo_jsonl.py repetido --repeat veces.
    2. Hacer staging seguro de /content/millm_code enlazando tokenizer.json, data/
       y out/millm_pretrain_fp16.pt desde la base (nunca pisa la base).
    3. Escribir en el work_dir del especialista:
         data/sft_chat.jsonl             -> dataset SFT del especialista 1 (lo usa 08)
         data/sft_codigo_problemas.jsonl -> subconjunto de problemas (lo usa 09)
         data/code_curation.json         -> marcador con estadisticas (lo exige 08)

Base requerida:
    <source_work_dir>/data/sft_chat.jsonl, tokenizer.json y out/millm_pretrain_fp16.pt
    (recetas 02 y 05) y, salvo --sin_extras, data/code_sft_extra.jsonl (receta 03).

Salida:
    /content/millm_code/data/{sft_chat.jsonl, sft_codigo_problemas.jsonl, code_curation.json}

Costo aproximado T4:
    2-5 minutos (solo CPU; lee ~100k lineas y escribe ~25-30k).

Orden recomendado:
    Paso 4 de 20. Despues de 02, 03 y 05. Antes de 08 y 09.

Uso:
    python3 /content/training_scripts/04_curar_sft_codigo.py [--dry_run]
"""

import json
import os
import random
from collections import Counter

import _common as common


CODE_SOURCE_HINTS = ("code", "python", "evol", "codealpaca", "tokenbender")
CODE_TEXT_HINTS = ("```", "def ", "function ", "class ", "import ", "console.log", "<html", "<div", "const ", "let ", "return ", "print(")
PROBLEM_PREFIXES = ("escribi", "escriba", "escribe", "implementa", "implement", "crea", "create", "hace", "hacer", "resuelve", "resol", "write", "desarrolla", "arma", "diseña", "disena")
PROBLEM_TEXT_HINTS = ("funcion", "function", "programa", "algoritmo", "metodo", "script", "codigo", "clase ")


def normalize_key(text):
    return " ".join(text.lower().split())[:220]


def is_code_pair(obj):
    src = str(obj.get("source", "")).lower()
    if any(hint in src for hint in CODE_SOURCE_HINTS):
        return True
    text = (obj.get("user") or "") + "\n" + (obj.get("assistant") or "")
    return any(hint in text for hint in CODE_TEXT_HINTS)


def is_problem_like(obj):
    user = (obj.get("user") or "").strip().lower()
    if user.startswith("¿") or user.startswith("?"):
        user = user.lstrip("¿? ").strip()
    if any(user.startswith(prefix) for prefix in PROBLEM_PREFIXES):
        return True
    return any(hint in user for hint in PROBLEM_TEXT_HINTS)


def load_extras(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            user = (obj.get("user") or "").strip()
            assistant = (obj.get("assistant") or "").strip()
            if not user or not assistant:
                continue
            rows.append({
                "user": user,
                "assistant": assistant,
                "source": str(obj.get("source") or "code-extra-es"),
                "kind": str(obj.get("kind") or "explicacion"),
                "lang": str(obj.get("lang") or "mixto"),
            })
    return rows


def main():
    common.utf8_stdout()
    parser = common.make_parser("04 - Curar dataset SFT de codigo y preparar /content/millm_code.")
    parser.add_argument("--work_dir", default="/content/millm_code", help="Work_dir del especialista 1.")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base (02 + 05).")
    parser.add_argument("--code_jsonl", default="", help="JSONL propio de 03 (default <source_work_dir>/data/code_sft_extra.jsonl).")
    parser.add_argument("--repeat", type=int, default=4, help="Repeticiones de cada par extra (default 4).")
    parser.add_argument("--max_base_code", type=int, default=16000, help="Tope de pares de codigo tomados del SFT base.")
    parser.add_argument("--max_problemas", type=int, default=8000, help="Tope de pares para sft_codigo_problemas.jsonl.")
    parser.add_argument("--max_total", type=int, default=22000, help="Tope total de sft_chat.jsonl.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sin_extras", action="store_true", help="Curar solo con el dataset base (no exige el JSONL de 03).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("04 - Curacion SFT de codigo -> /content/millm_code")
    common.check_repo(args.dry_run)
    for name in ("repeat", "max_base_code", "max_problemas", "max_total"):
        if getattr(args, name) <= 0:
            common.fail(f"--{name} debe ser > 0.")

    work_dir = os.path.abspath(args.work_dir)
    source_work_dir = os.path.abspath(args.source_work_dir)
    base_sft = os.path.join(source_work_dir, "data", "sft_chat.jsonl")
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    pretrain = os.path.join(source_work_dir, "out", "millm_pretrain_fp16.pt")
    code_jsonl = os.path.abspath(args.code_jsonl) if args.code_jsonl else os.path.join(source_work_dir, "data", "code_sft_extra.jsonl")
    exclude = ["sft_chat.jsonl", "sft_codigo_problemas.jsonl", "code_curation.json"]

    common.require_paths([base_sft], args.dry_run, hint="Corre 02_datos_base_es.py primero.")
    common.require_paths([tokenizer, pretrain], args.dry_run, hint="Corre 05_pretrain_base_53m.py (o verifica --source_work_dir).")

    if not args.sin_extras and not os.path.exists(code_jsonl):
        if args.dry_run:
            common.warn(f"no existe {code_jsonl}; se curaria solo con el dataset base.")
        else:
            common.fail(f"no existe {code_jsonl}. Corre 03_datos_codigo_jsonl.py o pasa --sin_extras.")

    if not os.path.exists(base_sft):
        # Solo puede pasar en --dry_run (require_paths ya aviso).
        common.prepare_specialist_work_dir(work_dir, source_work_dir, dry_run=True, exclude_data=exclude, link_pretrain=True)
        print("[dry-run] Sin dataset base local: se omitiria el conteo real y la escritura de:")
        print(f"    - {os.path.join(work_dir, 'data', 'sft_chat.jsonl')}")
        print(f"    - {os.path.join(work_dir, 'data', 'sft_codigo_problemas.jsonl')}")
        print(f"    - {os.path.join(work_dir, 'data', 'code_curation.json')}")
        return 0

    # 1) Escanear el SFT base y quedarnos con codigo y problemas.
    base_code = []
    base_problems = []
    seen = set()
    scanned = 0
    sources = Counter()
    with open(base_sft, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            user = (obj.get("user") or "").strip()
            assistant = (obj.get("assistant") or "").strip()
            if not user or not assistant or not is_code_pair(obj):
                continue
            key = normalize_key(user)
            if key in seen:
                continue
            seen.add(key)
            src = str(obj.get("source") or "base")
            if len(base_code) < args.max_base_code:
                base_code.append({"user": user, "assistant": assistant, "source": src})
                sources[src] += 1
            if is_problem_like(obj) and len(base_problems) < args.max_problemas:
                base_problems.append({"user": user, "assistant": assistant, "source": src, "kind": "problema"})
            if len(base_code) >= args.max_base_code and len(base_problems) >= args.max_problemas:
                break

    # 2) Leer extras propios y repetirlos.
    extras = load_extras(code_jsonl) if os.path.exists(code_jsonl) else []
    extra_general = []
    extra_problems = []
    for _ in range(args.repeat):
        for row in extras:
            item = dict(row)
            if item["kind"] == "problema":
                extra_problems.append(item)
            else:
                extra_general.append(item)
    all_extras = extra_general + extra_problems

    # 3) Armar datasets.
    rng = random.Random(args.seed)
    if len(all_extras) > args.max_total:
        all_extras = all_extras[: args.max_total]
    room = max(0, args.max_total - len(all_extras))
    chat_base = list(base_code)
    rng.shuffle(chat_base)
    chat_rows = all_extras + chat_base[:room]
    rng.shuffle(chat_rows)

    prob_extras = list(extra_problems)
    rng.shuffle(prob_extras)
    room_p = max(0, args.max_problemas - len(prob_extras))
    prob_base = list(base_problems)
    rng.shuffle(prob_base)
    problem_rows = prob_extras + prob_base[:room_p]
    rng.shuffle(problem_rows)

    print(f"Base escaneada: {scanned:,} lineas | codigo retenido: {len(base_code):,} | problemas base: {len(base_problems):,}")
    print(f"Extras propios: {len(extras):,} unicos x {args.repeat} = {len(extra_general) + len(extra_problems):,} (general={len(extra_general)}, problema={len(extra_problems)})")
    print(f"sft_chat.jsonl: {len(chat_rows):,} pares | sft_codigo_problemas.jsonl: {len(problem_rows):,} pares")
    if sources:
        print("Fuentes base retenidas: " + ", ".join(f"{k}={v}" for k, v in sources.most_common(8)))

    # 4) Staging + escritura atomica (no atraviesa symlinks).
    common.prepare_specialist_work_dir(
        work_dir,
        source_work_dir,
        dry_run=args.dry_run,
        exclude_data=exclude,
        link_pretrain=True,
    )
    data_dir = os.path.join(work_dir, "data")
    n_chat = common.write_jsonl(os.path.join(data_dir, "sft_chat.jsonl"), chat_rows, args.dry_run)
    n_prob = common.write_jsonl(os.path.join(data_dir, "sft_codigo_problemas.jsonl"), problem_rows, args.dry_run)

    stats = {
        "recipe": "04_curar_sft_codigo",
        "source_work_dir": source_work_dir,
        "work_dir": work_dir,
        "base_scanned": scanned,
        "base_code_kept": len(base_code),
        "base_problems_kept": len(base_problems),
        "extras_loaded": len(extras),
        "repeat": args.repeat,
        "chat_total": n_chat,
        "problem_total": n_prob,
        "max_base_code": args.max_base_code,
        "max_problemas": args.max_problemas,
        "max_total": args.max_total,
        "seed": args.seed,
        "sources": dict(sources.most_common(20)),
    }
    common.write_json(os.path.join(data_dir, "code_curation.json"), stats, args.dry_run)

    if not args.dry_run:
        print("")
        print("Work_dir especialista 1 listo (enlaces a tokenizer, data y pretrain):")
        print(f"  - {os.path.join(data_dir, 'sft_chat.jsonl')} -> lo consume 08_sft_codigo_especialista.py")
        print(f"  - {os.path.join(data_dir, 'sft_codigo_problemas.jsonl')} -> lo consume 09_sft_codigo_problemas.py")
        print(f"  - {os.path.join(data_dir, 'code_curation.json')} -> marcador obligatorio para 08")
        print("Siguiente paso recomendado: 08_sft_codigo_especialista.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
