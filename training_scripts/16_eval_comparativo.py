#!/usr/bin/env python3
"""16 - Evaluacion comparativa de checkpoints (base, chat, code1, code2, razonamiento, ablaciones).

Objetivo:
    Correr `millm_studio eval --mode local` sobre varios checkpoints a la vez y
    generar un informe Markdown con las respuestas de cada uno a los mismos prompts.
    Por defecto evalua las 6 ramas del mapa de fusion:
      base, chat, code1, code2, reason_corto, reason_largo
    o bien las rutas absolutas que pases en --ckpts (por ejemplo checkpoints de
    ablaciones de 13/14/15). Perfiles de prompts: general (los de la CLI),
    codigo y razonamiento.

Base requerida:
    <work_dir>/tokenizer.json (default /content/mi_llm) y los checkpoints a evaluar.
    Funciona en Colab con GPU (torch) o en PC local (fallback NumPy).

Salida:
    <out_md> (default /content/reportes/eval_comparativo.md) y enlaces/copias de
    los checkpoints en <eval_dir> para que todos compartan el tokenizer.

Costo aproximado T4:
    5-15 minutos (6 checkpoints x ~8 prompts x hasta 160 tokens nuevos).

Orden recomendado:
    Paso 16 de 20. Cuando tengas checkpoints para comparar (despues de 07-12 o de las ablaciones).

Uso:
    python3 /content/training_scripts/16_eval_comparativo.py [--perfil codigo|razonamiento|general] [--dry_run]
    python3 /content/training_scripts/16_eval_comparativo.py --ckpts /content/millm_abl_muon/out/millm_pretrain_fp16.pt /content/millm_abl_adamw/out/millm_pretrain_fp16.pt --out_md /content/reportes/eval_abl_adamw.md
"""

import os
import re

import _common as common


DEFAULT_CKPTS = ["base", "chat", "code1", "code2", "reason_corto", "reason_largo"]
LABELS = {
    "base": "base_pretrain",
    "chat": "chat_sft",
    "code1": "code1_sft_codigo",
    "code2": "code2_grpo_codigo",
    "reason_corto": "reason_corto",
    "reason_largo": "reason_largo",
}

PROMPTS_CODIGO = [
    "Escribi una funcion en Python que devuelva el maximo de una lista de numeros.",
    "Escribi una funcion en Python es_primo(n) que diga si un numero es primo.",
    "Explica la diferencia entre una lista y una tupla en Python con un ejemplo.",
    "Escribi una funcion en JavaScript llamada sumarArray que sume los numeros de un array.",
    "Escribi un boton HTML que al hacer clic cambie el texto de un parrafo.",
    "Como centro un div vertical y horizontalmente con CSS Flexbox?",
    "Que error tiene este codigo de Python: for i in range(5) print(i)? Como lo corrijo?",
    "Escribi una funcion en Python que invierta una cadena de texto.",
]

PROMPTS_RAZONAMIENTO = [
    "Pensa paso a paso: si tengo 3 cajas con 4 manzanas cada una y regalo 5 manzanas, cuantas me quedan?",
    "Explica paso a paso como funciona la recursividad y mostra un ejemplo corto en Python.",
    "Un tren sale a las 8:15 y tarda 2 horas y 40 minutos en llegar. A que hora llega? Muestra tu razonamiento.",
    "Pensa paso a paso: cual es el bug en for i in range(len(lista) + 1): print(lista[i]) y como se corrige?",
    "Resolve paso a paso: si un producto cuesta 250 pesos con 20% de descuento, cuanto se paga?",
    "Explica con pasos numerados como se invierte una lista en Python sin usar reverse().",
]


def safe_label(text):
    base = os.path.basename(text)
    if base.endswith(".pt"):
        base = base[:-3]
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", base).strip("_")
    return cleaned or "ckpt"


def main():
    common.utf8_stdout()
    parser = common.make_parser("16 - Evaluacion comparativa de checkpoints (eval --mode local).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Carpeta con tokenizer.json para evaluar.")
    parser.add_argument("--work_root", default="/content", help="Raiz donde viven los work_dirs para resolver tokens (base, chat, code1, code2, reason_corto, reason_largo).")
    parser.add_argument("--eval_dir", default="/content/millm_eval", help="Carpeta donde se juntan tokenizer + checkpoints a evaluar.")
    parser.add_argument("--out_md", default="/content/reportes/eval_comparativo.md", help="Informe Markdown de salida.")
    parser.add_argument("--ckpts", nargs="+", default=None, help="Tokens logicos (base, chat, code1, code2, reason_corto, reason_largo) o rutas a .pt.")
    parser.add_argument("--perfil", choices=["general", "codigo", "razonamiento"], default="general", help="Juego de prompts (general usa los de la CLI).")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--int8", action="store_true", help="Cuantizacion dinamica int8 (util en CPU local).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("16 - Evaluacion comparativa de checkpoints")
    common.check_repo(args.dry_run)
    work_dir = os.path.abspath(args.work_dir)
    work_root = os.path.abspath(args.work_root)
    eval_dir = os.path.abspath(args.eval_dir)
    out_md = os.path.abspath(args.out_md)
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    tokens = args.ckpts or DEFAULT_CKPTS

    common.require_paths([tokenizer], args.dry_run, hint="Apunta --work_dir a una carpeta con tokenizer.json (por ejemplo /content/mi_llm).")

    # Resolver tokens -> rutas absolutas y etiquetas unicas.
    entries = []
    used_labels = {}
    for token in tokens:
        if token in common.ARTIFACTS:
            src = common.artifact_path(token, work_root)
            raw_label = LABELS.get(token, token)
        else:
            src = os.path.abspath(token)
            raw_label = safe_label(token)
        label = raw_label
        if label in used_labels:
            used_labels[label] += 1
            label = f"{raw_label}_{used_labels[raw_label]}"
        else:
            used_labels[label] = 1
        entries.append((label, src, token))

    selected = []
    missing = []
    for label, src, token in entries:
        if os.path.exists(src):
            selected.append((label, src, token))
        else:
            missing.append(src)
    if missing:
        if args.dry_run:
            print("[dry-run] Aviso: faltarian estos checkpoints (en real se omiten):")
            for path in missing:
                print(f"    - {path}")
            # En dry-run mostramos tambien los planificados para que se vea el comando completo.
            selected = entries
        else:
            print("AVISO: se omiten checkpoints inexistentes:")
            for path in missing:
                print(f"    - {path}")
            if not selected:
                common.fail("no hay checkpoints existentes para evaluar. Revisa --ckpts y --work_root.")
    if args.dry_run and not os.path.exists(tokenizer):
        print("[dry-run] Aviso: faltaria tokenizer.json; en real el eval local lo necesita.")

    prompt_list = None
    if args.perfil == "codigo":
        prompt_list = PROMPTS_CODIGO
    elif args.perfil == "razonamiento":
        prompt_list = PROMPTS_RAZONAMIENTO

    print(f"Perfil: {args.perfil} | prompts: {len(prompt_list) if prompt_list else 'por defecto de la CLI (8)'}")
    print(f"Checkpoints a evaluar ({len(selected)}):")
    for label, src, token in selected:
        estado = "ok" if os.path.exists(src) else "falta (dry-run)"
        print(f"  - {label}: {src} [{estado}]")
    print(f"Informe: {out_md}")

    # Preparar eval_dir con tokenizer + checkpoints (enlaces o copias, nunca pisa archivos existentes).
    common.ensure_dir(eval_dir, args.dry_run)
    common.link_or_copy(tokenizer, os.path.join(eval_dir, "tokenizer.json"), args.dry_run)
    for label, src, _ in selected:
        common.link_or_copy(src, os.path.join(eval_dir, label + ".pt"), args.dry_run)

    out_dir = os.path.dirname(out_md)
    if out_dir:
        common.ensure_dir(out_dir, args.dry_run)

    ckpt_names = [label + ".pt" for label, _, _ in selected]
    cmd = [
        "eval",
        "--mode", "local",
        "--model_dir", eval_dir,
        "--ckpts",
    ] + ckpt_names + [
        "--out_md", out_md,
        "--temperature", str(args.temperature),
        "--top_p", str(args.top_p),
        "--max_new_tokens", str(args.max_new_tokens),
        "--repetition_penalty", str(args.repetition_penalty),
    ]
    if args.int8:
        cmd.append("--int8")
    if prompt_list:
        cmd += ["--prompts"] + list(prompt_list)

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        if os.path.exists(out_md):
            print("")
            print(f"INFORME LISTO: {out_md} ({common.file_size_mb(out_md):.1f} KB)")
            print("Si lo descargas desde Colab y se convierte en notebook (.ipynb), renombralo a .txt o abrelo como texto.")
        else:
            common.warn(f"no se encontro el informe esperado en {out_md}")
    print("")
    print("Para otra dimension: repetir con --perfil codigo o --perfil razonamiento cambiando --out_md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
