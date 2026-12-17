#!/usr/bin/env python3
"""35 - SFT de especialistas BTM de conocimiento y redaccion/tutoria en espanol.

Objetivo:
    Preparar work_dirs aislados (/content/millm_knowledge y /content/millm_writing)
    y entrenar dos especialistas SFT en espanol sobre el checkpoint pre-entrenado:
      - conocimiento: explicaciones cientificas, historia, tecnologia y conceptos.
      - redaccion: resumenes, tutoria pedagogica, correccion y redaccion clara.
    Filtra <source_work_dir>/data/sft_chat.jsonl por palabras clave de cada
    dominio (con semillas curadas y fallback hacia espanol limpio si el conjunto
    filtrado resulta chico) y ejecuta `millm_studio sft`.

Base requerida:
    <source_work_dir>/data/sft_chat.jsonl, tokenizer.json y
    <source_work_dir>/out/millm_pretrain_fp16.pt (recetas 02 y 05/21).

Salida:
    <knowledge_work_dir>/out/millm_sft_fp16.pt (+ .partN <= --chunk_mb MB)
    <writing_work_dir>/out/millm_sft_fp16.pt   (+ .partN <= --chunk_mb MB)

Costo aproximado T4:
    25-45 minutos por especialista (2 epocas, batch efectivo 32).

Orden recomendado:
    Paso 35 de 40. Despues del pre-entrenamiento base (05/21). Antes de 36/37 (merge).

Uso:
    python3 training_scripts/35_sft_especialistas_conocimiento_y_redaccion.py [--domain ambos] [--dry_run]
"""

import json
import os
import random
import unicodedata
from typing import Any, Dict, List, Sequence, Tuple

import _common as common


FORBIDDEN_HALLUCINATIONS = ("qwen", "alibaba", "openai", "chatgpt", "analizo '")
CODE_HEAVY_MARKERS = ("```python", "```javascript", "def ", "import ", "class ", "<html", "console.log(")

SPANISH_HINTS = (
    " que ", " de ", " la ", " el ", " en ", " una ", " un ", " para ", " por ", " con ",
    " es ", " son ", " como ", " porque ", " cuando ", " donde ", " sobre ", " entre ",
)

KNOWLEDGE_KEYWORDS = (
    "ciencia", "cientif", "historia", "fisica", "quimica", "biologia", "astronomia",
    "planeta", "universo", "sol", "tierra", "fotosintesis", "evolucion", "celula",
    "atomo", "energia", "electricidad", "gravedad", "ecosistema", "geografia",
    "civilizacion", "imperio", "revolucion", "siglo", "descubr", "invent",
    "teoria", "concepto", "definicion", "por que el", "por que la", "como funciona",
    "que es un", "que es una", "que es el", "que es la", "sistema solar", "memoria ram",
    "cpu", "procesador", "internet", "algoritmo", "matematica", "geometria",
)

WRITING_KEYWORDS = (
    "redact", "resum", "resumen", "sintetiz", "esquema", "tutor", "pedagog",
    "enseno", "ensenar", "aprender", "paso a paso", "para un chico", "para principiantes",
    "en palabras simples", "en dos oraciones", "en una frase", "ortografia", "gramatica",
    "puntuacion", "sinonimo", "antonimo", "parrafo", "ensayo", "carta", "correo",
    "formal", "informal", "borrador", "corregi", "corregir", "mejorar el texto",
    "reescrib", "argumento", "introduccion", "conclusion", "titulo", "guia practica",
)

SEED_KNOWLEDGE_PAIRS: Tuple[Tuple[str, str], ...] = (
    (
        "¿Por qué se producen las estaciones del año en la Tierra?",
        "Las estaciones ocurren porque el eje de rotación de la Tierra está inclinado unos 23,5 grados respecto de su órbita alrededor del Sol. A lo largo del año, cada hemisferio recibe la luz solar con distinto ángulo y duración diaria.",
    ),
    (
        "¿Qué diferencia hay entre una estrella y un planeta?",
        "Una estrella produce su propia luz y energía mediante fusión nuclear en su núcleo (como el Sol), mientras que un planeta no genera luz propia y orbita alrededor de una estrella reflejando su brillo.",
    ),
    (
        "Explicá brevemente qué fue la Revolución Industrial.",
        "Fue un proceso de transformación económica, tecnológica y social iniciado en Gran Bretaña en el siglo XVIII, impulsado por la máquina de vapor, la mecanización textil y el paso de talleres artesanales a fábricas.",
    ),
    (
        "¿Qué función cumplen las mitocondrias en una célula?",
        "Las mitocondrias son orgánulos encargados de generar la mayor parte de la energía química de la célula en forma de ATP mediante la respiración celular.",
    ),
    (
        "¿Qué es el ciclo del agua?",
        "Es la circulación continua del agua en la Tierra: se evapora de océanos y suelos por el calor solar, se condensa formando nubes, precipita como lluvia o nieve y retorna por ríos y napas hacia el mar.",
    ),
    (
        "¿Qué diferencia hay entre clima y tiempo meteorológico?",
        "El tiempo meteorológico describe las condiciones de la atmósfera en un momento y lugar concretos (como lluvia hoy), mientras que el clima es el promedio estadístico de esas variables a lo largo de décadas.",
    ),
    (
        "¿Qué es la tabla periódica de los elementos?",
        "Es una organización de todos los elementos químicos ordenados por su número atómico creciente (cantidad de protones), agrupando en columnas aquellos con propiedades químicas semejantes.",
    ),
    (
        "¿Por qué flotan los barcos de acero en el agua si el acero es más denso?",
        "Por el principio de Arquímedes: la forma hueca del casco desplaza un gran volumen de agua cuyo peso iguala o supera al del barco completo, generando una fuerza de empuje suficiente para sostenerlo.",
    ),
)

SEED_WRITING_PAIRS: Tuple[Tuple[str, str], ...] = (
    (
        "Ayudame a redactar un correo breve y cordial para pedir reprogramar una reunión.",
        "Asunto: Reprogramación de reunión\n\nHola [Nombre],\n\n¿Cómo estás? Te escribo para consultarte si podemos mover nuestra reunión del [día] para [nuevo día y horario], ya que me surgió un compromiso superpuesto.\n\nDesde ya muchas gracias y disculpá las molestias.\n\nSaludos,\n[Tu nombre]",
    ),
    (
        "¿Cómo organizo un resumen claro de un texto largo para estudiar?",
        "1. Leé el texto completo una vez para captar la idea central.\n2. Subrayá solo conceptos clave y definiciones, evitando ejemplos repetidos.\n3. Reescribí cada sección en una o dos oraciones con tus palabras.\n4. Cerrá con una lista corta de 3 puntos para repaso rápido.",
    ),
    (
        "Corregí este texto manteniendo el sentido: 'ayer fuimos a estudiar pero no habia luz asique volvimos temprano'.",
        "Versión corregida: \"Ayer fuimos a estudiar, pero no había luz, así que volvimos temprano.\"\n\nSe agregaron tildes (`había`, `así`), coma antes de `pero` y la separación correcta de `así que`.",
    ),
    (
        "Explicame como tutor qué es la densidad sin fórmulas difíciles.",
        "Pensalo así: imaginá dos cajas del mismo tamaño, una llena de algodón y otra llena de piedras. Aunque ocupan el mismo espacio, la de piedras pesa mucho más porque tiene más materia apretada adentro: eso es tener mayor densidad.",
    ),
    (
        "Dame 3 consejos concretos para escribir introducciones que enganchen.",
        "1. Empezá directo con el problema o pregunta que importa al lector, sin rodeos históricos innecesarios.\n2. Usá oraciones cortas y verbos concretos.\n3. Adelantá en una frase qué va a aprender o resolver al terminar de leer.",
    ),
    (
        "Transformá esta frase informal en un tono profesional: 'Te mando el archivo, fijate si te sirve así'.",
        "\"Te envío el archivo adjunto para tu revisión; quedamos atentos a cualquier ajuste que consideres necesario.\"",
    ),
    (
        "Armá un esquema de 4 pasos para preparar una exposición oral de cinco minutos.",
        "1. Apertura (30s): presentá el tema y por qué importa.\n2. Idea central (2m): desarrollá un solo concepto principal con un ejemplo concreto.\n3. Evidencia o demo (1m30s): mostrá un dato o resultado real.\n4. Cierre (1m): resumí la conclusión principal en una frase memorable.",
    ),
    (
        "¿Qué diferencia hay entre 'por qué', 'porque' y 'porqué'?",
        "- `por qué`: se usa en preguntas directas o indirectas (\"¿Por qué llueve?\").\n- `porque`: introduce una causa o respuesta (\"Porque hay humedad\").\n- `porqué`: es un sustantivo sinónimo de motivo (\"No entiendo el porqué\").",
    ),
)


def _strip_accents_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _row_to_text_and_clean(obj: Dict[str, Any]) -> Tuple[str, str]:
    if isinstance(obj.get("messages"), list):
        parts = [str(m.get("content") or "").strip() for m in obj["messages"] if isinstance(m, dict)]
        joined = "\n".join(p for p in parts if p)
        first_user = ""
        for m in obj["messages"]:
            if isinstance(m, dict) and str(m.get("role", "")).lower() == "user":
                first_user = str(m.get("content") or "").strip()
                break
        return joined, first_user or joined[:120]
    u = str(obj.get("user") or "").strip()
    a = str(obj.get("assistant") or "").strip()
    return f"{u}\n{a}".strip(), u


def _is_clean_spanish(text_norm: str, raw_text: str) -> bool:
    if len(raw_text) < 40 or len(raw_text) > 3500:
        return False
    if any(bad in text_norm for bad in FORBIDDEN_HALLUCINATIONS):
        return False
    padded = f" {text_norm} "
    es_hits = sum(1 for tok in SPANISH_HINTS if tok in padded)
    if es_hits < 2:
        return False
    code_hits = sum(1 for m in CODE_HEAVY_MARKERS if m in raw_text.lower())
    return code_hits < 2


def _curate_domain_rows(
    source_sft: str,
    domain: str,
    max_samples: int,
    min_domain_samples: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    keywords = KNOWLEDGE_KEYWORDS if domain == "conocimiento" else WRITING_KEYWORDS
    seeds = SEED_KNOWLEDGE_PAIRS if domain == "conocimiento" else SEED_WRITING_PAIRS

    domain_rows: List[Dict[str, Any]] = []
    fallback_rows: List[Dict[str, Any]] = []
    seen = set()
    scanned = 0

    for u, a in seeds:
        key = " ".join(_strip_accents_lower(u).split())[:200]
        seen.add(key)
        for _ in range(3):
            domain_rows.append({"user": u, "assistant": a, "source": f"seed-{domain}-es"})

    with open(source_sft, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw_text, prompt_key = _row_to_text_and_clean(obj)
            if not raw_text:
                continue
            norm = _strip_accents_lower(raw_text)
            if not _is_clean_spanish(norm, raw_text):
                continue
            key = " ".join(_strip_accents_lower(prompt_key).split())[:200]
            if not key or key in seen:
                continue
            seen.add(key)
            if any(kw in norm for kw in keywords):
                if len(domain_rows) < max_samples:
                    domain_rows.append(obj)
            elif len(fallback_rows) < max_samples:
                fallback_rows.append(obj)
            if len(domain_rows) >= max_samples and len(fallback_rows) >= max_samples:
                break

    rng = random.Random(seed + (11 if domain == "conocimiento" else 29))
    rng.shuffle(domain_rows)
    rng.shuffle(fallback_rows)

    fallback_used = 0
    target_min = min(max_samples, max(1, min_domain_samples))
    if len(domain_rows) < target_min and fallback_rows:
        needed = min(target_min - len(domain_rows), len(fallback_rows))
        domain_rows.extend(fallback_rows[:needed])
        fallback_used = needed
        rng.shuffle(domain_rows)

    final_rows = domain_rows[:max_samples]
    stats = {
        "scanned": scanned,
        "domain_matched": len(final_rows) - fallback_used,
        "fallback_used": fallback_used,
        "total_written": len(final_rows),
    }
    return final_rows, stats


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("35 - SFT de especialistas conocimiento y redaccion/tutoria en espanol.")
    parser.add_argument(
        "--domain",
        choices=["conocimiento", "redaccion", "ambos"],
        default="ambos",
        help="Dominio especialista a entrenar (default ambos).",
    )
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base (datos, tokenizer y pretrain).")
    parser.add_argument("--knowledge_work_dir", default="/content/millm_knowledge", help="Work_dir del especialista conocimiento.")
    parser.add_argument("--writing_work_dir", default="/content/millm_writing", help="Work_dir del especialista redaccion.")
    parser.add_argument("--max_samples", type=int, default=18000, help="Tope de ejemplos SFT por especialista.")
    parser.add_argument("--min_domain_samples", type=int, default=600, help="Minimo objetivo antes de activar fallback a espanol limpio.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--muon_lr", type=float, default=0.004)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    parser.add_argument("--grad_checkpoint", action="store_true", help="Activa gradient checkpointing en SFT (util >= 88M).")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/sft_resume.pt antes de entrenar.")
    parser.add_argument("--seed", type=int, default=42)
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("35 - Especialistas BTM: conocimiento y redaccion/tutoria (ES)")
    common.check_repo(args.dry_run)
    if args.epochs < 1:
        common.fail("--epochs debe ser >= 1.")
    if args.max_samples < 1 or args.min_domain_samples < 1:
        common.fail("--max_samples y --min_domain_samples deben ser >= 1.")
    if args.batch_size < 1 or args.grad_accum < 1:
        common.fail("--batch_size y --grad_accum deben ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    source_work_dir = os.path.abspath(args.source_work_dir)
    source_sft = os.path.join(source_work_dir, "data", "sft_chat.jsonl")
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    pretrain_ckpt = os.path.join(source_work_dir, "out", "millm_pretrain_fp16.pt")

    common.require_paths(
        [source_sft, tokenizer, pretrain_ckpt],
        args.dry_run,
        hint="Corre 02_datos_base_es.py y el pre-entrenamiento base (05 o 21) en --source_work_dir.",
    )

    domains: List[Tuple[str, str, str]] = []
    if args.domain in ("conocimiento", "ambos"):
        domains.append(("conocimiento", os.path.abspath(args.knowledge_work_dir), "millm_knowledge_sft_fp16.pt"))
    if args.domain in ("redaccion", "ambos"):
        domains.append(("redaccion", os.path.abspath(args.writing_work_dir), "millm_writing_sft_fp16.pt"))

    for domain, domain_dir, download_name in domains:
        common.print_header(f"Especialista '{domain}' -> {domain_dir}")
        domain_jsonl = os.path.join(domain_dir, "data", "sft_chat.jsonl")
        if args.dry_run:
            common.prepare_specialist_work_dir(
                domain_dir,
                source_work_dir,
                dry_run=True,
                link_data=False,
                link_pretrain=True,
            )
            print(f"[dry-run] Filtraria {source_sft} por dominio '{domain}' hacia {domain_jsonl} (sin escribir en disco).")
        else:
            rows, stats = _curate_domain_rows(
                source_sft=source_sft,
                domain=domain,
                max_samples=args.max_samples,
                min_domain_samples=args.min_domain_samples,
                seed=args.seed,
            )
            print(
                f"Curacion '{domain}': leidas={stats['scanned']:,} | dominio={stats['domain_matched']:,} | "
                f"fallback_es={stats['fallback_used']:,} | total={stats['total_written']:,}"
            )
            common.prepare_specialist_work_dir(
                domain_dir,
                source_work_dir,
                dry_run=False,
                link_data=False,
                link_pretrain=True,
            )
            common.write_jsonl(domain_jsonl, rows, dry_run=False)
            common.write_json(
                os.path.join(domain_dir, "data", f"{domain}_curation.json"),
                {"domain": domain, "source_work_dir": source_work_dir, **stats},
                dry_run=False,
            )

        if args.fresh:
            common.reset_checkpoint(domain_dir, common.RESUME_SFT, args.dry_run)

        cmd = [
            "sft",
            "--work_dir", domain_dir,
            "--optimizer", str(args.optimizer),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--grad_accum", str(args.grad_accum),
            "--lr", str(args.lr),
            "--muon_lr", str(args.muon_lr),
            "--max_samples", str(args.max_samples),
            "--log_every", str(args.log_every),
            "--save_every", str(args.save_every),
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.grad_checkpoint:
            cmd.append("--grad_checkpoint")
        common.run_millm(cmd, args.dry_run)

        if not args.dry_run:
            out_pt = os.path.join(domain_dir, "out", "millm_sft_fp16.pt")
            common.report_artifact(out_pt, download_name)

    if not args.dry_run:
        print("")
        print("Siguiente paso recomendado: fusionar especialistas con 36_merge_ties_especialistas.py o 37_merge_dare_ties_especialistas.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
