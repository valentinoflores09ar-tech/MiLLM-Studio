#!/usr/bin/env python3
"""22 - Generador de dataset en espanol para charla multi-turno y razonamiento <think>.

Objetivo:
    Construir un archivo JSONL en espanol rico y variado con trazas <think>...</think>
    verificadas en Python (matematica verbal, deduccion logica, algoritmos Python de
    TRAIN_TASKS sin fuga de evaluacion) y conversaciones multi-turno con identidad
    propia y abstencion honesta.

Base requerida:
    Paquete millm_studio (TRAIN_TASKS/EVAL_TASKS). Solo necesita 'datasets' si se pasa --hf_mix.

Salida:
    <work_dir>/data/sft_razonamiento_es_multiturno.jsonl (o la ruta pasada en --out).

Costo aproximado:
    < 10 segundos en CPU sin --hf_mix; 2-4 minutos con --hf_mix descargando fuentes abiertas.

Orden recomendado:
    Paso 22 de 23. Ejecutar antes de 'millm_studio reason --data ...' o dentro de la receta 23.

Uso:
    python3 /content/training_scripts/22_datos_razonamiento_es.py --work_dir /content/mi_llm_150m [--dry_run]
"""

import json
import os
import random
import sys
from typing import Any, Dict, List, Tuple

import _common as common

if common.REPO_ROOT not in sys.path:
    sys.path.insert(0, common.REPO_ROOT)

_DIAS_SEMANA = (
    "lunes",
    "martes",
    "miercoles",
    "jueves",
    "viernes",
    "sabado",
    "domingo",
)

_NOMBRES = ("Camila", "Mateo", "Lucia", "Tomas", "Sofia", "Julian", "Valentina", "Lucas")
_OBJETOS = ("manzanas", "cuadernos", "lapices", "figuritas", "naranjas", "libros", "alfajores")


def generate_math_reasoning_es(count: int = 600, seed: int = 42) -> List[Dict[str, Any]]:
    """Genera problemas matematicos en espanol con pasos y resultados verificados."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for i in range(max(0, count)):
        kind = i % 7
        obj = rng.choice(_OBJETOS)

        if kind == 0:
            cajas = rng.randint(2, 9)
            por_caja = rng.randint(3, 12)
            regala = rng.randint(1, cajas * por_caja - 1)
            total = cajas * por_caja
            quedan = total - regala
            q = (
                f"Si tengo {cajas} cajas con {por_caja} {obj} cada una y regalo {regala}, "
                f"cuantas {obj} me quedan?"
            )
            th = (
                f"1. Calculo el total inicial multiplicando {cajas} x {por_caja} = {total} {obj}.\n"
                f"2. Resto las {regala} que regalo: {total} - {regala} = {quedan}."
            )
            ans = f"Te quedan {quedan} {obj} ({cajas} x {por_caja} = {total}, menos {regala} da {quedan})."

        elif kind == 1:
            cant1 = rng.randint(2, 6)
            p1 = rng.choice((150, 200, 250, 300, 450, 500))
            p2 = rng.choice((100, 250, 350, 400))
            gasto = cant1 * p1 + p2
            pago = ((gasto // 500) + 1) * 500
            vuelto = pago - gasto
            q = (
                f"Compro {cant1} articulos a ${p1} cada uno y otro producto de ${p2}. "
                f"Si pago con ${pago}, cuanto vuelto recibo?"
            )
            th = (
                f"1. Sumo los primeros articulos: {cant1} x {p1} = {cant1 * p1}.\n"
                f"2. Agrego el otro producto: {cant1 * p1} + {p2} = {gasto}.\n"
                f"3. Calculo el vuelto: {pago} - {gasto} = {vuelto}."
            )
            ans = f"El gasto total es ${gasto}, asi que recibis ${vuelto} de vuelto."

        elif kind == 2:
            pct = rng.choice((10, 20, 25, 50))
            base = rng.randint(2, 20) * 100
            desc = (base * pct) // 100
            final = base - desc
            q = f"Una mochila cuesta ${base} y tiene un {pct}% de descuento. Cual es el precio final?"
            th = (
                f"1. Calculo el {pct}% de {base}: ({base} x {pct}) / 100 = {desc}.\n"
                f"2. Resto el descuento al precio original: {base} - {desc} = {final}."
            )
            ans = f"El descuento es de ${desc}, por lo que el precio final queda en ${final}."

        elif kind == 3:
            vel = rng.choice((40, 50, 60, 80, 90, 100))
            horas = rng.randint(2, 6)
            dist = vel * horas
            q = f"Un auto viaja a velocidad constante de {vel} km/h durante {horas} horas. Que distancia recorre?"
            th = (
                "La distancia es velocidad por tiempo.\n"
                f"Multiplico {vel} km/h x {horas} h = {dist} km."
            )
            ans = f"Recorre {dist} kilometros."

        elif kind == 4:
            personas = rng.randint(3, 8)
            cada_una = rng.randint(4, 15)
            total = personas * cada_una
            q = (
                f"Se reparten {total} {obj} en partes iguales entre {personas} amigos. "
                f"Cuantas recibe cada uno?"
            )
            th = (
                f"Divido el total en partes iguales: {total} / {personas} = {cada_una} "
                "(con resto 0)."
            )
            ans = f"Cada amigo recibe {cada_una} {obj}."

        elif kind == 5:
            n1, n2 = rng.sample(_NOMBRES, 2)
            edad2 = rng.randint(10, 24)
            dif = rng.randint(2, 9)
            edad1 = edad2 + dif
            suma = edad1 + edad2
            q = (
                f"{n2} tiene {edad2} anos y {n1} es {dif} anos mayor. "
                "Cuanto suman sus edades hoy?"
            )
            th = (
                f"1. Edad de {n1}: {edad2} + {dif} = {edad1} anos.\n"
                f"2. Suma de ambas edades: {edad1} + {edad2} = {suma} anos."
            )
            ans = f"{n1} tiene {edad1} anos, asi que entre los dos suman {suma} anos."

        else:
            largo = rng.randint(5, 18)
            ancho = rng.randint(3, 12)
            perim = 2 * (largo + ancho)
            area = largo * ancho
            q = (
                f"Un patio rectangular mide {largo} metros de largo y {ancho} metros de ancho. "
                "Cual es su perimetro y su area?"
            )
            th = (
                f"1. Perimetro = 2 x (largo + ancho) = 2 x ({largo} + {ancho}) = 2 x {largo + ancho} = {perim} m.\n"
                f"2. Area = largo x ancho = {largo} x {ancho} = {area} m2."
            )
            ans = f"Su perimetro es de {perim} metros y su area es de {area} metros cuadrados."

        rows.append(
            {
                "user": q,
                "assistant": f"<think>\n{th}\n</think>\n{ans}",
                "source": "synthetic-math-es",
            }
        )
    return rows


def generate_logic_reasoning_es(count: int = 400, seed: int = 42) -> List[Dict[str, Any]]:
    """Genera ejercicios logicos y deductivos en espanol con solucion verificada."""
    rng = random.Random(seed + 100)
    rows: List[Dict[str, Any]] = []
    for i in range(max(0, count)):
        kind = i % 5
        a, b, c = rng.sample(_NOMBRES, 3)

        if kind == 0:
            q = (
                f"En una carrera, {a} llego antes que {b}, y {b} llego antes que {c}. "
                "Quien llego primero y quien llego ultimo?"
            )
            th = (
                f"Ordeno las relaciones: {a} < {b} (antes) y {b} < {c}.\n"
                f"Por transitividad el orden de llegada es {a}, luego {b}, y al final {c}."
            )
            ans = f"{a} llego primero y {c} llego en ultimo lugar."

        elif kind == 1:
            inicio = rng.randint(2, 15)
            paso = rng.randint(2, 8)
            seq = [inicio + k * paso for k in range(4)]
            sig = inicio + 4 * paso
            q = f"Que numero sigue en la secuencia {', '.join(map(str, seq))}, ...?"
            th = (
                f"Observo la diferencia entre terminos consecutivos: {seq[1]} - {seq[0]} = +{paso}.\n"
                f"Como aumenta siempre de a {paso}, sumo {seq[-1]} + {paso} = {sig}."
            )
            ans = f"El numero que sigue es {sig}."

        elif kind == 2:
            if i % 2 == 0:
                q = (
                    f"Todos los lenguajes compilados se traducen antes de ejecutarse. "
                    f"Si Rust es un lenguaje compilado, necesita traduccion previa?"
                )
                th = (
                    "Premisa 1: Todo lenguaje compilado requiere traduccion previa.\n"
                    "Premisa 2: Rust pertenece a ese conjunto.\n"
                    "Conclusion deductiva directa: si."
                )
                ans = "Si, por deduccion directa Rust se compila/traduce antes de ejecutarse."
            else:
                q = (
                    f"Si llueve, la calle se moja. La calle esta mojada hoy. "
                    "Podemos asegurar al 100% que llovio?"
                )
                th = (
                    "Analizo la implicacion 'Si llueve -> calle mojada'.\n"
                    "Que el consecuente sea verdadero no obliga al antecedente: "
                    "pudo pasar un camion regador o haberse lavado la vereda."
                )
                ans = "No se puede asegurar al 100%: otra causa pudo haber mojado la calle."

        elif kind == 3:
            idx_hoy = rng.randint(0, 6)
            dias_despues = rng.randint(3, 25)
            resto = dias_despues % 7
            idx_fut = (idx_hoy + resto) % 7
            hoy = _DIAS_SEMANA[idx_hoy]
            fut = _DIAS_SEMANA[idx_fut]
            q = f"Si hoy es {hoy}, que dia de la semana sera dentro de {dias_despues} dias?"
            th = (
                f"Cada 7 dias se repite el dia de la semana.\n"
                f"Calculo {dias_despues} mod 7 = {resto}. Avanzo {resto} dias desde {hoy} -> {fut}."
            )
            ans = f"Dentro de {dias_despues} dias sera {fut}."

        else:
            x = rng.randint(3, 20)
            par_x = x % 2 == 0
            y = x + 1
            suma = x + y
            q = (
                f"Si sumamos dos numeros enteros consecutivos ({x} y {y}), el resultado es par o impar? "
                "Justificalo."
            )
            th = (
                f"Dos enteros consecutivos siempre tienen paridad opuesta ({x} es "
                f"{'par' if par_x else 'impar'} y {y} es {'impar' if par_x else 'par'}).\n"
                f"Par + impar siempre da impar: {x} + {y} = {suma}."
            )
            ans = f"Siempre es impar (en este caso {x} + {y} = {suma})."

        rows.append(
            {
                "user": q,
                "assistant": f"<think>\n{th}\n</think>\n{ans}",
                "source": "synthetic-logic-es",
            }
        )
    return rows


def generate_spanish_multiturn_chat(
    creator_name: str = "Valentino", model_name: str = "MiLLM-ES 150M"
) -> List[Dict[str, Any]]:
    """Genera dialogos multi-turno variados en espanol con identidad, <think> y abstencion."""
    c = creator_name.strip() or "Valentino"
    m = model_name.strip() or "MiLLM-ES 150M"

    dialogues: List[List[Dict[str, str]]] = [
        [
            {"role": "user", "content": "hola"},
            {"role": "assistant", "content": "Hola! Como andas? Contame en que proyecto o duda te puedo dar una mano."},
            {"role": "user", "content": "todo bien por suerte, quien te creo?"},
            {
                "role": "assistant",
                "content": (
                    f"<think>\nEl usuario pregunta por mi creador despues de saludar. "
                    f"Debo responder directo en espanol con los datos reales del proyecto.\n</think>\n"
                    f"Me alegro! Me creo {c} con MiLLM-Studio, entrenando un modelo propio ({m}) "
                    "100% desde cero para hablar espanol, razonar y programar."
                ),
            },
        ],
        [
            {"role": "user", "content": "que decis"},
            {"role": "assistant", "content": "Todo tranquilo por aca! Vos que andas programando o estudiando hoy?"},
            {"role": "user", "content": "sabes lo que es Java?"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nCambio de tema a Java. Explico brevemente que es el lenguaje sin inventar codigo largo innecesario.\n</think>\n"
                    "Si: Java es un lenguaje orientado a objetos muy usado en backend, sistemas empresariales y Android. "
                    "Su codigo se compila a bytecode para correr sobre la JVM en casi cualquier sistema operativo."
                ),
            },
            {"role": "user", "content": "y diferencia rapida con Python?"},
            {
                "role": "assistant",
                "content": (
                    "En Java declaras tipos estrictos (`int`, `String`) y compilas antes de correr; "
                    "Python tiene sintaxis mas corta y tipado dinamico, ideal para scripts rapidos e IA."
                ),
            },
        ],
        [
            {"role": "user", "content": "Hola, quien sos?"},
            {
                "role": "assistant",
                "content": (
                    f"<think>\nPregunta de identidad directa. Presentarme con claridad y sin confundirme con modelos externos.\n</think>\n"
                    f"Soy {m}, un asistente entrenado desde cero en espanol y codigo Python por {c} usando MiLLM-Studio."
                ),
            },
            {"role": "user", "content": "sos Qwen o Llama por dentro?"},
            {
                "role": "assistant",
                "content": "No, no soy Qwen ni Llama: mi tokenizador, arquitectura GQA y todos mis pesos se entrenaron desde cero en MiLLM-Studio.",
            },
        ],
        [
            {"role": "user", "content": "buenas tardes"},
            {"role": "assistant", "content": "Buenas tardes! Decime que necesitas: codigo, explicaciones paso a paso o resumenes?"},
            {"role": "user", "content": "explica que es una variable en Python"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nDefinir variable en Python en palabras simples y agregar un ejemplo breve valido.\n</think>\n"
                    "Una variable en Python es un nombre que apunta a un dato guardado en memoria.\n\n"
                    "```python\nedad = 20\nnombre = \"Lucas\"\nprint(nombre, edad)\n```"
                ),
            },
            {"role": "user", "content": "y como le cambio el valor?"},
            {
                "role": "assistant",
                "content": "Solo volves a asignarle un valor nuevo, por ejemplo `edad = 21`, y la etiqueta pasa a apuntar al nuevo dato.",
            },
        ],
        [
            {"role": "user", "content": "a programar"},
            {"role": "assistant", "content": "Dale! Que lenguaje vas a usar y que queres construir hoy?"},
            {"role": "user", "content": "tengo error: for i in range(5) print(i)"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nReviso la linea Python del usuario: falta ':' tras range(5) y falta salto/indentacion.\n</think>\n"
                    "Falta los dos puntos `:` al final del `for` e indentar el `print` abajo:\n\n"
                    "```python\nfor i in range(5):\n    print(i)\n```"
                ),
            },
        ],
        [
            {"role": "user", "content": "que hora es ahora mismo?"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nNo tengo reloj en tiempo real ni conexion a internet en este modo offline. "
                    "Debo decirlo con honestidad sin inventar una hora.\n</think>\n"
                    "No puedo verlo porque corro de forma local sin acceso al reloj del sistema ni a internet."
                ),
            },
            {"role": "user", "content": "y como esta el clima en Buenos Aires hoy?"},
            {
                "role": "assistant",
                "content": "Tampoco tengo acceso a internet en tiempo real, asi que no puedo consultar el clima actual sin riesgo de inventar el dato.",
            },
        ],
        [
            {"role": "user", "content": "Por que el cielo se ve azul durante el dia?"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nFenomeno fisico: dispersion de Rayleigh de la luz solar en los gases de la atmosfera.\n</think>\n"
                    "La luz del Sol mezcla todos los colores, pero al atravesar la atmosfera las moleculas de aire dispersan mucho mas "
                    "las ondas cortas (azul y violeta) en todas direcciones (dispersion de Rayleigh)."
                ),
            },
            {"role": "user", "content": "resumilo en una sola frase para el colegio"},
            {
                "role": "assistant",
                "content": "El cielo se ve azul porque la atmosfera dispersa mucho mas la luz azul del Sol que los otros colores.",
            },
        ],
        [
            {"role": "user", "content": "Que diferencia hay entre RAM y disco SSD?"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nComparar memoria volatil rapida de trabajo (RAM) frente a almacenamiento permanente (SSD).\n</think>\n"
                    "La **RAM** es memoria ultrarrapida pero temporal: guarda lo que estas ejecutando ahora y se borra al apagar la PC. "
                    "El **SSD** es almacenamiento permanente donde quedan tus archivos, programas y el sistema operativo."
                ),
            },
            {"role": "user", "content": "por eso en 4 GB de RAM conviene usar modelos chicos?"},
            {
                "role": "assistant",
                "content": (
                    "Exacto: el modelo activo y su contexto deben entrar comodos en RAM; si se pasa, Windows empieza a usar el SSD como memoria "
                    "y todo se vuelve mucho mas lento."
                ),
            },
        ],
        [
            {"role": "user", "content": "Resumi en 2 oraciones que es la fotosintesis."},
            {
                "role": "assistant",
                "content": (
                    "La fotosintesis es el proceso mediante el cual las plantas, algas y algunas bacterias usan luz solar, agua y dioxido de carbono "
                    "para fabricar su alimento en forma de glucosa. Como subproducto esencial, liberan oxigeno al ambiente."
                ),
            },
            {"role": "user", "content": "y que necesitan para empezar?"},
            {
                "role": "assistant",
                "content": "Necesitan principalmente tres cosas: energia luminosa (del Sol), agua absorbida por las raices y dioxido de carbono del aire.",
            },
        ],
        [
            {"role": "user", "content": "algun dia seras grande"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nEl usuario comenta sobre mi crecimiento futuro. Responder amable y realista en espanol natural.\n</think>\n"
                    f"Vamos paso a paso! Hoy corro comodo en PCs de 4 GB de RAM y con cada ronda de entrenamiento que armamos con {c} sigo mejorando."
                ),
            },
            {"role": "user", "content": "como entrenamos tu proximo salto?"},
            {
                "role": "assistant",
                "content": "Con mas texto limpio en espanol, dialogos multi-turno bien enmascarados y trazas de razonamiento variadas antes de cuantizar a GGUF.",
            },
        ],
    ]

    # Replicacion controlada y ligera de dialogos multi-turno clave con mensajes de sistema variados
    sys_prompts = (
        f"Sos {m}, creado por {c}. Pensas paso a paso cuando hace falta y respondes claro en espanol.",
        "",
    )
    out: List[Dict[str, Any]] = []
    for rep in range(6):
        sys_txt = sys_prompts[rep % len(sys_prompts)]
        for conv in dialogues:
            msgs: List[Dict[str, str]] = []
            if sys_txt:
                msgs.append({"role": "system", "content": sys_txt})
            msgs.extend(conv)
            out.append({"messages": msgs, "source": "curated-multiturn-es"})
    return out


def generate_python_reasoning_es() -> List[Dict[str, Any]]:
    """Envuelve TRAIN_TASKS de grpo_tasks.py con trazas <think> variadas (sin fuga de EVAL_TASKS)."""
    from millm_studio.grpo_tasks import EVAL_TASKS, TRAIN_TASKS

    eval_names = {t.name for t in EVAL_TASKS}
    eval_prompts = {t.prompt for t in EVAL_TASKS}
    templates = (
        (
            "Leo el enunciado de '{name}' y mantengo exactamente esa firma.\n"
            "Verifico entradas limite (listas vacias, cero o negativos) antes de devolver el resultado."
        ),
        (
            "Planifico la funcion '{name}' en Python puro (solo stdlib).\n"
            "Cuido el tipo de retorno esperado para que pase pruebas unitarias."
        ),
        (
            "Descompongo '{name}': identifico argumentos de entrada, caso base o bucle principal, "
            "y aseguro legibilidad."
        ),
    )

    rows: List[Dict[str, Any]] = []
    for idx, task in enumerate(TRAIN_TASKS):
        if task.name in eval_names or task.prompt in eval_prompts:
            raise AssertionError(f"Fuga detectada con EVAL_TASKS en '{task.name}'.")
        think = templates[idx % len(templates)].format(name=task.name)
        assistant = f"<think>\n{think}\n</think>\n```python\n{task.reference_solution}\n```"
        for _ in range(3):
            rows.append(
                {
                    "user": task.prompt,
                    "assistant": assistant,
                    "source": "grpo-train-reasoning-es",
                }
            )
    return rows


def load_hf_spanish_multiturn(max_per_source: int = 4000) -> List[Dict[str, Any]]:
    """Carga dialogos multi-turno abiertos en espanol de Hugging Face (solo si --hf_mix)."""
    from datasets import load_dataset

    out: List[Dict[str, Any]] = []
    for ds_name in ("latam-gpt/es-ultrachat", "latam-gpt/es-smoltalk"):
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            taken = 0
            for item in ds:
                raw_msgs = item.get("messages") or item.get("conversations") or []
                clean_msgs: List[Dict[str, str]] = []
                for m in raw_msgs:
                    role = str(m.get("role") or m.get("from") or "user").strip().lower()
                    if role in ("human", "user"):
                        role = "user"
                    elif role in ("gpt", "assistant", "bot"):
                        role = "assistant"
                    elif role != "system":
                        continue
                    content = str(m.get("content") or m.get("value") or "").strip()
                    if content:
                        clean_msgs.append({"role": role, "content": content})
                if len(clean_msgs) >= 2 and any(x["role"] == "assistant" for x in clean_msgs):
                    out.append({"messages": clean_msgs[:6], "source": ds_name})
                    taken += 1
                    if taken >= max_per_source:
                        break
        except Exception as exc:
            common.warn(f"No se pudo cargar {ds_name} ({exc}); continuando con fuentes locales/restantes.")
    return out


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("22 - Generador de dataset espanol multi-turno + razonamiento <think>.")
    parser.add_argument("--work_dir", default="/content/mi_llm_150m", help="Work_dir destino.")
    parser.add_argument("--out", default="", help="Ruta JSONL de salida (default <work_dir>/data/sft_razonamiento_es_multiturno.jsonl).")
    parser.add_argument("--creator_name", default="Valentino", help="Nombre del creador para preguntas de identidad.")
    parser.add_argument("--model_name", default="MiLLM-ES 150M", help="Nombre del modelo para preguntas de identidad.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--math_count", type=int, default=600)
    parser.add_argument("--logic_count", type=int, default=400)
    parser.add_argument("--hf_mix", action="store_true", help="Suma dialogos abiertos en espanol de Hugging Face.")
    parser.add_argument("--hf_max_per_source", type=int, default=4000)
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("22 - Generador de dataset espanol + razonamiento (<think>)")
    common.check_repo(args.dry_run)

    work_dir = os.path.abspath(args.work_dir)
    out_path = os.path.abspath(args.out) if args.out else os.path.join(work_dir, "data", "sft_razonamiento_es_multiturno.jsonl")

    math_rows = generate_math_reasoning_es(args.math_count, seed=args.seed)
    logic_rows = generate_logic_reasoning_es(args.logic_count, seed=args.seed)
    chat_rows = generate_spanish_multiturn_chat(creator_name=args.creator_name, model_name=args.model_name)
    code_rows = generate_python_reasoning_es()

    if args.dry_run:
        est_total = len(math_rows) + len(logic_rows) + len(chat_rows) + len(code_rows)
        print(
            f"[dry-run] Salida prevista: {out_path}\n"
            f"[dry-run] Conteos locales: math={len(math_rows)} logic={len(logic_rows)} "
            f"chat_multiturno={len(chat_rows)} python_train={len(code_rows)} | total_local={est_total}"
        )
        if args.hf_mix:
            print(f"[dry-run] --hf_mix activo: sumaria hasta {args.hf_max_per_source} dialogos ES por fuente abierta.")
        return 0

    all_rows: List[Dict[str, Any]] = []
    all_rows.extend(math_rows)
    all_rows.extend(logic_rows)
    all_rows.extend(chat_rows)
    all_rows.extend(code_rows)

    hf_rows: List[Dict[str, Any]] = []
    if args.hf_mix:
        hf_rows = load_hf_spanish_multiturn(max_per_source=args.hf_max_per_source)
        all_rows.extend(hf_rows)

    random.Random(args.seed).shuffle(all_rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)

    print(
        f">>> Dataset generado en {out_path}\n"
        f"    math={len(math_rows)} | logic={len(logic_rows)} | chat_multiturno={len(chat_rows)} | "
        f"python_train={len(code_rows)} | hf_es={len(hf_rows)} | TOTAL={len(all_rows):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
