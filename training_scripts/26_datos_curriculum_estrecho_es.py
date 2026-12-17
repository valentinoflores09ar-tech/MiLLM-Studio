#!/usr/bin/env python3
"""26 - Generador local deterministico de curriculum estrecho en espanol (estilo TinyStories).

Objetivo:
    Construir sin descargas externas (100% stdlib y deterministico) un dataset
    en espanol de dominio estrecho compuesto por micro-relatos coherentes,
    micro-dialogos naturales, aritmetica/logica basica y Python simple, con
    particion estricta sin fuga entre train y held-out. Opcionalmente entrena un
    tokenizador BPE propio con --train_tokenizer.

Base requerida:
    Ninguna (100% stdlib en local o Colab). Requiere `tokenizers` solo si pasas --train_tokenizer.

Salida:
    <work_dir>/data/curriculum_estrecho_es.txt    (documentos delimitados por <|eos|>)
    <work_dir>/data/curriculum_estrecho_sft.jsonl (pares {"user","assistant","source"})
    <work_dir>/data/curriculum_val_heldout.txt    (held-out separado, 0% fuga con train)
    <work_dir>/tokenizer.json                     (solo si se pasa --train_tokenizer)

Costo aproximado T4:
    < 2 segundos en CPU local (sin GPU ni internet).

Orden recomendado:
    Paso 26 de 40. Puede usarse antes de 27_tokenizer_bpe_custom.py o como curriculum
    limpio para ablaciones rapidas y ajuste fino SFT.

Uso:
    python3 training_scripts/26_datos_curriculum_estrecho_es.py --work_dir /content/mi_llm_curriculum --dry_run
    python3 training_scripts/26_datos_curriculum_estrecho_es.py --work_dir /content/mi_llm_curriculum --stories 2000 --val_stories 200 --train_tokenizer
"""

import json
import os
import random
from typing import Dict, List, Set, Tuple

import _common as common


SOURCE_TAG = "curriculum-estrecho-es"

# Personajes disjuntos entre train y held-out para garantizar 0% fuga tematica/nominal.
_TRAIN_CHARS: Tuple[Tuple[str, str], ...] = (
    ("Lucia", "f"),
    ("Mateo", "m"),
    ("Sofia", "f"),
    ("Lucas", "m"),
    ("Clara", "f"),
    ("Bruno", "m"),
    ("Elena", "f"),
    ("Diego", "m"),
    ("Paula", "f"),
    ("Tomas", "m"),
    ("Julia", "f"),
    ("Marco", "m"),
    ("Irene", "f"),
    ("Pablo", "m"),
    ("Nora", "f"),
    ("Ivan", "m"),
    ("Laura", "f"),
    ("Hugo", "m"),
)

_VAL_CHARS: Tuple[Tuple[str, str], ...] = (
    ("Valentina", "f"),
    ("Martin", "m"),
    ("Camila", "f"),
    ("Nicolas", "m"),
    ("Alma", "f"),
    ("Joaquin", "m"),
    ("Renata", "f"),
    ("Gael", "m"),
)

_COMPANIONS: Tuple[str, ...] = (
    "su perro Toby",
    "su gata Luna",
    "su abuela Rosa",
    "su hermano menor",
    "su amiga Vera",
    "su vecino Pedro",
    "su prima Lara",
    "su maestro Dario",
    "su companero Leo",
    "su tia Marta",
    "su amigo Simon",
    "su hermana Abril",
    "su abuelo Roque",
    "su conejo Copo",
    "su tortuga Pepa",
    "su vecina Olga",
)

_PLACES: Tuple[Tuple[str, str], ...] = (
    ("en el parque", "los arboles altos"),
    ("en la biblioteca", "los estantes de madera"),
    ("junto al rio", "las piedras lisas"),
    ("en el jardin", "las flores amarillas"),
    ("en la plaza", "la fuente antigua"),
    ("en el taller", "las mesas ordenadas"),
    ("en la cocina", "el aroma a pan tibio"),
    ("en la montana", "el sendero tranquilo"),
    ("en la escuela", "el patio soleado"),
    ("en el bosque", "las hojas secas"),
    ("en la playa", "la arena humeda"),
    ("en el museo", "las vitrinas iluminadas"),
    ("en el invernadero", "las macetas verdes"),
    ("en la estacion", "los bancos azules"),
    ("en el mirador", "las nubes blancas"),
    ("en la huerta", "los surcos recien regados"),
    ("en la carpinteria", "las virutas de pino"),
    ("en el observatorio", "los mapas estelares"),
)

_OBJECTS: Tuple[Tuple[str, str, str], ...] = (
    ("una pelota roja", "la pelota roja", "hacer rebotar"),
    ("un libro ilustrado", "el libro ilustrado", "leer en voz alta"),
    ("una cometa azul", "la cometa azul", "remontar al viento"),
    ("un cuaderno verde", "el cuaderno verde", "dibujar paisajes"),
    ("una lupa pequena", "la lupa pequena", "observar insectos"),
    ("un reloj de madera", "el reloj de madera", "medir minutos"),
    ("una semilla brillante", "la semilla brillante", "plantar en tierra"),
    ("un pincel nuevo", "el pincel nuevo", "pintar acuarelas"),
    ("una linterna amarilla", "la linterna amarilla", "iluminar senderos"),
    ("un mapa doblado", "el mapa doblado", "descifrar rutas"),
    ("una flauta dulce", "la flauta dulce", "tocar una melodia"),
    ("un frasco de vidrio", "el frasco de vidrio", "guardar piedritas"),
    ("una brujula plateada", "la brujula plateada", "buscar el norte"),
    ("un barquito de papel", "el barquito de papel", "navegar charcos"),
    ("un telescopio ligero", "el telescopio ligero", "mirar estrellas"),
    ("una caja de colores", "la caja de colores", "mezclar tonos"),
    ("un rompecabezas chico", "el rompecabezas chico", "armar figuras"),
    ("una bufanda tejida", "la bufanda tejida", "abrigarse del viento"),
    ("un silbato de metal", "el silbato de metal", "marcar el ritmo"),
    ("una regadera naranja", "la regadera naranja", "regar plantines"),
)

_TIMES: Tuple[str, ...] = (
    "Una manana soleada",
    "Una tarde tranquila",
    "Despues de la lluvia",
    "Al comenzar la primavera",
    "Durante un sabado fresco",
    "Antes del atardecer",
    "Con la brisa de otono",
    "Al salir el primer rayo de sol",
    "Un domingo sereno",
    "Al terminar el mediodia",
    "Bajo un cielo despejado",
    "Al caer la llovizna suave",
)

_ADJECTIVES: Tuple[str, ...] = (
    "curioso",
    "atento",
    "entusiasta",
    "paciente",
    "alegre",
    "prudente",
    "sereno",
    "observador",
)

_SNACKS_STORY: Tuple[str, ...] = (
    "unas galletas de avena",
    "mandarinas dulces",
    "pan casero con miel",
    "jugo de naranja recien exprimido",
    "bizcochos tibios",
    "una taza de te suave",
    "manzanas cortadas en gajos",
    "tostadas crocantes",
)

_LESSONS: Tuple[str, ...] = (
    "Aprendio que compartir multiplica la alegria.",
    "Comprendio que la paciencia ayuda a resolver cualquier problema.",
    "Descubrio que observar con calma revela detalles importantes.",
    "Sintio orgullo por terminar lo que habia empezado con esfuerzo.",
    "Recordo que pedir ayuda a tiempo vuelve todo mas sencillo.",
    "Noto que cuidar las cosas pequenas hace grande cada dia.",
    "Entendio que practicar un poco cada tarde da buenos resultados.",
    "Valoro la importancia de escuchar con respeto a los demas.",
)


def _format_story(
    template_id: int,
    char_name: str,
    gender: str,
    companion: str,
    place_prep: str,
    place_detail: str,
    obj_indef: str,
    obj_def: str,
    obj_verb: str,
    time_phrase: str,
    adj_m: str,
    snack: str,
    lesson: str,
) -> str:
    contento = "contenta" if gender == "f" else "contento"
    cansado = "cansada" if gender == "f" else "cansado"
    listo = "lista" if gender == "f" else "listo"
    art_el = "ella" if gender == "f" else "el"
    if gender == "f":
        adj = adj_m[:-1] + "a" if adj_m.endswith("o") else (adj_m + "a" if adj_m == "observador" else adj_m)
    else:
        adj = adj_m

    if template_id == 0:
        return (
            f"{time_phrase}, {char_name} salio a caminar {place_prep} junto a {companion}. "
            f"Cerca de {place_detail} encontro {obj_indef} que brillaba bajo la luz. "
            f"Muy {adj}, decidio probar como {obj_verb} sin apuro y con cuidado. "
            f"Cuando termino, guardo {obj_def} para el dia siguiente y merendo {snack} muy {contento}. "
            f"{lesson}"
        )
    if template_id == 1:
        return (
            f"{char_name} llevaba tiempo buscando {obj_indef} para llevar {place_prep}. "
            f"Apenas llego donde estaban {place_detail}, {companion} le sugirio empezar paso a paso. "
            f"Aunque al principio parecia dificil, {char_name} intento una vez mas con actitud {adj}. "
            f"Al lograr {obj_verb} con {obj_def}, celebraron con {snack}. {lesson}"
        )
    if template_id == 2:
        return (
            f"{time_phrase}, {companion} invito a {char_name} a pasar un rato {place_prep}. "
            f"Llevaron {obj_indef} en una mochila liviana y se detuvieron junto a {place_detail}. "
            f"Como el viento cambiaba rapido, tuvieron que turnarse para {obj_verb}. "
            f"Al caer la tarde, aunque estaban un poco {cansado}s, compartieron {snack}. {lesson}"
        )
    if template_id == 3:
        return (
            f"En un rincon tranquilo {place_prep}, {char_name} observaba {place_detail} en silencio. "
            f"De pronto noto que {obj_def} se habia quedado olvidado sobre una piedra. "
            f"Con la ayuda de {companion}, pregunto a quienes pasaban hasta encontrar a su dueno. "
            f"Agradecidos, compartieron {snack} y {char_name} se sintio {contento}. {lesson}"
        )
    if template_id == 4:
        return (
            f"{char_name} queria aprender a {obj_verb} mejor antes de la feria del barrio. "
            f"Cada dia practicaba {place_prep}, justo frente a {place_detail}, usando {obj_indef}. "
            f"{companion} miraba con atencion y anotaba cada avance en una libreta. "
            f"Cuando llego la fecha esperada, {char_name} estaba {listo} y brindo con {snack}. {lesson}"
        )
    if template_id == 5:
        return (
            f"{time_phrase}, mientras ordenaba {place_prep}, {char_name} descubrio {obj_indef} detras de {place_detail}. "
            f"No sabia si funcionaria bien, pero para {art_el} era una ocasion ideal para experimentar. "
            f"Llamo a {companion} y juntos probaron {obj_verb} despacio hasta dominar la tecnica. "
            f"Despues disfrutaron {snack} y anotaron la idea para el proximo fin de semana. {lesson}"
        )
    if template_id == 6:
        return (
            f"Antes de empezar las clases, {char_name} paso {place_prep} a saludar a {companion}. "
            f"Entre {place_detail} vieron {obj_indef} y decidieron revisar si estaba en buen estado. "
            f"Con gesto {adj}, limpiaron el polvo y ensayaron {obj_verb} durante diez minutos. "
            f"Antes de despedirse compartieron {snack} y prometieron volver pronto. {lesson}"
        )
    return (
        f"{time_phrase}, {char_name} dibujo un mapa sencillo para llegar {place_prep}. "
        f"En el camino encontro a {companion}, quien traia {obj_indef} bien guardado. "
        f"Al pie de {place_detail} se sentaron a {obj_verb} mientras escuchaban los pajaros. "
        f"Con {snack} en la mochila, regresaron {contento}s antes de que anocheciera. {lesson}"
    )


def generate_stories(
    count: int,
    rng: random.Random,
    chars: Tuple[Tuple[str, str], ...],
    forbidden: Set[str],
) -> List[str]:
    """Genera `count` micro-relatos unicos en espanol sin repetir ni chocar con `forbidden`."""
    stories: List[str] = []
    local_seen: Set[str] = set()
    attempts = 0
    max_attempts = max(1000, count * 25)
    while len(stories) < count and attempts < max_attempts:
        attempts += 1
        template_id = attempts % 8
        char_name, gender = rng.choice(chars)
        companion = rng.choice(_COMPANIONS)
        place_prep, place_detail = rng.choice(_PLACES)
        obj_indef, obj_def, obj_verb = rng.choice(_OBJECTS)
        time_phrase = rng.choice(_TIMES)
        adj_m = rng.choice(_ADJECTIVES)
        snack = rng.choice(_SNACKS_STORY)
        lesson = rng.choice(_LESSONS)
        text = _format_story(
            template_id=template_id,
            char_name=char_name,
            gender=gender,
            companion=companion,
            place_prep=place_prep,
            place_detail=place_detail,
            obj_indef=obj_indef,
            obj_def=obj_def,
            obj_verb=obj_verb,
            time_phrase=time_phrase,
            adj_m=adj_m,
            snack=snack,
            lesson=lesson,
        )
        if text in local_seen or text in forbidden:
            continue
        local_seen.add(text)
        stories.append(text)
    if len(stories) < count:
        idx = 0
        while len(stories) < count:
            idx += 1
            char_name, gender = chars[idx % len(chars)]
            place_prep, place_detail = _PLACES[idx % len(_PLACES)]
            obj_indef, obj_def, obj_verb = _OBJECTS[(idx // 3) % len(_OBJECTS)]
            companion = _COMPANIONS[(idx // 5) % len(_COMPANIONS)]
            base = _format_story(
                template_id=idx % 8,
                char_name=char_name,
                gender=gender,
                companion=companion,
                place_prep=place_prep,
                place_detail=place_detail,
                obj_indef=obj_indef,
                obj_def=obj_def,
                obj_verb=obj_verb,
                time_phrase=f"En la jornada numero {idx}",
                adj_m=_ADJECTIVES[idx % len(_ADJECTIVES)],
                snack=_SNACKS_STORY[idx % len(_SNACKS_STORY)],
                lesson=_LESSONS[idx % len(_LESSONS)],
            )
            if base not in local_seen and base not in forbidden:
                local_seen.add(base)
                stories.append(base)
    return stories


def generate_dialogues(count: int, seed: int) -> List[Dict[str, str]]:
    """Genera micro-dialogos naturales en espanol para pretrain + SFT."""
    rng = random.Random(seed + 101)
    greetings = (
        "Hola, como va tu dia?",
        "Buenas! Como andas hoy?",
        "Hola, tenes un minuto para charlar?",
        "Buen dia, como empezaste la manana?",
        "Buenas tardes, todo tranquilo por ahi?",
    )
    study_topics = (
        ("matematicas", "practicar diez minutos con ejercicios faciles antes de pasar a los largos"),
        ("programacion en Python", "escribir una funcion chica y probarla con dos o tres ejemplos reales"),
        ("lectura comprensiva", "resumir cada parrafo en una sola oracion con tus propias palabras"),
        ("historia", "armar una linea de tiempo corta con las fechas principales"),
        ("ingles", "leer en voz alta cinco frases cotidianas y repetirlas sin mirar"),
        ("biologia", "dibujar un esquema con flechas sobre como funciona cada parte"),
        ("geografia", "ubicar primero los rios y montanas principales en un mapa mudo"),
        ("fisica", "anotar las unidades de cada dato antes de aplicar una formula"),
    )
    snacks = (
        ("tostadas con queso", "un vaso de agua o mate"),
        ("fruta cortada con avena", "un te tibio"),
        ("un sandwich simple", "jugo natural"),
        ("yogur con semillas", "una manzana"),
        ("galletas caseras", "leche chocolatada"),
        ("licuado de banana", "unas nueces"),
    )
    activities = (
        ("caminar por el parque", "despejar la mente y mover un poco el cuerpo"),
        ("ordenar el escritorio", "encontrar todo mas rapido al estudiar"),
        ("leer un capitulo corto", "descansar de las pantallas un rato"),
        ("cocinar algo casero", "disfrutar una pausa tranquila"),
        ("regar las plantas", "conectar un momento con algo distinto"),
        ("escuchar musica tranquila", "bajar el ritmo despues de concentrarte"),
    )
    concepts = (
        ("fotosintesis", "el proceso con el que las plantas fabrican su alimento usando luz solar, agua y aire"),
        ("gravedad", "la fuerza natural que atrae los cuerpos hacia el centro de la Tierra y ordena las orbitas"),
        ("algoritmo", "una secuencia ordenada y finita de pasos claros para resolver un problema"),
        ("memoria RAM", "el espacio rapido y temporal donde la computadora guarda lo que esta usando ahora"),
        ("ecosistema", "el conjunto formado por seres vivos y el ambiente fisico donde interactuan"),
        ("fraccion", "una forma de expresar cuantas partes iguales tomamos de un entero dividido"),
    )

    rows: List[Dict[str, str]] = []
    for i in range(max(0, count)):
        kind = i % 6
        name, gender = _TRAIN_CHARS[i % len(_TRAIN_CHARS)]
        if kind == 0:
            g = rng.choice(greetings)
            topic, tip = rng.choice(study_topics)
            u = f"{g} Quiero organizar un rato para estudiar {topic}."
            a = (
                f"Hola! Que buena iniciativa. Para arrancar sin trabarte con {topic}, "
                f"te conviene {tip}. Si queres lo dividimos en bloques de 20 minutos."
            )
        elif kind == 1:
            food, drink = rng.choice(snacks)
            u = f"Estoy con {name} y buscamos algo rapido para merendar despues de cursar."
            a = (
                f"Pueden preparar {food} acompanado con {drink}. Es liviano, "
                "lleva pocos minutos y alcanza bien para seguir la tarde."
            )
        elif kind == 2:
            act, benefit = rng.choice(activities)
            u = f"Hoy termine temprano mis tareas y no se si {act} o quedarme mirando el telefono."
            a = (
                f"Te recomiendo {act}: te va a servir para {benefit}. "
                "Despues podes volver mucho mas descansado."
            )
        elif kind == 3:
            place_prep, detail = rng.choice(_PLACES)
            u = f"Contame en dos oraciones que se siente estar {place_prep}."
            a = (
                f"Estar {place_prep} invita a bajar el ritmo y prestar atencion a {detail}. "
                "Es un buen lugar para pensar con claridad y disfrutar del momento."
            )
        elif kind == 4:
            concept, desc = rng.choice(concepts)
            u = f"Me explicas en palabras simples que es {concept}?"
            a = f"Claro: {concept} es {desc}."
        else:
            adj = "contenta" if gender == "f" else "contento"
            _, obj_def, obj_verb = rng.choice(_OBJECTS)
            u = f"Ayude a {name} a {obj_verb} usando {obj_def} y quedo re {adj}. Que hacemos ahora?"
            a = (
                f"Que bien que lograron {obj_verb} juntos! Pueden anotar que les funciono "
                "y descansar unos minutos antes de elegir el proximo desafio."
            )
        rows.append({"user": u, "assistant": a, "source": SOURCE_TAG})
    return rows


def generate_arithmetic_logic(count: int, seed: int) -> List[Dict[str, str]]:
    """Genera ejercicios verificados de aritmetica y logica basica en espanol."""
    rng = random.Random(seed + 202)
    items = ("cuadernos", "lapices", "manzanas", "libros", "figuritas", "naranjas", "marcadores", "monedas", "fichas")
    days = ("lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo")
    rows: List[Dict[str, str]] = []

    for i in range(max(0, count)):
        kind = i % 7
        if kind == 0:
            a = rng.randint(12, 185)
            b = rng.randint(7, 145)
            total = a + b
            u = f"Cuanto es {a} + {b}?"
            a_txt = f"{a} + {b} = {total}."
        elif kind == 1:
            a = rng.randint(40, 220)
            b = rng.randint(10, a - 1)
            u = f"Si tengo {a} puntos y pierdo {b}, cuantos me quedan?"
            a_txt = f"Restamos {a} - {b} = {a - b} puntos."
        elif kind == 2:
            grupos = rng.randint(2, 12)
            por_grupo = rng.randint(3, 14)
            regala = rng.randint(1, grupos * por_grupo - 1)
            total = grupos * por_grupo
            queda = total - regala
            item = rng.choice(items)
            u = f"Tengo {grupos} cajas con {por_grupo} {item} cada una y reparto {regala}. Cuantos quedan?"
            a_txt = f"Primero calculo {grupos} x {por_grupo} = {total} {item}. Luego resto {regala}: quedan {queda}."
        elif kind == 3:
            dividendo_factor = rng.randint(3, 15)
            divisor = rng.randint(2, 9)
            total = dividendo_factor * divisor
            item = rng.choice(items)
            u = f"Si repartimos {total} {item} en partes iguales entre {divisor} personas, cuantos recibe cada una?"
            a_txt = f"Dividimos {total} / {divisor} = {dividendo_factor}. Cada persona recibe {dividendo_factor} {item}."
        elif kind == 4:
            inicio = rng.randint(1, 20)
            paso = rng.randint(2, 11)
            seq = [inicio + k * paso for k in range(4)]
            sig = inicio + 4 * paso
            u = f"Que numero sigue en la serie {', '.join(map(str, seq))}, ...?"
            a_txt = f"La serie suma {paso} en cada paso ({seq[1]} - {seq[0]} = {paso}). El siguiente numero es {sig}."
        elif kind == 5:
            idx_d = rng.randint(0, 6)
            delta = rng.randint(2, 24)
            fut = days[(idx_d + delta) % 7]
            u = f"Si hoy es {days[idx_d]}, que dia sera dentro de {delta} dias?"
            a_txt = f"Como la semana tiene 7 dias, {delta} mod 7 = {delta % 7}. Avanzando desde {days[idx_d]} sera {fut}."
        else:
            p1, p2, p3 = rng.sample([n for n, _ in _TRAIN_CHARS], 3)
            u = f"{p1} es mas alto que {p2}, y {p2} es mas alto que {p3}. Quien es el mas bajo?"
            a_txt = f"El orden de mayor a menor altura es {p1}, {p2} y {p3}. Por lo tanto, {p3} es el mas bajo."

        rows.append({"user": u, "assistant": a_txt, "source": SOURCE_TAG})
    return rows


def generate_simple_python(count: int, seed: int) -> List[Dict[str, str]]:
    """Genera ejemplos sencillos y correctos de Python en espanol."""
    rng = random.Random(seed + 303)
    words = (
        "sol", "casa", "agua", "python", "libro", "nube", "arbol", "camino",
        "piedra", "rio", "viento", "flauta", "estrella", "ventana", "puente", "bosque",
    )
    rows: List[Dict[str, str]] = []

    for i in range(max(0, count)):
        kind = i % 8
        if kind == 0:
            x = rng.randint(2, 60)
            y = rng.randint(3, 65)
            u = f"Escribi una funcion en Python llamada sumar(a, b) y calcula cuanto devuelve sumar({x}, {y})."
            a_txt = (
                "```python\n"
                "def sumar(a, b):\n"
                "    return a + b\n"
                "```\n"
                f"Al llamar `sumar({x}, {y})` devuelve `{x + y}`."
            )
        elif kind == 1:
            n = rng.randint(2, 80)
            par_str = "True" if n % 2 == 0 else "False"
            u = f"Como escribo en Python una funcion es_par(n) y que devuelve para n={n}?"
            a_txt = (
                "```python\n"
                "def es_par(n):\n"
                "    return n % 2 == 0\n"
                "```\n"
                f"Para `n = {n}` devuelve `{par_str}`."
            )
        elif kind == 2:
            vals = [rng.randint(1, 35) for _ in range(4)]
            u = f"Escribi una funcion sumar_lista(nums) en Python y usala sobre {vals}."
            a_txt = (
                "```python\n"
                "def sumar_lista(nums):\n"
                "    total = 0\n"
                "    for n in nums:\n"
                "        total += n\n"
                "    return total\n"
                "```\n"
                f"Para `{vals}` la suma total es `{sum(vals)}`."
            )
        elif kind == 3:
            w = rng.choice(words)
            u = f"Como invierto la palabra '{w}' con slicing en Python?"
            a_txt = (
                "```python\n"
                "def invertir(texto):\n"
                "    return texto[::-1]\n"
                "```\n"
                f"Para `'{w}'` devuelve `'{w[::-1]}'`."
            )
        elif kind == 4:
            vals = [rng.randint(2, 48) for _ in range(4)]
            u = f"Escribi una funcion mayor(nums) en Python que devuelva el maximo de una lista como {vals}."
            a_txt = (
                "```python\n"
                "def mayor(nums):\n"
                "    mejor = nums[0]\n"
                "    for n in nums[1:]:\n"
                "        if n > mejor:\n"
                "            mejor = n\n"
                "    return mejor\n"
                "```\n"
                f"Sobre `{vals}` devuelve `{max(vals)}`."
            )
        elif kind == 5:
            limite = rng.randint(3, 8)
            salida = " ".join(str(k) for k in range(limite))
            u = f"Que imprime `for i in range({limite}): print(i)` en Python?"
            a_txt = (
                "```python\n"
                f"for i in range({limite}):\n"
                "    print(i)\n"
                "```\n"
                f"Imprime los numeros del `0` al `{limite - 1}` (uno por linea: {salida})."
            )
        elif kind == 6:
            w = rng.choice(words)
            vocales = sum(1 for ch in w.lower() if ch in "aeiou")
            u = f"Escribi una funcion contar_vocales(texto) en Python y probala con '{w}'."
            a_txt = (
                "```python\n"
                "def contar_vocales(texto):\n"
                "    return sum(1 for c in texto.lower() if c in \"aeiou\")\n"
                "```\n"
                f"En `'{w}'` hay `{vocales}` vocales."
            )
        else:
            base = rng.randint(3, 18)
            altura = rng.randint(2, 14)
            area = (base * altura) / 2.0
            u = f"Escribi una funcion area_triangulo(base, altura) en Python y calcula base={base}, altura={altura}."
            a_txt = (
                "```python\n"
                "def area_triangulo(base, altura):\n"
                "    return (base * altura) / 2\n"
                "```\n"
                f"Con `base={base}` y `altura={altura}` el area es `{area:g}`."
            )
        rows.append({"user": u, "assistant": a_txt, "source": SOURCE_TAG})
    return rows


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("26 - Generador local deterministico de curriculum estrecho en espanol.")
    parser.add_argument("--work_dir", default="/content/mi_llm_curriculum", help="Work_dir destino.")
    parser.add_argument("--stories", type=int, default=2000, help="Cantidad de micro-relatos train (default 2000).")
    parser.add_argument("--dialogues", type=int, default=600, help="Cantidad de micro-dialogos (default 600).")
    parser.add_argument("--logic_examples", type=int, default=400, help="Cantidad de ejercicios de aritmetica/logica (default 400).")
    parser.add_argument("--code_examples", type=int, default=600, help="Cantidad de ejemplos de Python simple (default 600).")
    parser.add_argument("--val_stories", type=int, default=200, help="Cantidad de micro-relatos held-out (default 200).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla deterministica (default 42).")
    parser.add_argument("--train_tokenizer", action="store_true", help="Ejecuta `millm_studio tokenizer` sobre el txt generado.")
    parser.add_argument("--vocab_size", type=int, default=2048, help="Vocabulario si se pasa --train_tokenizer (default 2048).")
    parser.add_argument("--min_frequency", type=int, default=2, help="Frecuencia minima BPE si se pasa --train_tokenizer (default 2).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("26 - Curriculum estrecho en espanol (TinyStories + Dialogo + Logica + Python)")
    common.check_repo(args.dry_run)

    for name in ("stories", "dialogues", "logic_examples", "code_examples", "val_stories"):
        if getattr(args, name) < 0:
            common.fail(f"--{name} debe ser >= 0.")
    if args.vocab_size < 264:
        common.fail("--vocab_size debe ser >= 264.")
    if args.min_frequency < 1:
        common.fail("--min_frequency debe ser >= 1.")

    work_dir = os.path.abspath(args.work_dir)
    data_dir = os.path.join(work_dir, "data")
    txt_path = os.path.join(data_dir, "curriculum_estrecho_es.txt")
    sft_path = os.path.join(data_dir, "curriculum_estrecho_sft.jsonl")
    val_path = os.path.join(data_dir, "curriculum_val_heldout.txt")
    tok_path = os.path.join(work_dir, "tokenizer.json")

    train_stories = generate_stories(args.stories, random.Random(args.seed), _TRAIN_CHARS, set())
    forbidden_for_val = set(train_stories)
    val_stories = generate_stories(args.val_stories, random.Random(args.seed + 99991), _VAL_CHARS, forbidden_for_val)

    dialogue_rows = generate_dialogues(args.dialogues, seed=args.seed)
    logic_rows = generate_arithmetic_logic(args.logic_examples, seed=args.seed)
    code_rows = generate_simple_python(args.code_examples, seed=args.seed)

    sft_rows: List[Dict[str, str]] = []
    sft_rows.extend(dialogue_rows)
    sft_rows.extend(logic_rows)
    sft_rows.extend(code_rows)
    random.Random(args.seed + 404).shuffle(sft_rows)

    pretrain_docs: List[str] = list(train_stories)
    for row in sft_rows:
        pretrain_docs.append(f"<|user|>\n{row['user']}\n<|assistant|>\n{row['assistant']}\n<|end|>")
    random.Random(args.seed + 505).shuffle(pretrain_docs)

    if not set(train_stories).isdisjoint(val_stories):
        common.fail("Error interno: se detecto fuga entre train y held-out.")

    txt_bytes = sum(len((doc + "\n<|eos|>\n").encode("utf-8")) for doc in pretrain_docs)
    val_bytes = sum(len((doc + "\n<|eos|>\n").encode("utf-8")) for doc in val_stories)

    print(
        f"Conteos deterministicos (seed={args.seed}):\n"
        f"  micro_relatos_train={len(train_stories):,} | dialogos={len(dialogue_rows):,} | "
        f"aritmetica_logica={len(logic_rows):,} | python_simple={len(code_rows):,}\n"
        f"  total_docs_pretrain={len(pretrain_docs):,} (~{txt_bytes / 1024.0:.1f} KB) | "
        f"total_pares_sft={len(sft_rows):,}\n"
        f"  held_out_val_stories={len(val_stories):,} (~{val_bytes / 1024.0:.1f} KB) | fuga=0%"
    )

    if args.dry_run:
        print(f"[dry-run] Escribiria {txt_path} ({len(pretrain_docs):,} docs)")
        print(f"[dry-run] Escribiria {sft_path} ({len(sft_rows):,} lineas)")
        print(f"[dry-run] Escribiria {val_path} ({len(val_stories):,} docs held-out)")
    else:
        os.makedirs(data_dir, exist_ok=True)
        tmp_txt = txt_path + ".tmp"
        with open(tmp_txt, "w", encoding="utf-8", newline="\n") as fh:
            for doc in pretrain_docs:
                fh.write(doc + "\n<|eos|>\n")
        os.replace(tmp_txt, txt_path)

        common.write_jsonl(sft_path, sft_rows, dry_run=False)

        tmp_val = val_path + ".tmp"
        with open(tmp_val, "w", encoding="utf-8", newline="\n") as fh:
            for doc in val_stories:
                fh.write(doc + "\n<|eos|>\n")
        os.replace(tmp_val, val_path)

        print(f"Archivos escritos en {data_dir}:")
        print(f"  - {txt_path} ({common.file_size_mb(txt_path):.2f} MB)")
        print(f"  - {sft_path} ({common.file_size_mb(sft_path):.2f} MB)")
        print(f"  - {val_path} ({common.file_size_mb(val_path):.2f} MB)")

    if args.train_tokenizer:
        common.run_millm(
            [
                "tokenizer",
                "--inputs", txt_path,
                "--output", tok_path,
                "--vocab_size", str(args.vocab_size),
                "--min_frequency", str(args.min_frequency),
            ],
            args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
