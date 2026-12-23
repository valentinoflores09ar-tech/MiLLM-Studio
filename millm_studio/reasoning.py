"""Soporte de razonamiento visible (<think>...</think>) e inspector de probabilidades por token."""

import ctypes
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_CLOSED_TAG_RE = re.compile(
    r"<(?:think|razonar)>\s*(.*?)\s*</(?:think|razonar)>",
    re.DOTALL | re.IGNORECASE,
)
_OPEN_TAG_RE = re.compile(r"<(?:think|razonar)>", re.IGNORECASE)


def split_reasoning(text: str) -> Tuple[str, str]:
    """Separa bloques <think>...</think> o <razonar>...</razonar> de la respuesta final."""
    if not text:
        return "", ""

    thoughts: List[str] = []
    pos = 0
    outside: List[str] = []

    for match in _CLOSED_TAG_RE.finditer(text):
        outside.append(text[pos : match.start()])
        inner = match.group(1).strip()
        if inner:
            thoughts.append(inner)
        pos = match.end()

    tail = text[pos:]
    open_match = _OPEN_TAG_RE.search(tail)
    if open_match:
        outside.append(tail[: open_match.start()])
        unclosed = tail[open_match.end() :].strip()
        if unclosed:
            thoughts.append(unclosed)
    else:
        outside.append(tail)

    thinking = "\n\n".join(thoughts).strip()
    answer = "".join(outside).strip()
    return thinking, answer


def _supports_ansi() -> bool:
    """Detecta si stdout soporta escapes ANSI (habilita VT en Windows cuando aplica)."""
    if os.environ.get("NO_COLOR"):
        return False

    isatty_fn = getattr(sys.stdout, "isatty", None)
    if not callable(isatty_fn) or not isatty_fn():
        return False

    if os.name == "nt":
        enable_vt = 0x0004
        std_output_handle = -11
        try:
            windll = getattr(ctypes, "windll", None)
            kernel32 = getattr(windll, "kernel32", None)
            if kernel32 is not None:
                handle = kernel32.GetStdHandle(std_output_handle)
                if handle not in (None, 0, -1, 0xFFFFFFFFFFFFFFFF):
                    mode = ctypes.c_uint32(0)
                    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                        if mode.value & enable_vt:
                            return True
                        if kernel32.SetConsoleMode(handle, mode.value | enable_vt):
                            return True
        except Exception:
            pass
        return bool(os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"))

    return os.environ.get("TERM", "") != "dumb"


def format_reasoning_display(
    thinking: str,
    answer: str,
    show_thinking: bool = True,
    use_ansi: Optional[bool] = None,
) -> str:
    """Formatea el bloque de pensamiento opcional junto con la respuesta final."""
    clean_think = thinking.strip()
    clean_answer = answer.strip()

    if not show_thinking or not clean_think:
        return clean_answer

    if use_ansi is None:
        use_ansi = _supports_ansi()

    dim_cyan = "\033[2;36m" if use_ansi else ""
    reset = "\033[0m" if use_ansi else ""
    lines = clean_think.splitlines()
    framed = "\n".join(f"  | {line}" for line in lines)
    block = (
        f"{dim_cyan}[ Pensamiento / Razonamiento ]\n"
        f"{framed}\n"
        f"[ Fin del razonamiento ]{reset}"
    )
    if not clean_answer:
        return block
    return f"{block}\n{clean_answer}"


def _fmt_tok(token_repr: Any) -> str:
    s = str(token_repr).replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return repr(s)


def format_token_trace(trace: Sequence[Dict[str, Any]], max_steps: int = 24) -> str:
    """Formatea las probabilidades de los tokens elegidos y sus top-k alternativas."""
    if not trace:
        return "[Debug tokens] Sin traza disponible."

    total = len(trace)
    shown = trace[:max(1, max_steps)]
    out_lines = [f"[ Debug de probabilidades por token (mostrando {len(shown)}/{total} pasos) ]"]
    for idx, step in enumerate(shown, 1):
        chosen = _fmt_tok(step.get("token", step.get("token_id", "?")))
        prob = float(step.get("prob", 0.0)) * 100.0
        top_k = step.get("top_k", ())
        alts = ", ".join(
            f"{_fmt_tok(tok)} ({float(p) * 100.0:.1f}%)" for tok, p in top_k
        )
        out_lines.append(f"  #{idx:02d} elegido={chosen} [{prob:5.1f}%] | top-3: {alts}")

    if total > len(shown):
        out_lines.append(f"  ... (+{total - len(shown)} pasos adicionales omitidos; total {total} tokens)")
    return "\n".join(out_lines)


def reasoning_format_reward(raw_text: str) -> float:
    """Premia salidas con bloque <think>...</think> cerrado no vacío y respuesta posterior."""
    if not raw_text:
        return 0.0
    closed = _CLOSED_TAG_RE.search(raw_text)
    if closed:
        if not closed.group(1).strip():
            return 0.0
        _, answer = split_reasoning(raw_text)
        return 0.15 if answer else 0.05
    thinking, _ = split_reasoning(raw_text)
    if _OPEN_TAG_RE.search(raw_text) and thinking:
        return 0.05
    return 0.0


_HANDCRAFTED_REASONING: Tuple[Tuple[str, str, str], ...] = (
    (
        "Hola, ¿quién sos?",
        "El usuario pregunta mi identidad. Debo responder en español claro presentándome como MiLLM-ES-Pro, entrenado desde cero sin usar Qwen.",
        "¡Hola! Soy MiLLM-ES-Pro, un modelo de lenguaje entrenado 100 % desde cero en PyTorch para hablar español y programar en Python. No soy Qwen ni uso pesos externos.",
    ),
    (
        "Explicá qué es una variable en Python.",
        "1. Definir el concepto en términos sencillos.\n2. Mostrar un ejemplo corto y válido en Python.",
        "Una variable en Python es un nombre simbólico que apunta a un valor guardado en memoria.\n\n```python\nnombre = \"Ana\"\nedad = 18\nprint(nombre, edad)\n```",
    ),
    (
        "¿Cuál es la diferencia entre una lista y una tupla en Python?",
        "Comparar mutabilidad, sintaxis ([] vs ()) y un caso de uso breve.",
        "Una **lista** (`[1, 2, 3]`) es mutable y permite agregar o quitar elementos; una **tupla** (`(1, 2, 3)`) es inmutable después de crearse y conviene para datos fijos.",
    ),
    (
        "Explicá en palabras simples qué es la recursividad con un ejemplo corto.",
        "1. Explicar que una función se llama a sí misma con un problema más chico.\n2. Recordar que necesita un caso base.\n3. Incluir un ejemplo mínimo.",
        "La recursividad ocurre cuando una función se llama a sí misma hasta alcanzar un caso base que detiene las llamadas:\n\n```python\ndef cuenta(n):\n    if n <= 0:\n        return\n    print(n)\n    cuenta(n - 1)\n```",
    ),
    (
        "¿Por qué el cielo se ve azul durante el día?",
        "Explicar la dispersión de Rayleigh: la luz azul tiene menor longitud de onda y se dispersa más en la atmósfera.",
        "Porque la luz blanca del Sol contiene todos los colores, y las moléculas del aire dispersan mucho más la luz azul (longitud de onda más corta) hacia todas las direcciones.",
    ),
    (
        "Si tengo 3 cajas con 4 manzanas cada una y regalo 5, ¿cuántas me quedan?",
        "1. Calcular el total inicial: 3 * 4 = 12 manzanas.\n2. Restar las 5 regaladas: 12 - 5 = 7 manzanas.",
        "Te quedan **7 manzanas** (`3 × 4 = 12`, y `12 - 5 = 7`).",
    ),
    (
        "¿Cuál es el bug en este código: `for i in range(5) print(i)`?",
        "Revisar la sintaxis de `for` en Python: falta los dos puntos `:` al final de la cabecera del bucle.",
        "Falta los dos puntos (`:`) después de `range(5)`. Debe escribirse:\n\n```python\nfor i in range(5):\n    print(i)\n```",
    ),
)


def build_reasoning_dataset(
    out_jsonl: str,
    repeat_handcrafted: int = 2,
    repeat_tasks: int = 3,
) -> int:
    """Genera ejemplos JSONL con formato <think>...</think> usando solo TRAIN_TASKS y Q&A curados."""
    from .grpo_tasks import TRAIN_TASKS

    task_repeat = max(1, int(repeat_tasks))
    parent = os.path.dirname(os.path.abspath(out_jsonl))
    if parent:
        os.makedirs(parent, exist_ok=True)

    rows: List[Dict[str, str]] = []
    for task in TRAIN_TASKS:
        think = (
            f"Tarea: {task.name} (nivel {task.difficulty}).\n"
            f"1. Leer los requisitos del enunciado y conservar exactamente el nombre de la función.\n"
            f"2. Considerar casos borde como entradas vacías, ceros o negativos.\n"
            f"3. Escribir una implementación limpia en Python usando solo librería estándar."
        )
        assistant = f"<think>\n{think}\n</think>\n```python\n{task.reference_solution}\n```"
        for _ in range(task_repeat):
            rows.append({"user": task.prompt, "assistant": assistant, "source": "reasoning-train-task"})

    for _ in range(max(1, repeat_handcrafted)):
        for user_q, think, ans in _HANDCRAFTED_REASONING:
            rows.append(
                {
                    "user": user_q,
                    "assistant": f"<think>\n{think}\n</think>\n{ans}",
                    "source": "reasoning-handcrafted-es",
                }
            )

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
