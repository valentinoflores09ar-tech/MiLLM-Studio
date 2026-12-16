"""Benchmark de evaluación para comparar checkpoints MiLLM-ES en español y código."""

import argparse
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

def default_local_dir() -> str:
    """Carpeta local de checkpoints; configurable con la variable MILLM_MODEL_DIR."""
    env = os.environ.get("MILLM_MODEL_DIR", "").strip()
    if env:
        return env
    return os.path.join(
        os.path.expanduser("~"),
        ".gemini",
        "antigravity",
        "scratch",
        "mi-llm-pro-53m",
    )


DEFAULT_LOCAL_DIR = default_local_dir()

DEFAULT_EVAL_PROMPTS: Tuple[str, ...] = (
    "Hola, ¿quién sos?",
    "Explicá qué es una variable en Python.",
    "Escribí una función sumar(a, b) en Python.",
    "¿Cuál es la diferencia entre una lista y una tupla en Python?",
    "Escribí una función es_par(n) en Python que devuelva True si n es par.",
    "Explicá en palabras simples qué es la recursividad con un ejemplo corto.",
    "Escribí un bucle for en Python que imprima los números del 1 al 5.",
    "¿Por qué el cielo se ve azul durante el día?",
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def _tokenize_for_metrics(text: str) -> List[str]:
    """Tokeniza palabras y signos de puntuación en minúsculas."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def distinct_ngram_ratio(text: str, n: int = 2) -> float:
    """Calcula la proporción de n-gramas únicos sobre el total de n-gramas."""
    if n < 1:
        raise ValueError(f"El tamaño de n-grama 'n' debe ser >= 1 (recibido: {n}).")
    tokens = _tokenize_for_metrics(text)
    if not tokens:
        return 0.0
    if len(tokens) < n:
        return 1.0
    total = len(tokens) - n + 1
    unique_ngrams = {tuple(tokens[i : i + n]) for i in range(total)}
    return len(unique_ngrams) / total


def repetition_penalty_health(text: str) -> Dict[str, Any]:
    """Evalúa diversidad léxica y repetición consecutiva máxima de un texto generado."""
    tokens = _tokenize_for_metrics(text)
    max_run = 0
    cur_run = 0
    prev: Optional[str] = None
    for tok in tokens:
        if tok == prev:
            cur_run += 1
        else:
            prev = tok
            cur_run = 1
        if cur_run > max_run:
            max_run = cur_run

    return {
        "word_count": len(tokens),
        "distinct_2": distinct_ngram_ratio(text, n=2),
        "max_consecutive_repeat": max_run,
    }


def _escape_md_cell(value: Any, max_len: Optional[int] = None) -> str:
    """Normaliza saltos de línea y escapa pipes '|' para tablas Markdown."""
    text = "" if value is None else str(value)
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()
    if max_len is not None and len(text) > max_len:
        text = text[: max(0, max_len - 3)].rstrip() + "..."
    return text.replace("|", "\\|")


def format_comparison_markdown(
    results: Sequence[Dict[str, Any]],
    max_sample_chars: int = 160,
) -> str:
    """Genera una tabla Markdown comparando checkpoints evaluados."""
    lines = [
        "| Checkpoint | tok/s | distinct_2 | max_repeat | Muestra |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in results:
        name = _escape_md_cell(row.get("name", "desconocido"))
        avg_tok_s = float(row.get("avg_tok_s", 0.0))
        distinct_2 = float(row.get("distinct_2", 0.0))
        max_repeat = int(row.get("max_repeat", row.get("max_consecutive_repeat", 0)))
        sample = _escape_md_cell(row.get("sample", ""), max_len=max_sample_chars)
        lines.append(
            f"| {name} | {avg_tok_s:.1f} | {distinct_2:.3f} | {max_repeat} | {sample} |"
        )
    return "\n".join(lines)


def _normalize_ckpt_list(ckpts: Union[Sequence[str], str]) -> List[str]:
    items = [ckpts] if isinstance(ckpts, str) else list(ckpts)
    parsed: List[str] = []
    for item in items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    if not parsed:
        raise ValueError("Se requiere al menos un checkpoint en 'ckpts'.")
    return parsed


def _checkpoint_display_names(ckpt_list: Sequence[str]) -> List[str]:
    basenames = [os.path.basename(c) if c != "auto" else "auto" for c in ckpt_list]
    if len(set(basenames)) == len(basenames):
        return basenames
    return list(ckpt_list)


def run_benchmark(
    model_dir: str,
    ckpts: Union[Sequence[str], str],
    mode: str = "colab",
    session: str = "millm-pro",
    remote_dir: str = "/content/mi_llm_pro",
    out_md: Optional[str] = None,
    prompts: Optional[Sequence[str]] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 160,
    repetition_penalty: float = 1.15,
    use_int8: bool = False,
) -> List[Dict[str, Any]]:
    """Evalúa uno o más checkpoints sobre prompts estándar y opcionalmente exporta Markdown."""
    if mode not in ("colab", "local"):
        raise ValueError(f"Modo no soportado: {mode!r}. Usa 'colab' o 'local'.")

    ckpt_list = _normalize_ckpt_list(ckpts)
    display_names = _checkpoint_display_names(ckpt_list)
    eval_prompts = tuple(prompts) if prompts is not None else DEFAULT_EVAL_PROMPTS
    if not eval_prompts:
        raise ValueError("La lista de prompts de evaluación no puede estar vacía.")

    # Importación diferida para mantener el módulo usable sin torch ni dependencias pesadas.
    from .chat_cli import (
        ChatSettings,
        ColabChatBackend,
        LocalChatBackend,
        format_conversation_prompt,
    )

    settings = ChatSettings(
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        history_turns=0,
    )

    results: List[Dict[str, Any]] = []
    for ckpt, label in zip(ckpt_list, display_names):
        if mode == "colab":
            backend = ColabChatBackend(session=session, remote_dir=remote_dir, ckpt_name=ckpt)
        else:
            backend = LocalChatBackend(model_dir=model_dir, ckpt_name=ckpt, use_int8=use_int8)

        total_tokens = 0
        total_sec = 0.0
        distinct_scores: List[float] = []
        max_repeat = 0
        sample = ""

        for idx, user_prompt in enumerate(eval_prompts):
            formatted = format_conversation_prompt([], user_prompt, max_turns=0)
            reply_txt, n_toks, dt = backend.reply(formatted, settings)
            health = repetition_penalty_health(reply_txt)

            total_tokens += int(n_toks)
            total_sec += max(1e-6, float(dt))
            distinct_scores.append(float(health["distinct_2"]))
            max_repeat = max(max_repeat, int(health["max_consecutive_repeat"]))
            if idx == 0 or (not sample and reply_txt.strip()):
                sample = reply_txt.strip()

        avg_tok_s = total_tokens / max(1e-6, total_sec)
        avg_distinct_2 = sum(distinct_scores) / len(distinct_scores)
        results.append(
            {
                "name": label,
                "ckpt": ckpt,
                "avg_tok_s": round(avg_tok_s, 2),
                "distinct_2": round(avg_distinct_2, 4),
                "max_repeat": max_repeat,
                "sample": sample,
                "prompts_evaluated": len(eval_prompts),
                "total_tokens": total_tokens,
            }
        )

    if out_md:
        md_content = format_comparison_markdown(results) + "\n"
        parent = os.path.dirname(os.path.abspath(out_md))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md_content)

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada CLI para ejecutar el benchmark de checkpoints."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Benchmark comparativo de checkpoints MiLLM-ES.")
    parser.add_argument("--mode", choices=["colab", "local"], default="colab")
    parser.add_argument("--session", default="millm-pro")
    parser.add_argument("--remote_dir", default="/content/mi_llm_pro")
    parser.add_argument("--model_dir", default=default_local_dir())
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=["auto"],
        help="Checkpoints a evaluar (nombres en out/ o rutas completas).",
    )
    parser.add_argument("--out_md", "--out-md", dest="out_md", default=None, help="Archivo Markdown de salida.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--int8", action="store_true", help="Cuantización dinámica int8 en CPU local.")
    parser.add_argument("--prompts", nargs="+", default=None, help="Prompts personalizados opcionales.")
    args, _ = parser.parse_known_args(argv)

    results = run_benchmark(
        model_dir=args.model_dir,
        ckpts=args.ckpts,
        mode=args.mode,
        session=args.session,
        remote_dir=args.remote_dir,
        out_md=args.out_md,
        prompts=args.prompts,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        use_int8=args.int8,
    )
    print(format_comparison_markdown(results))
    if args.out_md:
        print(f"\n>>> Reporte guardado en: {os.path.abspath(args.out_md)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
