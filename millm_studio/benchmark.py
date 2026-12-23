"""Benchmark de evaluación para comparar checkpoints MiLLM-ES en español y código."""

import argparse
import json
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
    has_quality = any(
        ("val_bpb" in row and row["val_bpb"] is not None)
        or ("rubric_pass_rate" in row and row["rubric_pass_rate"] is not None)
        for row in results
    )
    if not has_quality:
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

    lines = [
        "| Checkpoint | tok/s | distinct_2 | max_repeat | val_bpb | val_ppl | rúbrica | código | Muestra |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in results:
        name = _escape_md_cell(row.get("name", "desconocido"))
        avg_tok_s = float(row.get("avg_tok_s", 0.0))
        distinct_2 = float(row.get("distinct_2", 0.0))
        max_repeat = int(row.get("max_repeat", row.get("max_consecutive_repeat", 0)))
        val_bpb_str = f"{float(row['val_bpb']):.4f}" if row.get("val_bpb") is not None else "-"
        val_ppl_str = f"{float(row['val_ppl']):.2f}" if row.get("val_ppl") is not None else "-"
        if row.get("rubric_total"):
            rubric_str = f"{int(row.get('rubric_passed', 0))}/{int(row['rubric_total'])}"
        else:
            rubric_str = "-"
        if row.get("code_total"):
            code_str = f"{int(row.get('code_passed', 0))}/{int(row['code_total'])}"
        else:
            code_str = "-"
        sample = _escape_md_cell(row.get("sample", ""), max_len=max_sample_chars)
        lines.append(
            f"| {name} | {avg_tok_s:.1f} | {distinct_2:.3f} | {max_repeat} | "
            f"{val_bpb_str} | {val_ppl_str} | {rubric_str} | {code_str} | {sample} |"
        )
    return "\n".join(lines)


def default_golden_prompts_path() -> str:
    """Devuelve la ruta por defecto a eval/golden_prompts.json."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo_root, "eval", "golden_prompts.json")


def load_golden_prompts(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Carga y valida el conjunto versionado de prompts con rúbrica."""
    target = os.fspath(path) if path else default_golden_prompts_path()
    if not os.path.isfile(target):
        raise FileNotFoundError(f"No se encontró el archivo de prompts golden en '{target}'.")
    with open(target, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError(f"'{target}' debe ser una lista JSON no vacía.")
    valid_types = ("keywords", "python_tests", "regex_answer")
    seen_ids = set()
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Entrada #{idx} inválida en '{target}': debe ser objeto.")
        for key in ("id", "category", "prompt", "check_type", "criteria"):
            if key not in item:
                raise ValueError(f"Falta clave '{key}' en prompt golden #{idx} ('{target}').")
        if item["id"] in seen_ids:
            raise ValueError(f"id duplicado en '{target}': {item['id']!r}.")
        seen_ids.add(item["id"])
        if item["check_type"] not in valid_types:
            raise ValueError(
                f"check_type no soportado en '{item['id']}': {item['check_type']!r}."
            )
        if not isinstance(item["criteria"], dict):
            raise ValueError(f"'criteria' debe ser objeto en '{item['id']}'.")
    return data


def score_rubric_response(
    item: Dict[str, Any],
    reply: str,
    verifier_timeout: float = 5.0,
) -> Dict[str, Any]:
    """Evalúa objetivamente una respuesta frente a la rúbrica de golden_prompts."""
    from .reasoning import split_reasoning

    check_type = str(item["check_type"])
    criteria = dict(item.get("criteria") or {})
    raw_text = str(reply or "")
    thinking, answer = split_reasoning(raw_text)
    eval_text = (answer or raw_text).strip()
    health = repetition_penalty_health(eval_text)
    max_repeat_limit = int(criteria.get("max_repeat", 3))
    repeat_fail = bool(health["max_consecutive_repeat"] > max_repeat_limit)

    if check_type == "python_tests":
        from .train_grpo import verify_python_solution

        tests = tuple(str(t) for t in (criteria.get("tests") or ()))
        threshold = float(criteria.get("pass_threshold", 1.0))
        reward, passed_cnt, total_cnt, reason = verify_python_solution(
            eval_text or raw_text, tests, timeout_s=verifier_timeout
        )
        ok = bool(total_cnt > 0 and reward >= threshold and not repeat_fail)
        if repeat_fail and reason == "ok":
            reason = f"repeticion>{max_repeat_limit}"
        return {
            "passed": ok,
            "score": float(reward if not repeat_fail else min(reward, 0.25)),
            "reason": reason,
            "tests_passed": int(passed_cnt),
            "tests_total": int(total_cnt),
            "has_think": bool(thinking),
            "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
        }

    if not eval_text:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "respuesta_vacia",
            "has_think": bool(thinking),
            "max_consecutive_repeat": 0,
        }

    if check_type == "regex_answer":
        pattern = str(criteria.get("pattern") or "")
        if not pattern:
            raise ValueError(f"Falta 'criteria.pattern' en '{item.get('id', '?')}'.")
        if criteria.get("require_think") and not thinking:
            return {
                "passed": False,
                "score": 0.0,
                "reason": "sin_bloque_think",
                "has_think": False,
                "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
            }
        matched = re.search(pattern, eval_text, flags=re.IGNORECASE) is not None
        ok = bool(matched and not repeat_fail)
        reason = "ok" if ok else (f"repeticion>{max_repeat_limit}" if repeat_fail else "regex_no_coincide")
        return {
            "passed": ok,
            "score": 1.0 if ok else (0.2 if matched else 0.0),
            "reason": reason,
            "has_think": bool(thinking),
            "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
        }

    if check_type == "keywords":
        lower_txt = eval_text.lower()
        min_words = int(criteria.get("min_words", 1))
        forbidden = [str(w).lower() for w in (criteria.get("forbidden") or [])]
        for bad in forbidden:
            if bad and bad in lower_txt:
                return {
                    "passed": False,
                    "score": 0.0,
                    "reason": f"prohibida:{bad}",
                    "has_think": bool(thinking),
                    "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
                }
        if health["word_count"] < min_words:
            return {
                "passed": False,
                "score": 0.0,
                "reason": f"muy_corta:{health['word_count']}<{min_words}",
                "has_think": bool(thinking),
                "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
            }
        if repeat_fail:
            return {
                "passed": False,
                "score": 0.0,
                "reason": f"repeticion>{max_repeat_limit}",
                "has_think": bool(thinking),
                "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
            }

        checks_total = 0
        checks_ok = 0
        for req in criteria.get("all_of") or []:
            checks_total += 1
            if str(req).lower() in lower_txt:
                checks_ok += 1
        for group in criteria.get("any_groups") or []:
            checks_total += 1
            if any(str(cand).lower() in lower_txt for cand in group):
                checks_ok += 1
        any_of = [str(w).lower() for w in (criteria.get("any_of") or [])]
        if any_of:
            min_any = max(1, int(criteria.get("min_any", 1)))
            hits = sum(1 for w in any_of if w in lower_txt)
            checks_total += 1
            if hits >= min_any:
                checks_ok += 1

        score = (checks_ok / checks_total) if checks_total > 0 else 1.0
        ok = checks_ok == checks_total
        reason = "ok" if ok else f"keywords:{checks_ok}/{checks_total}"
        return {
            "passed": ok,
            "score": round(float(score), 4),
            "reason": reason,
            "has_think": bool(thinking),
            "max_consecutive_repeat": int(health["max_consecutive_repeat"]),
        }

    raise ValueError(f"check_type no soportado: {check_type!r}.")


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


def _tokenize_val_text_file(val_text_path: str, tok: Any) -> List[int]:
    """Tokeniza un archivo held-out (<|eos|> o texto plano) devolviendo token IDs."""
    text_path = os.fspath(val_text_path)
    if not os.path.isfile(text_path):
        raise FileNotFoundError(f"No se encontró val_text en '{text_path}'.")
    eos_id = tok.token_to_id("<|eos|>")
    ids: List[int] = []
    cur: List[str] = []
    with open(text_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line == "<|eos|>\n":
                doc = "".join(cur).strip()
                cur = []
                if doc:
                    ids.extend(tok.encode(doc).ids)
                    if eos_id is not None:
                        ids.append(int(eos_id))
            else:
                cur.append(line)
    tail = "".join(cur).strip()
    if tail:
        ids.extend(tok.encode(tail).ids)
        if eos_id is not None:
            ids.append(int(eos_id))
    return ids


def _evaluate_backend_val_bpb(
    backend: Any,
    model_dir: str,
    val_bin: Optional[str],
    val_meta: Optional[str],
    val_text: Optional[str],
    val_seq_len: int,
    val_max_blocks: int,
) -> Optional[Dict[str, Any]]:
    """Calcula val_loss, val_ppl y val_bpb sobre val_bin o val_text usando backend local/numpy."""
    if not val_bin and not val_text:
        return None
    import numpy as np
    from .metrics import evaluate_val_numpy, evaluate_val_torch, load_val_meta

    tok = getattr(backend, "tok", None)
    if tok is None and os.path.isfile(os.path.join(model_dir, "tokenizer.json")):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    bpt = None
    if val_meta and os.path.isfile(val_meta):
        bpt = load_val_meta(val_meta).get("bytes_per_token")

    if val_text:
        if tok is None:
            raise FileNotFoundError(
                f"Se requiere tokenizer.json en '{model_dir}' para tokenizar --val_text."
            )
        token_ids: Any = _tokenize_val_text_file(val_text, tok)
    else:
        assert val_bin is not None
        if not os.path.isfile(val_bin):
            raise FileNotFoundError(f"No se encontró val_bin en '{val_bin}'.")
        token_ids = np.memmap(val_bin, dtype=np.uint16, mode="r")

    target_backend = getattr(backend, "_numpy_fallback", None) or backend
    model_obj = getattr(target_backend, "model", None)
    if model_obj is None:
        raise ValueError("El backend seleccionado no expone un modelo local para calcular val_bpb.")

    if hasattr(model_obj, "forward_all_logits"):
        return evaluate_val_numpy(
            model_obj,
            token_ids,
            seq_len=val_seq_len,
            max_blocks=val_max_blocks,
            tok=tok,
            bytes_per_token=bpt,
        )

    import torch

    device = str(getattr(target_backend, "device", "cpu"))
    return evaluate_val_torch(
        model_obj,
        token_ids,
        seq_len=val_seq_len,
        device=device,
        amp_dtype=torch.float32,
        max_blocks=val_max_blocks,
        tok=tok,
        bytes_per_token=bpt,
    )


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
    golden: bool = False,
    rubric_file: Optional[str] = None,
    val_bin: Optional[str] = None,
    val_meta: Optional[str] = None,
    val_text: Optional[str] = None,
    val_seq_len: int = 512,
    val_max_blocks: int = 32,
    out_json: Optional[str] = None,
    verifier_timeout: float = 5.0,
) -> List[Dict[str, Any]]:
    """Evalúa uno o más checkpoints con rúbrica opcional, val_bpb y reporte Markdown/JSON."""
    if mode not in ("colab", "local", "numpy"):
        raise ValueError(f"Modo no soportado: {mode!r}. Usa 'colab', 'local' o 'numpy'.")

    ckpt_list = _normalize_ckpt_list(ckpts)
    display_names = _checkpoint_display_names(ckpt_list)

    rubric_items: Optional[List[Dict[str, Any]]] = None
    if golden or rubric_file:
        rubric_items = load_golden_prompts(rubric_file)
        eval_prompts = tuple(item["prompt"] for item in rubric_items)
    else:
        eval_prompts = tuple(prompts) if prompts is not None else DEFAULT_EVAL_PROMPTS
        if not eval_prompts:
            raise ValueError("La lista de prompts de evaluación no puede estar vacía.")

    # Importación diferida para mantener el módulo usable sin torch ni dependencias pesadas.
    from .chat_cli import (
        ChatSettings,
        ColabChatBackend,
        LocalChatBackend,
        NumPyChatBackend,
        format_conversation_prompt,
    )

    base_settings = ChatSettings(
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
        elif mode == "numpy":
            backend = NumPyChatBackend(model_dir=model_dir, ckpt_name=ckpt, use_int8=use_int8)
        else:
            backend = LocalChatBackend(model_dir=model_dir, ckpt_name=ckpt, use_int8=use_int8)

        total_tokens = 0
        total_sec = 0.0
        distinct_scores: List[float] = []
        max_repeat = 0
        sample = ""
        rubric_details: List[Dict[str, Any]] = []

        for idx, user_prompt in enumerate(eval_prompts):
            item_settings = base_settings
            if rubric_items is not None:
                item = rubric_items[idx]
                item_max = min(int(max_new_tokens), int(item.get("max_new_tokens", max_new_tokens)))
                if item_max != base_settings.max_new_tokens:
                    item_settings = ChatSettings(
                        temperature=temperature,
                        top_p=top_p,
                        max_new_tokens=max(1, item_max),
                        repetition_penalty=repetition_penalty,
                        history_turns=0,
                    )
            formatted = format_conversation_prompt([], user_prompt, max_turns=0)
            reply_txt, n_toks, dt = backend.reply(formatted, item_settings)
            health = repetition_penalty_health(reply_txt)

            total_tokens += int(n_toks)
            total_sec += max(1e-6, float(dt))
            distinct_scores.append(float(health["distinct_2"]))
            max_repeat = max(max_repeat, int(health["max_consecutive_repeat"]))
            if idx == 0 or (not sample and reply_txt.strip()):
                sample = reply_txt.strip()

            if rubric_items is not None:
                item = rubric_items[idx]
                scored = score_rubric_response(item, reply_txt, verifier_timeout=verifier_timeout)
                rubric_details.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "check_type": item["check_type"],
                        "prompt": user_prompt,
                        "reply": reply_txt,
                        **scored,
                    }
                )

        avg_tok_s = total_tokens / max(1e-6, total_sec)
        avg_distinct_2 = sum(distinct_scores) / len(distinct_scores)
        row: Dict[str, Any] = {
            "name": label,
            "ckpt": ckpt,
            "avg_tok_s": round(avg_tok_s, 2),
            "distinct_2": round(avg_distinct_2, 4),
            "max_repeat": max_repeat,
            "sample": sample,
            "prompts_evaluated": len(eval_prompts),
            "total_tokens": total_tokens,
        }

        if rubric_items is not None:
            passed_cnt = sum(1 for d in rubric_details if d["passed"])
            mean_score = sum(float(d["score"]) for d in rubric_details) / max(1, len(rubric_details))
            code_items = [d for d in rubric_details if d["check_type"] == "python_tests"]
            code_passed = sum(1 for d in code_items if d["passed"])
            row.update(
                {
                    "rubric_passed": passed_cnt,
                    "rubric_total": len(rubric_details),
                    "rubric_pass_rate": round(passed_cnt / max(1, len(rubric_details)), 4),
                    "rubric_mean_score": round(mean_score, 4),
                    "code_passed": code_passed,
                    "code_total": len(code_items),
                    "code_pass_rate": round(code_passed / len(code_items), 4) if code_items else None,
                    "rubric_details": rubric_details,
                }
            )

        val_metrics = _evaluate_backend_val_bpb(
            backend=backend,
            model_dir=model_dir,
            val_bin=val_bin,
            val_meta=val_meta,
            val_text=val_text,
            val_seq_len=val_seq_len,
            val_max_blocks=val_max_blocks,
        )
        if val_metrics is not None:
            row.update(val_metrics)

        results.append(row)

    if out_md:
        md_content = format_comparison_markdown(results) + "\n"
        parent = os.path.dirname(os.path.abspath(out_md))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md_content)

    if out_json:
        parent_j = os.path.dirname(os.path.abspath(out_json))
        if parent_j:
            os.makedirs(parent_j, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fj:
            json.dump({"results": results}, fj, ensure_ascii=False, indent=2)

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada CLI para ejecutar el benchmark de checkpoints."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Benchmark comparativo de checkpoints MiLLM-ES.")
    parser.add_argument("--mode", choices=["colab", "local", "numpy"], default="colab")
    parser.add_argument("--session", default="millm-pro")
    parser.add_argument("--remote_dir", default="/content/mi_llm_pro")
    parser.add_argument("--model_dir", default=default_local_dir())
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=["auto"],
        help="Checkpoints a evaluar (nombres en model_dir/.pt/.safetensors o 'auto').",
    )
    parser.add_argument("--out_md", "--out-md", dest="out_md", default=None, help="Archivo Markdown de salida.")
    parser.add_argument("--out_json", "--out-json", dest="out_json", default=None, help="Reporte JSON completo.")
    parser.add_argument(
        "--golden",
        action="store_true",
        help="Evalúa los prompts fijos versionados en eval/golden_prompts.json con rúbrica y pass@1.",
    )
    parser.add_argument("--rubric_file", default=None, help="JSON alternativo de prompts con rúbrica.")
    parser.add_argument("--val_bin", default=None, help="Split held-out val_tokens.bin para medir val_bpb/val_ppl.")
    parser.add_argument("--val_meta", default=None, help="Archivo val_meta.json opcional asociado a --val_bin.")
    parser.add_argument("--val_text", default=None, help="Archivo held-out val_heldout.txt para comparar vocabs.")
    parser.add_argument("--val_seq_len", type=int, default=512)
    parser.add_argument("--val_max_blocks", type=int, default=32)
    parser.add_argument("--verifier_timeout", type=float, default=5.0)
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
        golden=args.golden,
        rubric_file=args.rubric_file,
        val_bin=args.val_bin,
        val_meta=args.val_meta,
        val_text=args.val_text,
        val_seq_len=args.val_seq_len,
        val_max_blocks=args.val_max_blocks,
        out_json=args.out_json,
        verifier_timeout=args.verifier_timeout,
    )
    print(format_comparison_markdown(results))
    if args.out_md:
        print(f"\n>>> Reporte Markdown guardado en: {os.path.abspath(args.out_md)}")
    if args.out_json:
        print(f">>> Reporte JSON guardado en: {os.path.abspath(args.out_json)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
