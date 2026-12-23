"""Fase 6b - Datasets propios curados ES + codigo retroalimentados.

Ingesta tolerante de las fuentes propias (Arena DPO, SFT curado, DPO de la
receta 33, mensajes de las recetas 22/26 y correcciones futuras de chat),
curaduria con prioridad humana > Arena > export SFT > plantilla y reutilizacion
de la deduplicacion y el filtro de naturalidad de ``data_factory``.

Salidas (deterministas, escritura atomica):
    ``sft_propio_es.jsonl``  ``dpo_propio_es.jsonl``
    ``code_propio_es.jsonl`` ``feedback_report.json``

El reporte solo contiene conteos y motivos: nunca copia texto de los pares.
"""

import argparse
import ast
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import data_factory as factory
from .data_factory import (
    check_naturality_es,
    compute_anchor_frequencies,
    deduplicate_records,
    default_seed_rows,
    normalize_for_dedup,
    stable_id,
)
from .data_pipeline import extract_chat_pairs_from_messages

DEFAULT_SEED = 42
OUTPUT_SFT = "sft_propio_es.jsonl"
OUTPUT_DPO = "dpo_propio_es.jsonl"
OUTPUT_CODE = "code_propio_es.jsonl"
OUTPUT_REPORT = "feedback_report.json"

SOURCE_LABELS = ("arena_dpo", "sft_curado", "dpo", "messages", "correcciones")
# Prioridad para el representante de dedup SFT:
# correccion humana (0) > voto Arena (1) > export SFT/DPO/mensajes (2) > plantilla/semilla (3).
PRIORITY_CORRECTION = 0
PRIORITY_ARENA = 1
PRIORITY_EXPORT = 2
PRIORITY_SEED = 3

_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)


def _bump(counter: Dict[str, int], reason: str) -> None:
    counter[reason] = counter.get(reason, 0) + 1


def _as_text(value: Any) -> str:
    return str("" if value is None else value).strip()


def _field_text(row: Dict[str, Any], key: str) -> Tuple[str, Optional[str]]:
    """Devuelve ``(texto_limpio, motivo)`` para un campo de texto obligatorio."""
    if key not in row:
        return "", "formato_invalido"
    value = row.get(key)
    if not isinstance(value, str):
        return "", "formato_invalido"
    text = value.strip()
    if not text:
        return "", "vacio"
    return text, None


def _meta_text(row: Dict[str, Any], key: str) -> str:
    value = row.get(key)
    return value.strip() if isinstance(value, str) else ""


def _source_value(row: Dict[str, Any], fallback: str) -> str:
    raw = row.get("source")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return fallback


def _new_stats() -> Dict[str, Any]:
    return {
        "rows_in": 0,
        "ok": 0,
        "dpo_ok": 0,
        "sft_ok": 0,
        "rejected": {},
    }


def _read_jsonl(path: str) -> Tuple[List[Tuple[Optional[Dict[str, Any]], Optional[str]]], int]:
    """Lee un JSONL sin abortar por filas malformadas (motivo por fila)."""
    if not os.path.isfile(path):
        raise ValueError(f"No existe el archivo de entrada: {path}")
    rows: List[Tuple[Optional[Dict[str, Any]], Optional[str]]] = []
    count = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            count += 1
            try:
                obj = json.loads(stripped)
            except (ValueError, TypeError):
                rows.append((None, "json_invalido"))
                continue
            if not isinstance(obj, dict):
                rows.append((None, "formato_invalido"))
                continue
            rows.append((obj, None))
    return rows, count


def _as_path_list(value: Any) -> List[str]:
    """Normaliza una ruta unica o una secuencia de rutas a una lista de strings."""
    if not value:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [os.fspath(value)]
    out: List[str] = []
    for item in value:
        if item:
            out.append(os.fspath(item))
    return out


def _extract_python_blocks(response: str) -> Tuple[List[str], bool]:
    """Devuelve (bloques_python, todos_parsean). Ignora fences de otros lenguajes."""
    blocks: List[str] = []
    all_parse = True
    for match in _ANY_FENCE_RE.finditer(response):
        lang = match.group(1).strip().lower()
        if lang not in ("python", "py"):
            continue
        code = match.group(2)
        blocks.append(code)
        try:
            ast.parse(code)
        except SyntaxError:
            all_parse = False
    return blocks, all_parse


def has_valid_python_block(response: str) -> bool:
    """True si hay al menos un bloque ```python y todos parsean con ``ast.parse``."""
    blocks, all_parse = _extract_python_blocks(str(response))
    return bool(blocks) and all_parse


def _sft_candidate(
    user: str,
    assistant: str,
    source: str,
    priority: int,
    origin: str,
    channel: str,
    row_idx: int = 0,
) -> Dict[str, Any]:
    return {
        "user": user,
        "assistant": assistant,
        "source": source,
        "priority": priority,
        "origin": origin,
        "channel": channel,
        "_row_idx": row_idx,
    }


def _dpo_candidate(
    prompt: str,
    chosen: str,
    rejected: str,
    source: str,
    priority: int,
    origin: str,
    winner_model: str = "",
    loser_model: str = "",
    row_idx: int = 0,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "source": source,
        "priority": priority,
        "origin": origin,
        "_row_idx": row_idx,
    }
    if winner_model:
        row["winner_model"] = winner_model
    if loser_model:
        row["loser_model"] = loser_model
    return row


def _add_sft_and_dpo(
    row: Dict[str, Any],
    origin: str,
    priority: int,
    source_fallback: str,
    anchor_freq: Dict[str, float],
    sft_candidates: List[Dict[str, Any]],
    dpo_candidates: List[Dict[str, Any]],
    stats: Dict[str, Any],
    row_idx: int = 0,
) -> None:
    """Interpreta una fila DPO (Arena o receta 33) y agrega DPO + SFT del chosen."""
    prompt, reason = _field_text(row, "prompt")
    if reason is None:
        chosen, reason = _field_text(row, "chosen")
    if reason is None:
        rejected, reason = _field_text(row, "rejected")
    if reason is not None:
        _bump(stats["rejected"], reason)
        return
    if normalize_for_dedup(chosen) == normalize_for_dedup(rejected):
        _bump(stats["rejected"], "preferencia_invalida")
        return
    reason = check_naturality_es(prompt, chosen, anchor_freq=anchor_freq)
    if reason is not None:
        _bump(stats["rejected"], reason)
        return
    source = _source_value(row, source_fallback)
    winner = _meta_text(row, "winner_model")
    loser = _meta_text(row, "loser_model")
    dpo_candidates.append(
        _dpo_candidate(
            prompt,
            chosen,
            rejected,
            source,
            priority,
            origin,
            winner_model=winner,
            loser_model=loser,
            row_idx=row_idx,
        )
    )
    sft_candidates.append(
        _sft_candidate(prompt, chosen, source, priority, origin, "dpo_chosen", row_idx)
    )
    stats["ok"] += 1
    stats["dpo_ok"] += 1
    stats["sft_ok"] += 1


def _process_arena(
    rows: Sequence[Tuple[Optional[Dict[str, Any]], Optional[str]]],
    sft_candidates: List[Dict[str, Any]],
    dpo_candidates: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> None:
    parsed: List[Dict[str, Any]] = []
    for obj, err in rows:
        if err is not None or obj is None:
            _bump(stats["rejected"], err or "formato_invalido")
            continue
        parsed.append(obj)
    freqs = compute_anchor_frequencies(
        [_as_text(row.get("chosen")) for row in parsed if _as_text(row.get("chosen"))]
    )
    for row_idx, row in enumerate(parsed):
        # Esquema Arena: prompt/chosen/rejected (+ metadatos opcionales).
        if not all(key in row for key in ("prompt", "chosen", "rejected")):
            _bump(stats["rejected"], "formato_invalido")
            continue
        _add_sft_and_dpo(
            row,
            "arena_dpo",
            PRIORITY_ARENA,
            "arena_dpo",
            freqs,
            sft_candidates,
            dpo_candidates,
            stats,
            row_idx=row_idx,
        )


def _process_dpo(
    rows: Sequence[Tuple[Optional[Dict[str, Any]], Optional[str]]],
    sft_candidates: List[Dict[str, Any]],
    dpo_candidates: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> None:
    parsed: List[Dict[str, Any]] = []
    for obj, err in rows:
        if err is not None or obj is None:
            _bump(stats["rejected"], err or "formato_invalido")
            continue
        parsed.append(obj)
    freqs = compute_anchor_frequencies(
        [_as_text(row.get("chosen")) for row in parsed if _as_text(row.get("chosen"))]
    )
    for row_idx, row in enumerate(parsed):
        if not all(key in row for key in ("prompt", "chosen", "rejected")):
            _bump(stats["rejected"], "formato_invalido")
            continue
        _add_sft_and_dpo(
            row,
            "dpo",
            PRIORITY_EXPORT,
            "dpo",
            freqs,
            sft_candidates,
            dpo_candidates,
            stats,
            row_idx=row_idx,
        )


def _process_sft(
    rows: Sequence[Tuple[Optional[Dict[str, Any]], Optional[str]]],
    sft_candidates: List[Dict[str, Any]],
    stats: Dict[str, Any],
    *,
    origin: str,
    priority: int,
    fallback_source: str,
    channel: str,
) -> None:
    parsed: List[Dict[str, Any]] = []
    for obj, err in rows:
        if err is not None or obj is None:
            _bump(stats["rejected"], err or "formato_invalido")
            continue
        parsed.append(obj)
    freqs = compute_anchor_frequencies(
        [
            _as_text(row.get("assistant") if "assistant" in row else row.get("corrected"))
            for row in parsed
        ]
    )
    for row_idx, row in enumerate(parsed):
        user, reason = _field_text(row, "user")
        if reason is None:
            assistant, reason = _field_text(row, "assistant")
        if reason is not None:
            _bump(stats["rejected"], reason)
            continue
        reason = check_naturality_es(user, assistant, anchor_freq=freqs)
        if reason is not None:
            _bump(stats["rejected"], reason)
            continue
        source = _source_value(row, fallback_source)
        sft_candidates.append(
            _sft_candidate(user, assistant, source, priority, origin, channel, row_idx)
        )
        stats["ok"] += 1
        stats["sft_ok"] += 1


def _process_messages(
    rows: Sequence[Tuple[Optional[Dict[str, Any]], Optional[str]]],
    sft_candidates: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> None:
    parsed: List[Dict[str, Any]] = []
    for obj, err in rows:
        if err is not None or obj is None:
            _bump(stats["rejected"], err or "formato_invalido")
            continue
        parsed.append(obj)

    # Recolectar pares (prompt, respuesta) por fila; -messages acepta messages o user/assistant.
    per_row_pairs: List[Tuple[int, Dict[str, Any], List[Tuple[str, str]]]] = []
    for row_idx, row in enumerate(parsed):
        pairs: List[Tuple[str, str]] = []
        if "messages" in row:
            msgs = row.get("messages")
            if not isinstance(msgs, list):
                _bump(stats["rejected"], "formato_invalido")
                continue
            pairs = extract_chat_pairs_from_messages(msgs)
        elif "user" in row or "assistant" in row:
            user, reason = _field_text(row, "user")
            if reason is None:
                assistant, reason = _field_text(row, "assistant")
            if reason is not None:
                _bump(stats["rejected"], reason)
                continue
            pairs = [(user, assistant)]
        if not pairs:
            _bump(stats["rejected"], "vacio")
            continue
        per_row_pairs.append((row_idx, row, pairs))

    all_responses = [assistant for _idx, _row, pairs in per_row_pairs for _user, assistant in pairs]
    freqs = compute_anchor_frequencies(all_responses)
    for row_idx, row, pairs in per_row_pairs:
        source = _source_value(row, "messages")
        for user, assistant in pairs:
            if not user.strip() or not assistant.strip():
                _bump(stats["rejected"], "vacio")
                continue
            reason = check_naturality_es(user, assistant, anchor_freq=freqs)
            if reason is not None:
                _bump(stats["rejected"], reason)
                continue
            sft_candidates.append(
                _sft_candidate(
                    user.strip(),
                    assistant.strip(),
                    source,
                    PRIORITY_EXPORT,
                    "messages",
                    "messages",
                    row_idx,
                )
            )
            stats["sft_ok"] += 1


def _process_corrections(
    rows: Sequence[Tuple[Optional[Dict[str, Any]], Optional[str]]],
    sft_candidates: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> None:
    parsed: List[Dict[str, Any]] = []
    for obj, err in rows:
        if err is not None or obj is None:
            _bump(stats["rejected"], err or "formato_invalido")
            continue
        parsed.append(obj)
    freqs = compute_anchor_frequencies(
        [
            _as_text(row.get("corrected") if "corrected" in row else row.get("assistant"))
            for row in parsed
        ]
    )
    for row_idx, row in enumerate(parsed):
        correction_type = _as_text(row.get("type")).lower()
        if correction_type and correction_type != "correccion":
            _bump(stats["rejected"], "tipo_invalido")
            continue
        if "prompt" in row or "corrected" in row:
            user, reason = _field_text(row, "prompt")
            if reason is None:
                assistant, reason = _field_text(row, "corrected")
        elif "user" in row or "assistant" in row:
            user, reason = _field_text(row, "user")
            if reason is None:
                assistant, reason = _field_text(row, "assistant")
        else:
            _bump(stats["rejected"], "formato_invalido")
            continue
        if reason is not None:
            _bump(stats["rejected"], reason)
            continue
        reason = check_naturality_es(user, assistant, anchor_freq=freqs)
        if reason is not None:
            _bump(stats["rejected"], reason)
            continue
        source = _source_value(row, "correccion_humana")
        sft_candidates.append(
            _sft_candidate(
                user,
                assistant,
                source,
                PRIORITY_CORRECTION,
                "correcciones",
                "correccion",
                row_idx,
            )
        )
        stats["ok"] += 1
        stats["sft_ok"] += 1


def _seed_candidates(
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Set semilla determinista que puebla SFT, DPO y code sin archivos externos."""
    stats = _new_stats()
    sft_rows = default_seed_rows()
    sft_candidates = [
        _sft_candidate(
            _as_text(row.get("user")),
            _as_text(row.get("assistant")),
            "feedback_seed",
            PRIORITY_SEED,
            "seed",
            "seed",
            row_idx,
        )
        for row_idx, row in enumerate(sft_rows)
    ]
    dpo_seed = [
        (
            "¿Cuál es la capital de Francia?",
            "La capital de Francia es París, una ciudad ubicada al norte del país europeo.",
            "No tengo información suficiente para responder esa consulta.",
        ),
        (
            "Escribí una función en Python que devuelva el doble de un número.",
            "```python\ndef doble_numero(valor):\n    return valor * 2\n```",
            "```python\ndef doble_numero(valor):\n    return valor + 2\n```",
        ),
        (
            "¿Cuántos días tiene una semana?",
            "Una semana tiene siete días, desde el lunes hasta el domingo.",
            "Una semana tiene cinco días y depende del mes.",
        ),
    ]
    dpo_candidates = [
        _dpo_candidate(
            prompt,
            chosen,
            rejected,
            "feedback_seed",
            PRIORITY_SEED,
            "seed",
            row_idx=len(sft_rows) + idx,
        )
        for idx, (prompt, chosen, rejected) in enumerate(dpo_seed)
    ]
    stats["rows_in"] = len(sft_rows) + len(dpo_seed)
    stats["ok"] = stats["rows_in"]
    stats["sft_ok"] = len(sft_rows)
    stats["dpo_ok"] = len(dpo_seed)
    return sft_candidates, dpo_candidates, stats


def _finalize_sft(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        source = str(row.get("source", ""))
        user = str(row.get("user", ""))
        assistant = str(row.get("assistant", ""))
        out.append(
            {
                "user": user,
                "assistant": assistant,
                "source": source,
                "id": stable_id("feedback_sft", source, user, assistant),
            }
        )
    return out


def _finalize_dpo(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen", ""))
        rejected = str(row.get("rejected", ""))
        source = str(row.get("source", ""))
        item: Dict[str, Any] = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "source": source,
        }
        for meta in ("winner_model", "loser_model"):
            value = row.get(meta)
            if isinstance(value, str) and value:
                item[meta] = value
        item["id"] = stable_id("feedback_dpo", source, prompt, chosen, rejected)
        out.append(item)
    return out


def _finalize_code(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        assistant = str(row.get("assistant", ""))
        if not has_valid_python_block(assistant):
            continue
        user = str(row.get("user", ""))
        source = str(row.get("source", ""))
        out.append(
            {
                "user": user,
                "assistant": assistant,
                "source": source,
                "id": stable_id("feedback_code", source, user, assistant),
            }
        )
    return out


def _reconcile_source_stats(
    sources_report: Dict[str, Dict[str, Any]],
    sft_candidates: Sequence[Dict[str, Any]],
    dpo_candidates: Sequence[Dict[str, Any]],
    sft_kept: Sequence[Dict[str, Any]],
    dpo_kept: Sequence[Dict[str, Any]],
) -> None:
    """Recalcula ok/dpo_ok/sft_ok tras el dedup y atribuye ``duplicado_perdedor``."""
    for stats in sources_report.values():
        stats["sft_ok"] = 0
        stats["dpo_ok"] = 0
        stats["ok"] = 0
    kept_sft_ids = {id(row) for row in sft_kept}
    kept_dpo_ids = {id(row) for row in dpo_kept}
    kept_rows: Dict[str, set] = {label: set() for label in sources_report}
    for row in sft_kept:
        origin = str(row.get("origin", ""))
        if origin not in sources_report:
            continue
        sources_report[origin]["sft_ok"] += 1
        kept_rows[origin].add(row.get("_row_idx"))
    for row in dpo_kept:
        origin = str(row.get("origin", ""))
        if origin not in sources_report:
            continue
        sources_report[origin]["dpo_ok"] += 1
        kept_rows[origin].add(row.get("_row_idx"))
    for row in sft_candidates:
        if id(row) not in kept_sft_ids:
            origin = str(row.get("origin", ""))
            if origin in sources_report:
                _bump(sources_report[origin]["rejected"], "duplicado_perdedor")
    for row in dpo_candidates:
        if id(row) not in kept_dpo_ids:
            origin = str(row.get("origin", ""))
            if origin in sources_report:
                _bump(sources_report[origin]["rejected"], "duplicado_perdedor")
    for label, stats in sources_report.items():
        stats["ok"] = len(kept_rows[label])
        stats["rejected"] = dict(sorted(stats["rejected"].items()))


def _dpo_exact_key(row: Dict[str, Any]) -> str:
    return json.dumps(
        [
            normalize_for_dedup(row.get("prompt", "")),
            normalize_for_dedup(row.get("chosen", "")),
            normalize_for_dedup(row.get("rejected", "")),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_feedback_datasets(
    *,
    arena: str = "",
    sft: str = "",
    dpo: str = "",
    messages: Union[str, Sequence[str]] = "",
    corrections: str = "",
    seed: int = DEFAULT_SEED,
    bands: int = factory.DEFAULT_MINHASH_BANDS,
    rows_per_band: int = factory.DEFAULT_MINHASH_ROWS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Ejecuta la curaduria completa en memoria.

    Devuelve ``(sft_rows, dpo_rows, code_rows, report)``. El reporte no incluye
    texto de los pares ni rutas: solo conteos y motivos.
    """
    specs: List[Tuple[str, List[str]]] = [
        ("arena_dpo", _as_path_list(arena)),
        ("sft_curado", _as_path_list(sft)),
        ("dpo", _as_path_list(dpo)),
        ("messages", _as_path_list(messages)),
        ("correcciones", _as_path_list(corrections)),
    ]
    provided = [(label, paths) for label, paths in specs if paths]
    sft_candidates: List[Dict[str, Any]] = []
    dpo_candidates: List[Dict[str, Any]] = []
    sources_report: Dict[str, Dict[str, Any]] = {}

    if not provided:
        sft_candidates, dpo_candidates, seed_stats = _seed_candidates(seed)
        sources_report["seed"] = seed_stats
    else:
        for label, paths in provided:
            rows: List[Tuple[Optional[Dict[str, Any]], Optional[str]]] = []
            raw_total = 0
            for path in paths:
                file_rows, raw_count = _read_jsonl(path)
                rows.extend(file_rows)
                raw_total += raw_count
            stats = _new_stats()
            stats["rows_in"] = raw_total
            if label == "arena_dpo":
                _process_arena(rows, sft_candidates, dpo_candidates, stats)
            elif label == "sft_curado":
                _process_sft(
                    rows,
                    sft_candidates,
                    stats,
                    origin="sft_curado",
                    priority=PRIORITY_EXPORT,
                    fallback_source="sft_curado",
                    channel="sft",
                )
            elif label == "dpo":
                _process_dpo(rows, sft_candidates, dpo_candidates, stats)
            elif label == "messages":
                _process_messages(rows, sft_candidates, stats)
            elif label == "correcciones":
                _process_corrections(rows, sft_candidates, stats)
            stats["rejected"] = dict(sorted(stats["rejected"].items()))
            sources_report[label] = stats

    # Dedup SFT global: exacto por user normalizado + near-dup MinHash/LSH.
    sft_kept, sft_stats = deduplicate_records(
        sft_candidates,
        exact_key_fn=lambda row: normalize_for_dedup(row.get("user", "")),
        text_fn=lambda row: f"{row.get('user', '')}\n{row.get('assistant', '')}",
        priority_fn=lambda row: int(row.get("priority", PRIORITY_SEED)),
        bands=bands,
        rows_per_band=rows_per_band,
        ngram=factory.DEFAULT_NGRAM,
        seed=seed,
    )
    # Dedup DPO exacto por triple normalizado (mismo prompt con pares distintos se conserva).
    dpo_kept, dpo_stats = deduplicate_records(
        dpo_candidates,
        exact_key_fn=_dpo_exact_key,
        text_fn=lambda row: _dpo_exact_key(row),
        priority_fn=lambda row: int(row.get("priority", PRIORITY_SEED)),
        bands=bands,
        rows_per_band=rows_per_band,
        ngram=factory.DEFAULT_NGRAM,
        seed=seed,
        near_dup=False,
    )
    # Para DPO solo se usa la etapa exacta: se conservan preferencias distintas con
    # el mismo prompt. El near-dup MinHash/LSH se aplica sobre SFT.
    _reconcile_source_stats(sources_report, sft_candidates, dpo_candidates, sft_kept, dpo_kept)

    sft_final = _finalize_sft(sft_kept)
    dpo_final = _finalize_dpo(dpo_kept)
    code_final = _finalize_code(sft_final)

    report: Dict[str, Any] = {
        "version": 1,
        "seed": int(seed),
        "sources": sources_report,
        "outputs": {
            "sft": {"path": OUTPUT_SFT, "rows": len(sft_final)},
            "dpo": {"path": OUTPUT_DPO, "rows": len(dpo_final)},
            "code": {"path": OUTPUT_CODE, "rows": len(code_final)},
        },
        "dedup": {
            "clusters": int(sft_stats["clusters"] + dpo_stats["clusters"]),
            "dropped": int(sft_stats["duplicates"] + dpo_stats["duplicates"]),
        },
    }
    return sft_final, dpo_final, code_final, report


def _atomic_write_text(path: str, content: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def write_feedback_outputs(
    out_dir: str,
    sft_rows: Sequence[Dict[str, Any]],
    dpo_rows: Sequence[Dict[str, Any]],
    code_rows: Sequence[Dict[str, Any]],
    report: Dict[str, Any],
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "sft": os.path.join(out_dir, OUTPUT_SFT),
        "dpo": os.path.join(out_dir, OUTPUT_DPO),
        "code": os.path.join(out_dir, OUTPUT_CODE),
        "report": os.path.join(out_dir, OUTPUT_REPORT),
    }
    _atomic_write_text(
        paths["sft"],
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sft_rows),
    )
    _atomic_write_text(
        paths["dpo"],
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dpo_rows),
    )
    _atomic_write_text(
        paths["code"],
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in code_rows),
    )
    _atomic_write_text(
        paths["report"],
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="millm_studio feedback-datasets",
        description=(
            "Fase 6b - Datasets propios curados ES + codigo desde Arena, SFT curado, "
            "DPO, mensajes y correcciones."
        ),
    )
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base (default /content/mi_llm).")
    parser.add_argument(
        "--out_dir",
        default="",
        help="Carpeta de salida (default <work_dir>/data/propios).",
    )
    parser.add_argument("--arena", default="", help="JSONL de preferencias_arena_dpo.jsonl.")
    parser.add_argument("--sft", default="", help="JSONL de sft_curado_es.jsonl.")
    parser.add_argument("--dpo", default="", help="JSONL DPO de la receta 33.")
    parser.add_argument(
        "--messages",
        action="append",
        default=[],
        help="JSONL de mensajes (recetas 22/26).",
    )
    parser.add_argument("--corrections", default="", help="JSONL de correcciones humanas (contrato futuro).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semilla determinista (default 42).")
    parser.add_argument("--minhash_bands", type=int, default=factory.DEFAULT_MINHASH_BANDS, help="Bandas LSH (default 16).")
    parser.add_argument("--minhash_rows", type=int, default=factory.DEFAULT_MINHASH_ROWS, help="Filas por banda LSH (default 8).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    work_dir = os.path.abspath(args.work_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(work_dir, "data", "propios")
    try:
        sft_rows, dpo_rows, code_rows, report = build_feedback_datasets(
            arena=args.arena,
            sft=args.sft,
            dpo=args.dpo,
            messages=args.messages,
            corrections=args.corrections,
            seed=args.seed,
            bands=args.minhash_bands,
            rows_per_band=args.minhash_rows,
        )
        paths = write_feedback_outputs(out_dir, sft_rows, dpo_rows, code_rows, report)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    print(
        f"Datasets propios curados: SFT={len(sft_rows)} | DPO={len(dpo_rows)} | "
        f"code={len(code_rows)} | dedup_dropped={report['dedup']['dropped']}"
    )
    print(f"  salidas: {paths['sft']} | {paths['dpo']} | {paths['code']} | {paths['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
