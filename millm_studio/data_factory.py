"""Fase 7 - Data Factory: deduplicacion MinHash/LSH, naturalidad ES y sinteticos verificados.

Pipeline determinista (stdlib + NumPy indirectamente via el verificador de GRPO):

    entradas JSONL -> normalizar -> dedup exacto + MinHash/LSH -> naturalidad ES
    -> sinteticos verificados (codigo con ``verify_python_solution`` y texto con rubrica)
    -> seguimiento multi-turno -> JSONL + ``factory_report.json``.

No descarga datasets externos ni usa modelos de terceros: los filtros son reglas
deterministas y auditables, y cada reporte guarda solo conteos/motivos.
"""

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .data_pipeline import DEFAULT_CASUAL_ANCHORS_ES, DEFAULT_HANDCRAFTED_QA

DEFAULT_SEED = 42
DEFAULT_NGRAM = 5
DEFAULT_MINHASH_BANDS = 16
DEFAULT_MINHASH_ROWS = 8
DEFAULT_MAX_ANCHOR_SHARE = 0.02
DEFAULT_MAX_LOOP_RATIO = 0.45
DEFAULT_MAX_WORD_SHARE = 0.35
OUTPUT_SFT = "sft_factory_es.jsonl"
OUTPUT_MULTITURN = "sft_factory_multiturn_es.jsonl"
OUTPUT_REPORT = "factory_report.json"

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_STEM_WORD_RE = re.compile(r"[a-z0-9_]+")
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_OPEN_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_DEF_RE = re.compile(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")
_HTML_TAGS = frozenset(
    {"a", "b", "body", "button", "code", "div", "em", "form", "h1", "h2", "h3", "head", "html", "i", "img", "input", "label", "li", "ol", "p", "pre", "script", "section", "span", "strong", "style", "table", "td", "th", "tr", "ul"}
)
_PLACEHOLDER_RES = (
    re.compile(r"\{\{[^{}\n]*\}\}"),
    re.compile(r"\[(?:insertar|insert|tu|your|nombre|name|texto|text|placeholder)[^\]\n]*\]", re.IGNORECASE),
    re.compile(r"\blorem ipsum\b", re.IGNORECASE),
    re.compile(r"\bcomo asistente de (?:ia|inteligencia artificial)\b", re.IGNORECASE),
)
_ANGLE_RE = re.compile(r"<([^<>\n]{1,40})>")


# --------------------------------------------------------------------------- #
# Normalizacion, hashes e IDs estables
# --------------------------------------------------------------------------- #

def normalize_for_dedup(text: Any) -> str:
    """Minusculas + espacios colapsados, conservando acentos y enie."""
    return " ".join(str("" if text is None else text).lower().split())


def word_tokens(text: Any) -> List[str]:
    """Tokens de palabras en minusculas (conserva acentos/enie y guion bajo)."""
    return _WORD_RE.findall(str("" if text is None else text).lower())


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def stable_id(*parts: Any) -> str:
    """Hash corto determinista (blake2b, nunca ``hash()`` de Python)."""
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_priority(source: Any) -> int:
    """Prioridad para representantes de dedup: humana (0) > propia/export (1) > generada (2)."""
    s = normalize_for_dedup(source)
    if any(tok in s for tok in ("humana", "humano", "manual", "correccion", "curad")):
        return 0
    if any(tok in s for tok in ("propia", "propio", "export", "sft", "dpo", "reason", "curriculum", "seed", "semilla")):
        return 1
    return 2


# --------------------------------------------------------------------------- #
# MinHash / LSH y deduplicacion global
# --------------------------------------------------------------------------- #

_MASK64 = (1 << 64) - 1


def _splitmix64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _universal_coeffs(num_hashes: int, seed: int) -> Tuple[List[int], List[int]]:
    a_list = []
    b_list = []
    base = (int(seed) & _MASK64) ^ 0xA5A5A5A5A5A5A5A5
    for idx in range(num_hashes):
        a = _splitmix64(base + idx * 2) | 1
        b = _splitmix64(base + idx * 2 + 1)
        a_list.append(a)
        b_list.append(b)
    return a_list, b_list


def _shingle_base_hash(shingle: Tuple[str, ...]) -> int:
    raw = " ".join(shingle).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def minhash_signature(
    tokens: Sequence[str],
    num_hashes: int = 128,
    ngram: int = DEFAULT_NGRAM,
    seed: int = DEFAULT_SEED,
    _coeffs: Optional[Tuple[List[int], List[int]]] = None,
    _shingle_cache: Optional[Dict[Tuple[str, ...], int]] = None,
) -> Tuple[int, ...]:
    """Firma MinHash de ``num_hashes`` enteros de 64 bits sobre shingles de ``ngram`` palabras."""
    if num_hashes <= 0:
        raise ValueError(f"num_hashes debe ser > 0 (recibido: {num_hashes}).")
    if ngram <= 0:
        raise ValueError(f"ngram debe ser > 0 (recibido: {ngram}).")
    toks = list(tokens)
    if not toks:
        return tuple([0] * num_hashes)
    if len(toks) < ngram:
        shingles: List[Tuple[str, ...]] = [tuple(toks)]
    else:
        shingles = [tuple(toks[i : i + ngram]) for i in range(len(toks) - ngram + 1)]
    a_list, b_list = _coeffs if _coeffs is not None else _universal_coeffs(num_hashes, seed)
    cache = _shingle_cache if _shingle_cache is not None else {}
    mins = [_MASK64] * num_hashes
    for shingle in shingles:
        h = cache.get(shingle)
        if h is None:
            h = _shingle_base_hash(shingle)
            cache[shingle] = h
        # (a*h + b) mod 2^64
        for i in range(num_hashes):
            val = (a_list[i] * h + b_list[i]) & _MASK64
            if val < mins[i]:
                mins[i] = val
    return tuple(mins)


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimacion de Jaccard a partir de dos firmas del mismo largo."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    equal = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return equal / float(len(sig_a))


def jaccard_estimate_for_text(
    text_a: str,
    text_b: str,
    num_hashes: int = 128,
    ngram: int = DEFAULT_NGRAM,
    seed: int = DEFAULT_SEED,
) -> float:
    """Utilidad de test/inspeccion: Jaccard estimado entre dos textos."""
    coeffs = _universal_coeffs(num_hashes, seed)
    cache: Dict[Tuple[str, ...], int] = {}
    sig_a = minhash_signature(word_tokens(text_a), num_hashes, ngram, seed, coeffs, cache)
    sig_b = minhash_signature(word_tokens(text_b), num_hashes, ngram, seed, coeffs, cache)
    return minhash_jaccard(sig_a, sig_b)


def _default_exact_key(row: Dict[str, Any]) -> str:
    return normalize_for_dedup(f"{row.get('user', '')}\n{row.get('assistant', '')}")


def _default_text_for_minhash(row: Dict[str, Any]) -> str:
    return f"{row.get('user', '')}\n{row.get('assistant', '')}"


def _default_priority(row: Dict[str, Any]) -> int:
    raw = row.get("priority")
    if isinstance(raw, int):
        return raw
    return source_priority(row.get("source", ""))


def deduplicate_records(
    rows: Sequence[Dict[str, Any]],
    *,
    exact_key_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    text_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    priority_fn: Optional[Callable[[Dict[str, Any]], int]] = None,
    bands: int = DEFAULT_MINHASH_BANDS,
    rows_per_band: int = DEFAULT_MINHASH_ROWS,
    ngram: int = DEFAULT_NGRAM,
    seed: int = DEFAULT_SEED,
    near_dup: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Dedup exacto + near-dup MinHash/LSH con Union-Find.

    El representante de cada grupo se elige por ``(priority, orden de entrada)``.
    Devuelve ``(filas_conservadas, stats)``; ``stats['rejected']`` suma ``duplicates``
    y ``rows_out + duplicates == rows_in``.
    """
    if bands <= 0 or rows_per_band <= 0:
        raise ValueError("bands y rows_per_band deben ser > 0.")
    key_fn = exact_key_fn or _default_exact_key
    txt_fn = text_fn or _default_text_for_minhash
    prio_fn = priority_fn or _default_priority
    n = len(rows)
    if n == 0:
        return [], {
            "rows_in": 0,
            "rows_out": 0,
            "clusters": 0,
            "duplicates": 0,
            "rejected": {"duplicado_exacto": 0, "duplicado_cercano": 0},
        }

    # 1) Dedup exacto por clave normalizada.
    by_key: Dict[str, List[int]] = {}
    for idx, row in enumerate(rows):
        by_key.setdefault(key_fn(row), []).append(idx)

    exact_dropped = 0
    exact_clusters = 0
    exact_kept_indices: List[int] = []
    for indices in by_key.values():
        if len(indices) == 1:
            exact_kept_indices.append(indices[0])
            continue
        exact_clusters += 1
        winner = min(indices, key=lambda i: (int(prio_fn(rows[i])), i))
        exact_dropped += len(indices) - 1
        exact_kept_indices.append(winner)
    exact_kept_indices.sort()

    if not near_dup:
        kept_exact = [rows[idx] for idx in exact_kept_indices]
        stats_exact = {
            "rows_in": n,
            "rows_out": len(kept_exact),
            "clusters": exact_clusters,
            "duplicates": exact_dropped,
            "rejected": {"duplicado_exacto": exact_dropped, "duplicado_cercano": 0},
        }
        return kept_exact, stats_exact

    # 2) Near-dup MinHash/LSH sobre los sobrevivientes exactos.
    num_hashes = bands * rows_per_band
    coeffs = _universal_coeffs(num_hashes, seed)
    cache: Dict[Tuple[str, ...], int] = {}
    signatures: Dict[int, Tuple[int, ...]] = {}
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    for skey, idx in enumerate(exact_kept_indices):
        sig = minhash_signature(
            word_tokens(txt_fn(rows[idx])),
            num_hashes=num_hashes,
            ngram=ngram,
            seed=seed,
            _coeffs=coeffs,
            _shingle_cache=cache,
        )
        signatures[skey] = sig
        for band in range(bands):
            part = sig[band * rows_per_band : (band + 1) * rows_per_band]
            buckets.setdefault((band, part), []).append(skey)

    parent = list(range(len(exact_kept_indices)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for members in buckets.values():
        if len(members) > 1:
            first = members[0]
            for other in members[1:]:
                union(first, other)

    comps: Dict[int, List[int]] = {}
    for skey in range(len(exact_kept_indices)):
        comps.setdefault(find(skey), []).append(skey)

    near_dropped = 0
    near_clusters = 0
    near_kept_keys: List[int] = []
    for members in comps.values():
        if len(members) == 1:
            near_kept_keys.append(members[0])
            continue
        near_clusters += 1
        winner_key = min(
            members,
            key=lambda k: (int(prio_fn(rows[exact_kept_indices[k]])), exact_kept_indices[k]),
        )
        near_kept_keys.append(winner_key)
        near_dropped += len(members) - 1
    near_kept_keys.sort()
    kept = [rows[exact_kept_indices[k]] for k in near_kept_keys]
    duplicates = exact_dropped + near_dropped
    stats = {
        "rows_in": n,
        "rows_out": len(kept),
        "clusters": exact_clusters + near_clusters,
        "duplicates": duplicates,
        "rejected": {"duplicado_exacto": exact_dropped, "duplicado_cercano": near_dropped},
    }
    return kept, stats


# --------------------------------------------------------------------------- #
# Naturalidad ES
# --------------------------------------------------------------------------- #

def _build_anchor_phrases() -> Tuple[str, ...]:
    phrases: List[str] = []
    seen = set()
    for pair in list(DEFAULT_CASUAL_ANCHORS_ES) + list(DEFAULT_HANDCRAFTED_QA):
        for text in pair:
            chunks = [text] + re.split(r"[.!?¡¿\n]+", text)
            for chunk in chunks:
                toks = word_tokens(chunk)
                if len(toks) < 4:
                    continue
                key = " ".join(toks)
                if key not in seen:
                    seen.add(key)
                    phrases.append(key)
    return tuple(phrases)


DEFAULT_ANCHOR_PHRASES: Tuple[str, ...] = _build_anchor_phrases()


def compute_anchor_frequencies(
    responses: Sequence[str],
    anchor_phrases: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Fraccion de respuestas del lote que contienen cada frase ancla (por palabras)."""
    phrases = anchor_phrases if anchor_phrases is not None else DEFAULT_ANCHOR_PHRASES
    total = len(responses)
    if total == 0 or not phrases:
        return {}
    normalized = [" " + " ".join(word_tokens(resp)) + " " for resp in responses]
    freqs: Dict[str, float] = {}
    for phrase in phrases:
        needle = " " + phrase + " "
        hits = sum(1 for text in normalized if needle in text)
        if hits:
            freqs[phrase] = hits / float(total)
    return freqs


def _has_placeholder(text: str) -> bool:
    for pattern in _PLACEHOLDER_RES:
        if pattern.search(text):
            return True
    for match in _ANGLE_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        lower = inner.lower().strip("/")
        if lower in _HTML_TAGS:
            continue
        if re.search(r"placeholder|insertar|insert|your|nombre|texto|valor|todo", inner, re.IGNORECASE):
            if inner.upper() == inner or re.search(r"placeholder|insertar|insert|tu_|your", inner, re.IGNORECASE):
                return True
        if inner.upper() == inner and re.search(r"[A-ZÁÉÍÓÚÑ]{2,}", inner) and " " not in inner and lower not in _HTML_TAGS:
            return True
    return False


def _check_response_format(response: str) -> Optional[str]:
    if response.count("```") % 2 != 0:
        return "formato_invalido"
    for match in _ANY_FENCE_OPEN_RE.finditer(response):
        lang = match.group(1).strip().lower()
        code = match.group(2)
        if lang in ("python", "py"):
            try:
                ast.parse(code)
            except SyntaxError:
                return "python_invalido"
    return None


def check_naturality_es(
    prompt: str,
    response: str,
    *,
    anchor_freq: Optional[Dict[str, float]] = None,
    max_anchor_share: float = DEFAULT_MAX_ANCHOR_SHARE,
    max_loop_ratio: float = DEFAULT_MAX_LOOP_RATIO,
    max_word_share: float = DEFAULT_MAX_WORD_SHARE,
    anchor_phrases: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Devuelve motivo de rechazo o ``None`` si la respuesta pasa todas las reglas."""
    resp = str("" if response is None else response).strip()
    if not resp:
        return "vacio"
    words = word_tokens(resp)
    if len(resp) < 12 or len(words) < 3:
        return "respuesta_corta"

    prompt_txt = str("" if prompt is None else prompt)
    prompt_tokens = word_tokens(prompt_txt)
    if prompt_tokens and words:
        resp_key = " ".join(words)
        prompt_key = " ".join(prompt_tokens)
        if resp_key == prompt_key or resp_key in prompt_key:
            return "eco_prompt"

    if _has_placeholder(resp):
        return "placeholder"

    if len(words) >= 8:
        ngrams = list(zip(words, words[1:], words[2:], words[3:]))
        if ngrams:
            repeated_ratio = 1.0 - (len(set(ngrams)) / float(len(ngrams)))
            if repeated_ratio > max_loop_ratio:
                return "loop"
    if len(words) >= 10:
        counts: Dict[str, int] = {}
        for word in words:
            counts[word] = counts.get(word, 0) + 1
        if max(counts.values()) / float(len(words)) > max_word_share:
            return "loop"

    phrases = anchor_phrases if anchor_phrases is not None else DEFAULT_ANCHOR_PHRASES
    padded = " " + " ".join(words) + " "
    for phrase in phrases:
        needle = " " + phrase + " "
        if needle in padded:
            freq = anchor_freq.get(phrase, 1.0) if anchor_freq is not None else 1.0
            if freq > max_anchor_share:
                return "ancla_repetida"

    fmt_error = _check_response_format(resp)
    if fmt_error:
        return fmt_error
    return None


def filter_naturality_batch(
    rows: Sequence[Dict[str, Any]],
    *,
    prompt_key: str = "user",
    response_key: str = "assistant",
    max_anchor_share: float = DEFAULT_MAX_ANCHOR_SHARE,
    max_loop_ratio: float = DEFAULT_MAX_LOOP_RATIO,
    max_word_share: float = DEFAULT_MAX_WORD_SHARE,
    anchor_phrases: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filtra un lote con frecuencia de anclas calculada sobre sus respuestas."""
    freqs = compute_anchor_frequencies(
        [str("" if row.get(response_key) is None else row.get(response_key)) for row in rows],
        anchor_phrases=anchor_phrases,
    )
    kept: List[Dict[str, Any]] = []
    rejected: Dict[str, int] = {}
    for row in rows:
        reason = check_naturality_es(
            str("" if row.get(prompt_key) is None else row.get(prompt_key)),
            str("" if row.get(response_key) is None else row.get(response_key)),
            anchor_freq=freqs,
            max_anchor_share=max_anchor_share,
            max_loop_ratio=max_loop_ratio,
            max_word_share=max_word_share,
            anchor_phrases=anchor_phrases,
        )
        if reason is None:
            kept.append(row)
        else:
            rejected[reason] = rejected.get(reason, 0) + 1
    return kept, rejected


# --------------------------------------------------------------------------- #
# Entradas JSONL y normalizacion de esquemas
# --------------------------------------------------------------------------- #

def _row_pairs_from_messages(messages: Sequence[Any]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    pending: Optional[str] = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        raw = msg.get("content") if msg.get("content") is not None else msg.get("value")
        text = str("" if raw is None else raw).strip()
        if not text:
            continue
        if role in ("user", "human", "prompter"):
            pending = text
        elif role in ("assistant", "gpt", "bot"):
            if pending is not None:
                pairs.append((pending, text))
                pending = None
    return pairs


def parse_input_spec(spec: str) -> Tuple[str, str]:
    """Interpreta ``tipo:ruta`` (sin confundir la letra de unidad de Windows)."""
    raw = str(spec)
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        if len(prefix) > 1 and rest and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", prefix):
            return prefix, rest
    return "sft", raw


def _read_jsonl_input(path: str, label: str) -> Tuple[List[Tuple[Optional[Dict[str, Any]], Optional[str]]], int, str]:
    if not os.path.isfile(path):
        raise ValueError(f"No existe el archivo de entrada: {path}")
    entries: List[Tuple[Optional[Dict[str, Any]], Optional[str]]] = []
    raw_count = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw_count += 1
            try:
                obj = json.loads(stripped)
            except (ValueError, TypeError):
                entries.append((None, "json_invalido"))
                continue
            if not isinstance(obj, dict):
                entries.append((None, "formato_invalido"))
                continue
            entries.append((obj, None))
    return entries, raw_count, _sha256_file(path)


def _extract_schema_pairs(row: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    if "messages" in row:
        msgs = row.get("messages")
        if not isinstance(msgs, list):
            return [], "formato_invalido"
        pairs = _row_pairs_from_messages(msgs)
        if not pairs:
            return [], "vacio"
        if any((not u.strip()) or (not a.strip()) for u, a in pairs):
            return [], "vacio"
        return pairs, None

    if "user" in row or "assistant" in row:
        if "user" not in row or "assistant" not in row:
            return [], "formato_invalido"
        u = str("" if row.get("user") is None else row.get("user")).strip()
        a = str("" if row.get("assistant") is None else row.get("assistant")).strip()
        if not u or not a:
            return [], "vacio"
        return [(u, a)], None

    if "prompt" in row and "chosen" in row and "rejected" in row:
        p = str("" if row.get("prompt") is None else row.get("prompt")).strip()
        c = str("" if row.get("chosen") is None else row.get("chosen")).strip()
        r = str("" if row.get("rejected") is None else row.get("rejected")).strip()
        if not p or not c or not r:
            return [], "vacio"
        if normalize_for_dedup(c) == normalize_for_dedup(r):
            return [], "preferencia_invalida"
        return [(p, c)], None

    if "prompt" in row and "response" in row:
        p = str("" if row.get("prompt") is None else row.get("prompt")).strip()
        a = str("" if row.get("response") is None else row.get("response")).strip()
        if not p or not a:
            return [], "vacio"
        return [(p, a)], None

    if "instruction" in row and "output" in row:
        u = str("" if row.get("instruction") is None else row.get("instruction")).strip()
        a = str("" if row.get("output") is None else row.get("output")).strip()
        if not u or not a:
            return [], "vacio"
        return [(u, a)], None

    return [], "formato_invalido"


def default_seed_rows() -> List[Dict[str, Any]]:
    """Set semilla determinista chico para que la factory nunca quede vacia sin inputs."""
    seed_pairs = [
        (
            "¿Que es una variable en Python?",
            "Una variable en Python es un nombre que referencia un valor guardado en memoria; se crea con una asignacion como edad = 21.",
        ),
        (
            "¿Para que sirve una funcion en programacion?",
            "Una funcion agrupa instrucciones bajo un nombre para reutilizarlas y evitar repetir codigo; puede recibir parametros y devolver un resultado.",
        ),
        (
            "¿Que significa que un algoritmo sea determinista?",
            "Significa que con las mismas entradas siempre produce la misma salida, sin depender del azar ni del momento de ejecucion.",
        ),
        (
            "¿Como se declara una lista vacia en Python?",
            "Se declara con corchetes sin elementos:\n\n```python\nvacia = []\n```",
        ),
        (
            "Escribi una funcion en Python que devuelva el doble de un numero.",
            "```python\ndef doble(numero):\n    return numero * 2\n```",
        ),
        (
            "Escribi una funcion en Python que indique si un numero es positivo.",
            "```python\ndef es_positivo(numero):\n    return numero > 0\n```",
        ),
    ]
    return [
        {"user": u, "assistant": a, "source": "factory_seed"}
        for u, a in seed_pairs
    ]


# --------------------------------------------------------------------------- #
# Sinteticos verificados (codigo + rubrica ES)
# --------------------------------------------------------------------------- #

def rubric_check_es(answer: str, keywords: Sequence[str]) -> bool:
    """Rubrica determinista: todas las palabras clave aparecen en la respuesta."""
    body = _strip_accents(str(answer).lower())
    tokens = set(_STEM_WORD_RE.findall(body))
    for keyword in keywords:
        parts = _STEM_WORD_RE.findall(_strip_accents(str(keyword).lower()))
        if not parts or any(part not in tokens for part in parts):
            return False
    return True


def build_text_synthetics(seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """Pares ES de respuesta cerrada con palabras clave obligatorias."""
    rng = random.Random(int(seed) ^ 0x7E57)
    templates = (
        "La suma de {a} y {b} da {total}.",
        "Si sumas {a} mas {b}, el resultado es {total}.",
        "{a} + {b} es igual a {total}.",
    )
    candidates: List[Dict[str, Any]] = []
    for _ in range(4):
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        total = a + b
        template = templates[rng.randrange(len(templates))]
        candidates.append(
            {
                "user": f"¿Cuanto es {a} mas {b}?",
                "assistant": template.format(a=a, b=b, total=total),
                "source": "factory_synthetic_text",
                "_keywords": (str(total),),
            }
        )
    fixed = [
        (
            "Si todos los gatos son mamiferos y Milo es un gato, ¿Milo es mamifero?",
            "Si, Milo es mamifero porque pertenece al grupo de los gatos y todos los gatos son mamiferos.",
            ("mamifero",),
        ),
        (
            "¿Cuantos lados tiene un triangulo?",
            "Un triangulo tiene tres lados rectos que se unen en tres vertices.",
            ("tres", "lados"),
        ),
        (
            "¿Cuantos dias tiene una semana?",
            "Una semana tiene siete dias, desde el lunes hasta el domingo.",
            ("siete", "dias"),
        ),
    ]
    for user, assistant, keywords in fixed:
        candidates.append(
            {
                "user": user,
                "assistant": assistant,
                "source": "factory_synthetic_text",
                "_keywords": keywords,
            }
        )
    return candidates


def build_code_synthetics(seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """Templates Python cortos; cada uno se acepta solo con ``verify_python_solution == 1.0``."""
    tasks = [
        (
            "Escribi una funcion en Python llamada sumar_lista(numeros) que devuelva la suma de todos los elementos de una lista.",
            "def sumar_lista(numeros):\n    return sum(numeros)",
            ("assert sumar_lista([1, 2, 3]) == 6", "assert sumar_lista([]) == 0", "assert sumar_lista([-2, 5, 4]) == 7"),
        ),
        (
            "Escribi una funcion en Python llamada contar_vocales(texto) que cuente cuantas vocales tiene un texto.",
            "def contar_vocales(texto):\n    return sum(1 for letra in texto.lower() if letra in \"aeiou\")",
            ("assert contar_vocales(\"hola\") == 2", "assert contar_vocales(\"Python\") == 1", "assert contar_vocales(\"\") == 0"),
        ),
        (
            "Escribi una funcion en Python llamada es_palindromo(texto) que indique si un texto se lee igual al reves ignorando espacios.",
            "def es_palindromo(texto):\n    limpio = texto.lower().replace(\" \", \"\")\n    return limpio == limpio[::-1]",
            ("assert es_palindromo(\"oso\") is True", "assert es_palindromo(\"hola\") is False", "assert es_palindromo(\"anita lava la tina\") is True"),
        ),
        (
            "Escribi una funcion en Python llamada mayor_lista(numeros) que devuelva el numero mas grande de una lista no vacia.",
            "def mayor_lista(numeros):\n    return max(numeros)",
            ("assert mayor_lista([1, 9, 3]) == 9", "assert mayor_lista([-5, -2, -8]) == -2", "assert mayor_lista([4]) == 4"),
        ),
        (
            "Escribi una funcion en Python llamada factorial_es(n) que calcule el factorial de un entero no negativo.",
            "def factorial_es(n):\n    resultado = 1\n    for numero in range(2, n + 1):\n        resultado *= numero\n    return resultado",
            ("assert factorial_es(0) == 1", "assert factorial_es(1) == 1", "assert factorial_es(5) == 120"),
        ),
    ]
    rng = random.Random(int(seed) ^ 0xC0DE)
    order = list(range(len(tasks)))
    rng.shuffle(order)
    candidates: List[Dict[str, Any]] = []
    for idx in order:
        prompt, code, tests = tasks[idx]
        candidates.append(
            {
                "user": prompt,
                "assistant": f"```python\n{code}\n```",
                "source": "factory_synthetic_code",
                "_tests": tests,
            }
        )
    return candidates


# --------------------------------------------------------------------------- #
# Seguimiento multi-turno
# --------------------------------------------------------------------------- #

def _first_sentence(text: str) -> str:
    plain = str(text).strip()
    match = re.search(r"(.+?[.!?])(?:\s|$)", plain, re.DOTALL)
    sentence = match.group(1).strip() if match else plain.splitlines()[0].strip()
    sentence = " ".join(sentence.split())
    if len(sentence) > 170:
        cut = sentence[:167].rsplit(" ", 1)[0].rstrip(",;:")
        sentence = cut + "..."
    return sentence


def _parse_signature_params(params_raw: str) -> List[str]:
    params: List[str] = []
    for raw in params_raw.split(","):
        name = raw.strip().split("=")[0].strip().lstrip("*")
        if not name:
            continue
        if ":" in name:
            name = name.split(":", 1)[0].strip()
        if name:
            params.append(name)
    return params


def _sample_arg_for(name: str) -> str:
    low = name.lower()
    if any(key in low for key in ("texto", "cadena", "frase", "palabra", "nombre")):
        return '"hola"'
    if any(key in low for key in ("numeros", "lista", "valores", "datos")):
        return "[1, 2, 3]"
    if low in ("a", "b", "c", "x", "y", "n", "numero", "valor", "base", "altura"):
        return "3"
    return "None"


def _followup_for_code(name: Optional[str], params: Sequence[str], variant: int) -> Tuple[str, str]:
    if variant == 0:
        if name:
            sample = ", ".join(_sample_arg_for(p) for p in params)
            answer = (
                f"Podés probarla con datos de ejemplo así:\n\n```python\nresultado = {name}({sample})\nprint(resultado)\n```"
            )
            question = "¿Me das un ejemplo de uso?"
        else:
            answer = (
                "Podés copiar el bloque de Python en tu script y ejecutarlo tal cual para ver el resultado en pantalla."
            )
            question = "¿Me das un ejemplo de uso?"
        return question, answer
    if variant == 1:
        if name:
            params_txt = ", ".join(f"`{p}`" for p in params) if params else "ningun parametro"
            answer = (
                f"La funcion `{name}` recibe {params_txt} y devuelve el resultado de aplicar su logica paso a paso."
            )
        else:
            answer = "El bloque de Python mostrado declara una variable y la deja lista para usar en tu programa."
        return "¿Podés resumirlo en una línea?", answer
    if variant == 2:
        if name:
            answer = (
                f"La funcion `{name}` ya esta escrita en Python; podés copiarla en tu script y llamarla cuando la necesites."
            )
        else:
            answer = "El codigo mostrado ya esta en Python, asi que se puede ejecutar directamente sin traducir nada."
        return "¿Y en Python?", answer
    if name:
        answer = (
            f"Si `{name}` recibe un dato con un tipo inesperado, conviene validar la entrada y avisar con un error claro antes de calcular."
        )
    else:
        answer = "Si el bloque falla al ejecutarse, revisa que los datos de entrada tengan el tipo esperado y proba con un caso minimo."
    return "¿Que pasa si falla?", answer


def _followup_for_explanation(assistant: str, variant: int) -> Tuple[str, str]:
    if variant == 0:
        summary = _first_sentence(assistant)
        if len(summary) < 12 or len(word_tokens(summary)) < 3:
            summary = "En resumen, la respuesta anterior explica la idea principal y como aplicarla paso a paso."
        return "¿Podés resumirlo en una línea?", summary
    if variant == 1:
        return (
            "¿Me das un ejemplo?",
            "Para verlo mas claro, imagina un caso cotidiano donde aplicas esa idea: identificas los datos de entrada, seguis los pasos y compruebas el resultado.",
        )
    if variant == 2:
        return (
            "¿Y en Python?",
            "En Python podes llevar esa idea a una funcion corta con nombres claros y probarla con ejemplos chicos antes de usarla en un programa mas grande.",
        )
    return (
        "¿Que pasa si falla?",
        "Si algo falla, revisa primero los datos de entrada y el mensaje de error; corrige la causa y volve a probar con un caso minimo.",
    )


def build_followup_candidates(rows: Sequence[Dict[str, Any]], seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """Genera un segundo turno derivado por cada par base aceptado (codigo o explicacion)."""
    rng = random.Random(int(seed) ^ 0xF0110)
    candidates: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        user = str(row.get("user", ""))
        assistant = str(row.get("assistant", ""))
        code_match = _PYTHON_FENCE_RE.search(assistant)
        variant = rng.randrange(4)
        if code_match:
            def_match = _DEF_RE.search(code_match.group(1))
            if def_match:
                name = def_match.group(1)
                params = _parse_signature_params(def_match.group(2))
            else:
                name = None
                params = []
            q2, a2 = _followup_for_code(name, params, variant)
        else:
            q2, a2 = _followup_for_explanation(assistant, variant)
        candidates.append(
            {
                "user": q2,
                "assistant": a2,
                "source": "factory_followup",
                "_first_user": user,
                "_first_assistant": assistant,
                "_index": idx,
            }
        )
    return candidates


# --------------------------------------------------------------------------- #
# Generacion completa y escritura
# --------------------------------------------------------------------------- #

def _clean_sft_row(row: Dict[str, Any]) -> Dict[str, Any]:
    source = str(row.get("source", "factory"))
    user = str(row.get("user", ""))
    assistant = str(row.get("assistant", ""))
    return {
        "user": user,
        "assistant": assistant,
        "source": source,
        "id": stable_id(source, user, assistant),
    }


def generate_factory_dataset(
    input_specs: Sequence[str] = (),
    *,
    seed: int = DEFAULT_SEED,
    bands: int = DEFAULT_MINHASH_BANDS,
    rows_per_band: int = DEFAULT_MINHASH_ROWS,
    ngram: int = DEFAULT_NGRAM,
    max_anchor_share: float = DEFAULT_MAX_ANCHOR_SHARE,
    max_loop_ratio: float = DEFAULT_MAX_LOOP_RATIO,
    max_word_share: float = DEFAULT_MAX_WORD_SHARE,
    with_synthetic: bool = False,
    with_followups: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Ejecuta el pipeline completo en memoria y devuelve ``(sft, multiturn, reporte)``."""
    if bands <= 0 or rows_per_band <= 0 or ngram <= 0:
        raise ValueError("--minhash_bands, --minhash_rows y --ngram deben ser > 0.")
    if not (0.0 <= max_anchor_share <= 1.0):
        raise ValueError("--max_anchor_share debe estar entre 0 y 1.")
    if not (0.0 < max_loop_ratio <= 1.0) or not (0.0 < max_word_share <= 1.0):
        raise ValueError("--max_loop_ratio y --max_word_share deben estar en (0, 1].")

    inputs_report: List[Dict[str, Any]] = []
    entries: List[Tuple[str, Optional[Dict[str, Any]], Optional[str]]] = []
    if input_specs:
        for spec in input_specs:
            label, path = parse_input_spec(spec)
            file_entries, raw_count, sha = _read_jsonl_input(path, label)
            inputs_report.append({"path": os.path.abspath(path), "sha256": sha, "rows": raw_count})
            for obj, err in file_entries:
                entries.append((label, obj, err))
    else:
        seed_rows = default_seed_rows()
        seed_payload = json.dumps(seed_rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
        inputs_report.append(
            {
                "path": "<semilla>",
                "sha256": hashlib.sha256(seed_payload).hexdigest(),
                "rows": len(seed_rows),
            }
        )
        for row in seed_rows:
            entries.append(("factory_seed", row, None))

    # Etapa 1: normalizar / detectar esquema.
    normalized: List[Dict[str, Any]] = []
    norm_rejected: Dict[str, int] = {}
    for label, obj, err in entries:
        if err is not None or obj is None:
            norm_rejected[err or "formato_invalido"] = norm_rejected.get(err or "formato_invalido", 0) + 1
            continue
        pairs, reason = _extract_schema_pairs(obj)
        if reason is not None:
            norm_rejected[reason] = norm_rejected.get(reason, 0) + 1
            continue
        for user, assistant in pairs:
            normalized.append(
                {
                    "user": user,
                    "assistant": assistant,
                    "source": label,
                    "priority": source_priority(obj.get("source") if obj.get("source") else label),
                }
            )
    normalize_stage = {
        "name": "normalize",
        "rows_in": len(normalized) + sum(norm_rejected.values()),
        "rows_out": len(normalized),
        "rejected": dict(sorted(norm_rejected.items())),
    }

    # Etapa 2: dedup exacto + MinHash/LSH global.
    deduped, dedup_stats = deduplicate_records(
        normalized,
        bands=bands,
        rows_per_band=rows_per_band,
        ngram=ngram,
        seed=seed,
    )
    dedup_stage = {
        "name": "dedup",
        "rows_in": len(normalized),
        "rows_out": len(deduped),
        "clusters": dedup_stats["clusters"],
        "duplicates": dedup_stats["duplicates"],
        "rejected": dedup_stats["rejected"],
    }

    # Etapa 3: naturalidad ES sobre el lote deduplicado.
    natural, nat_rejected = filter_naturality_batch(
        deduped,
        max_anchor_share=max_anchor_share,
        max_loop_ratio=max_loop_ratio,
        max_word_share=max_word_share,
    )
    naturality_stage = {
        "name": "naturality",
        "rows_in": len(deduped),
        "rows_out": len(natural),
        "rejected": dict(sorted(nat_rejected.items())),
    }
    sft_rows: List[Dict[str, Any]] = [_clean_sft_row(row) for row in natural]

    # Etapa 4: sinteticos verificados (codigo con subproceso aislado; texto con rubrica).
    synthetic_rejected: Dict[str, int] = {}
    synthetic_generated = 0
    if with_synthetic:
        from .train_grpo import verify_python_solution

        candidates = build_text_synthetics(seed=seed) + build_code_synthetics(seed=seed)
        synthetic_generated = len(candidates)
        verified: List[Dict[str, Any]] = []
        for cand in candidates:
            if "_tests" in cand:
                reward, _passed, _total, _reason = verify_python_solution(
                    str(cand["assistant"]),
                    tuple(cand["_tests"]),
                )
                if reward != 1.0:
                    synthetic_rejected["ast_test"] = synthetic_rejected.get("ast_test", 0) + 1
                    continue
            else:
                if not rubric_check_es(str(cand["assistant"]), tuple(cand.get("_keywords", ()))):
                    synthetic_rejected["rubrica"] = synthetic_rejected.get("rubrica", 0) + 1
                    continue
            verified.append(cand)
        nat_synth, synth_nat_rejected = filter_naturality_batch(
            verified,
            max_anchor_share=max_anchor_share,
            max_loop_ratio=max_loop_ratio,
            max_word_share=max_word_share,
        )
        for reason, count in synth_nat_rejected.items():
            synthetic_rejected[reason] = synthetic_rejected.get(reason, 0) + count

        clean_synth = []
        for cand in nat_synth:
            row = _clean_sft_row(cand)
            row["_factory_priority"] = 3
            row["_factory_synth"] = True
            clean_synth.append(row)
        if clean_synth:
            base_for_merge = []
            for row in sft_rows:
                copy = dict(row)
                copy["_factory_priority"] = 1
                base_for_merge.append(copy)
            combined = base_for_merge + clean_synth
            merged, _merge_stats = deduplicate_records(
                combined,
                priority_fn=lambda r: int(r.get("_factory_priority", 2)),
                bands=bands,
                rows_per_band=rows_per_band,
                ngram=ngram,
                seed=seed,
            )
            final_sft: List[Dict[str, Any]] = []
            synth_kept = 0
            for row in merged:
                is_synth = bool(row.get("_factory_synth"))
                if is_synth:
                    synth_kept += 1
                final_sft.append(_clean_sft_row(row))
            dropped_synth = len(clean_synth) - synth_kept
            if dropped_synth:
                synthetic_rejected["duplicado"] = synthetic_rejected.get("duplicado", 0) + dropped_synth
            sft_rows = final_sft
        synthetic_rows_out = synth_kept if clean_synth else 0
    else:
        synthetic_rows_out = 0
    synthetic_stage = {
        "name": "synthetic",
        "generated": synthetic_generated,
        "rows_out": synthetic_rows_out,
        "rejected": dict(sorted(synthetic_rejected.items())),
    }

    # Etapa 5: seguimiento multi-turno derivado de los pares aceptados.
    followup_generated = 0
    followup_rejected: Dict[str, int] = {}
    multiturn_rows: List[Dict[str, Any]] = []
    if with_followups:
        follow_candidates = build_followup_candidates(sft_rows, seed=seed)
        followup_generated = len(follow_candidates)
        nat_followups, followup_rejected = filter_naturality_batch(
            follow_candidates,
            max_anchor_share=max_anchor_share,
            max_loop_ratio=max_loop_ratio,
            max_word_share=max_word_share,
        )
        for item in nat_followups:
            messages = [
                {"role": "user", "content": item["_first_user"]},
                {"role": "assistant", "content": item["_first_assistant"]},
                {"role": "user", "content": item["user"]},
                {"role": "assistant", "content": item["assistant"]},
            ]
            multiturn_rows.append(
                {
                    "messages": messages,
                    "source": "factory_followup",
                    "id": stable_id("factory_followup", messages),
                }
            )
    followups_stage = {
        "name": "followups",
        "generated": followup_generated,
        "rows_out": len(multiturn_rows),
        "rejected": dict(sorted(followup_rejected.items())),
    }

    report: Dict[str, Any] = {
        "version": 1,
        "seed": int(seed),
        "params": {
            "ngram": int(ngram),
            "num_hashes": int(bands * rows_per_band),
            "bands": int(bands),
            "rows": int(rows_per_band),
            "jaccard_target": round((1.0 / float(bands)) ** (1.0 / float(rows_per_band)), 3),
            "max_anchor_share": float(max_anchor_share),
            "max_loop_ratio": float(max_loop_ratio),
            "max_word_share": float(max_word_share),
            "with_synthetic": bool(with_synthetic),
            "with_followups": bool(with_followups),
        },
        "inputs": inputs_report,
        "stages": [
            normalize_stage,
            dedup_stage,
            naturality_stage,
            synthetic_stage,
            followups_stage,
        ],
        "outputs": {"sft": OUTPUT_SFT, "multiturn": OUTPUT_MULTITURN},
    }
    return sft_rows, multiturn_rows, report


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


def write_factory_outputs(
    out_dir: str,
    sft_rows: Sequence[Dict[str, Any]],
    multiturn_rows: Sequence[Dict[str, Any]],
    report: Dict[str, Any],
) -> Dict[str, str]:
    """Escribe los tres artefactos de forma atomica y devuelve sus rutas."""
    os.makedirs(out_dir, exist_ok=True)
    sft_path = os.path.join(out_dir, OUTPUT_SFT)
    multi_path = os.path.join(out_dir, OUTPUT_MULTITURN)
    report_path = os.path.join(out_dir, OUTPUT_REPORT)
    sft_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sft_rows)
    multi_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in multiturn_rows)
    report_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(sft_path, sft_text)
    _atomic_write_text(multi_path, multi_text)
    _atomic_write_text(report_path, report_text)
    return {"sft": sft_path, "multiturn": multi_path, "report": report_path}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="millm_studio data-factory",
        description="Fase 7 - Data Factory: dedup MinHash/LSH, naturalidad ES, sinteticos verificados y seguimiento.",
    )
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base (default /content/mi_llm).")
    parser.add_argument(
        "--out_dir",
        default="",
        help="Carpeta de salida (default <work_dir>/data/factory).",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="TIPO:RUTA",
        help="JSONL de entrada repetible, ej. sft:data/curriculum_estrecho_sft.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semilla determinista (default 42).")
    parser.add_argument("--minhash_bands", type=int, default=DEFAULT_MINHASH_BANDS, help="Bandas LSH (default 16).")
    parser.add_argument("--minhash_rows", type=int, default=DEFAULT_MINHASH_ROWS, help="Filas por banda LSH (default 8).")
    parser.add_argument("--ngram", type=int, default=DEFAULT_NGRAM, help="Tamano de shingle en palabras (default 5).")
    parser.add_argument(
        "--max_anchor_share",
        type=float,
        default=DEFAULT_MAX_ANCHOR_SHARE,
        help="Fraccion maxima de respuestas con una misma frase ancla (default 0.02).",
    )
    parser.add_argument(
        "--max_loop_ratio",
        type=float,
        default=DEFAULT_MAX_LOOP_RATIO,
        help="Fraccion maxima de 4-gramas repetidos (default 0.45).",
    )
    parser.add_argument(
        "--max_word_share",
        type=float,
        default=DEFAULT_MAX_WORD_SHARE,
        help="Fraccion maxima de una misma palabra en respuestas largas (default 0.35).",
    )
    parser.add_argument(
        "--with_synthetic",
        action="store_true",
        help="Agrega pares sinteticos ES y Python verificados.",
    )
    parser.add_argument(
        "--with_followups",
        action="store_true",
        help="Genera preguntas de seguimiento multi-turno derivadas de los pares aceptados.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    work_dir = os.path.abspath(args.work_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(work_dir, "data", "factory")
    try:
        sft_rows, multiturn_rows, report = generate_factory_dataset(
            args.input,
            seed=args.seed,
            bands=args.minhash_bands,
            rows_per_band=args.minhash_rows,
            ngram=args.ngram,
            max_anchor_share=args.max_anchor_share,
            max_loop_ratio=args.max_loop_ratio,
            max_word_share=args.max_word_share,
            with_synthetic=args.with_synthetic,
            with_followups=args.with_followups,
        )
        paths = write_factory_outputs(out_dir, sft_rows, multiturn_rows, report)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    stages = {stage["name"]: stage for stage in report["stages"]}
    print(f"Data Factory lista: {len(sft_rows)} pares SFT y {len(multiturn_rows)} multi-turno.")
    print(
        "  normalize={in}->{out} | dedup={din}->{dout} | naturality={nin}->{nout} | "
        "synthetic={sout} | followups={fout}".format(
            **{
                "in": stages["normalize"]["rows_in"],
                "out": stages["normalize"]["rows_out"],
                "din": stages["dedup"]["rows_in"],
                "dout": stages["dedup"]["rows_out"],
                "nin": stages["naturality"]["rows_in"],
                "nout": stages["naturality"]["rows_out"],
                "sout": stages["synthetic"]["rows_out"],
                "fout": stages["followups"]["rows_out"],
            }
        )
    )
    print(f"  salidas: {paths['sft']} | {paths['multiturn']} | {paths['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
