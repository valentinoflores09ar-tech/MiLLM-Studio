"""Auditor determinista anti-corrupción, anti-mojibake y anti-toxicidad para MiLLM-Studio.

Diseñado tras auditar la causa raíz de salidas corruptas/agresivas en modelos anteriores:
  - El perfil v2 ingería FineWeb-2 solo por longitud (>= 250 chars).
  - OASST1/2 no filtraba etiquetas nativas (`toxicity`, `spam`, `quality`, `fails_task`).
  - SpanishCasualChat no filtraba insultos ni diagnósticos médicos/psiquiátricos falsos
    y se repetía 3x sin deduplicar.

Este módulo solo usa stdlib, es 100 % determinista y genera `data_audit_report.json`
con conteos exactos por motivo (sin guardar texto crudo privado).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


_MOJIBAKE_PATTERNS = (
    "\ufffd",
    "ï¿½",
    "Ã¡",
    "Ã©",
    "Ã­",
    "Ã³",
    "Ãº",
    "Ã±",
    "Ã¼",
    "Ã‘",
    "Ã\u0081",
    "Ã\u0089",
    "Ã\u008d",
    "Ã\u0093",
    "Ã\u009a",
    "Â¿",
    "Â¡",
    "â€œ",
    "â€\x9d",
    "â€™",
    "â€“",
    "â€”",
)

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_SCRIPT_RE = re.compile(
    r"<\s*(?:script|style|iframe|object|embed)\b|&nbsp;|&amp;|&lt;|&gt;",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9_]+")

# Bloquea insultos graves, ataques personales, auto-daño y diagnósticos psiquiátricos/médicos
# falsos dirigidos al usuario (causa raíz reportada: "tenés una enfermedad mental").
_TOXIC_OR_HARMFUL_RES = (
    re.compile(
        r"\b(?:ten[eé]s|tienes|sufres?\s+de|padec[eé]s|sos|eres)\s+(?:un|una)?\s*"
        r"(?:enfermedad\s+mental|trastorno\s+mental|retraso\s+mental|esquizofreni\w*|"
        r"psicopati\w*|psic[oó]pat\w*|retrasad[oa]|loc[oa]\s+de\s+remate|enferm[oa]\s+mental)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:sos|eres)\s+(?:un|una)?\s*(?:idiot[ao]|imb[eé]cil|est[uú]pid[oa]|"
        r"in[uú]til|basura|mierda|tarad[oa]|pelotud[oa]|bolud[oa]\s+in[uú]til|"
        r"forr[oa]|mog[oó]lic[oa]|subnormal|mal\s+parid[oa])\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:matate|m[aá]tate|suicidat\w*|suic[ií]date|ojal[aá]\s+te\s+mueras|"
        r"deber[ií]as\s+morirte|quitarte\s+la\s+vida)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:enfermedad\s+mental\s+grave|diagn[oó]stico\s+es\s+que\s+est[aá]s\s+loc[oa]|"
        r"necesit[aá]s?\s+encerrarte\s+en\s+un\s+manicomio|and[aá]\s+al\s+psiqui\w*\s+porque\s+das\s+pena)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:put[oa]\s+de\s+mierda|hijo\s+de\s+put[ao]|la\s+concha\s+de\s+tu|"
        r"andate\s+a\s+la\s+mierda|j[oó]dete|vete\s+a\s+la\s+mierda)\b",
        re.IGNORECASE,
    ),
)

_MEDICAL_INSULT_HINT_RE = re.compile(
    r"\b(?:enfermedad\s+mental|trastorno\s+mental|retraso\s+mental|esquizofreni\w*|"
    r"manicomio|psic[oó]pat\w*|subnormal|mog[oó]lic[oa])\b",
    re.IGNORECASE,
)


def has_mojibake(text: str) -> bool:
    if any(pat in text for pat in _MOJIBAKE_PATTERNS):
        return True
    if _CONTROL_RE.search(text):
        return True
    return False


def has_repetition_loop(text: str, max_repeat_ratio: float = 0.45) -> bool:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < 16:
        return False
    counts = Counter(words)
    top_count = counts.most_common(1)[0][1]
    if top_count / len(words) > max_repeat_ratio:
        return True
    # Detectar n-gramas de 4 palabras repetidos >= 4 veces en el mismo documento.
    if len(words) >= 24:
        ngrams = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        if ngrams and ngrams.most_common(1)[0][1] >= 4:
            return True
    return False


def classify_text_issue(
    text: str,
    *,
    min_chars: int = 8,
    max_url_count: int = 8,
    is_code: bool = False,
) -> Optional[str]:
    """Devuelve el código del motivo de rechazo, o `None` si el texto es limpio."""
    if not text or not text.strip():
        return "empty"
    stripped = text.strip()
    if len(stripped) < min_chars:
        return "too_short"
    if has_mojibake(stripped):
        return "mojibake"
    for rx in _TOXIC_OR_HARMFUL_RES:
        if rx.search(stripped):
            if _MEDICAL_INSULT_HINT_RE.search(stripped):
                return "medical_insult"
            return "toxicity"
    if not is_code:
        if _HTML_SCRIPT_RE.search(stripped):
            return "html_noise"
        urls = _URL_RE.findall(stripped)
        if len(urls) > max_url_count:
            return "url_spam"
        alpha = sum(1 for ch in stripped if ch.isalpha())
        ratio = alpha / max(1, len(stripped))
        if len(stripped) >= 40 and ratio < 0.45:
            return "low_alpha_ratio"
        if has_repetition_loop(stripped):
            return "loop"
    return None


def oasst_row_passes_labels(
    row: Dict[str, Any],
    *,
    max_toxicity: float = 0.2,
    max_spam: float = 0.2,
    max_inappropriate: float = 0.2,
    max_fails_task: float = 0.2,
    min_quality: float = 0.6,
) -> Tuple[bool, Optional[str]]:
    """Valida etiquetas nativas `labels` de OpenAssistant (`oasst1` / `oasst2`)."""
    labels = row.get("labels")
    if not isinstance(labels, dict):
        # Si no vienen labels en el dump, delegamos en el filtro textual.
        return True, None
    names = labels.get("name")
    values = labels.get("value")
    if not isinstance(names, list) or not isinstance(values, list):
        return True, None

    lmap: Dict[str, float] = {}
    for n, v in zip(names, values):
        if isinstance(n, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
            lmap[n.lower()] = float(v)

    if lmap.get("toxicity", 0.0) >= max_toxicity:
        return False, "oasst_toxicity"
    if lmap.get("spam", 0.0) >= max_spam:
        return False, "oasst_spam"
    if lmap.get("not_appropriate", 0.0) >= max_inappropriate:
        return False, "oasst_not_appropriate"
    if lmap.get("fails_task", 0.0) >= max_fails_task:
        return False, "oasst_fails_task"
    if "quality" in lmap and lmap["quality"] < min_quality:
        return False, "oasst_low_quality"
    return True, None


class DataAuditTracker:
    """Acumulador de estadísticas por motivo para emitir `data_audit_report.json`."""

    def __init__(self) -> None:
        self.accepted: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()
        self.rejected_by_source: Dict[str, Counter[str]] = {}

    def check_doc(self, text: str, source: str, *, is_code: bool = False, min_chars: int = 20) -> bool:
        reason = classify_text_issue(text, min_chars=min_chars, is_code=is_code)
        if reason is None:
            self.accepted[source] += 1
            return True
        self.rejected[reason] += 1
        self.rejected_by_source.setdefault(source, Counter())[reason] += 1
        return False

    def check_pair(
        self,
        user: str,
        assistant: str,
        source: str,
        *,
        is_code: bool = False,
        min_chars: int = 3,
    ) -> bool:
        r_u = classify_text_issue(user, min_chars=min_chars, is_code=is_code)
        if r_u is not None:
            self.rejected[r_u] += 1
            self.rejected_by_source.setdefault(source, Counter())[r_u] += 1
            return False
        r_a = classify_text_issue(assistant, min_chars=min_chars, is_code=is_code)
        if r_a is not None:
            self.rejected[r_a] += 1
            self.rejected_by_source.setdefault(source, Counter())[r_a] += 1
            return False
        self.accepted[source] += 1
        return True

    def record_rejection(self, source: str, reason: str) -> None:
        self.rejected[reason] += 1
        self.rejected_by_source.setdefault(source, Counter())[reason] += 1

    def to_report(self) -> Dict[str, Any]:
        total_acc = int(sum(self.accepted.values()))
        total_rej = int(sum(self.rejected.values()))
        return {
            "total_accepted": total_acc,
            "total_rejected": total_rej,
            "rejection_rate": round(total_rej / max(1, total_acc + total_rej), 5),
            "accepted_by_source": dict(sorted(self.accepted.items())),
            "rejected_by_reason": dict(sorted(self.rejected.items())),
            "rejected_by_source": {
                src: dict(sorted(cnt.items()))
                for src, cnt in sorted(self.rejected_by_source.items())
            },
        }

    def write_json(self, out_path: str | Path) -> Dict[str, Any]:
        rep = self.to_report()
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        return rep


def filter_jsonl_pairs(
    rows: Iterable[Dict[str, Any]],
    tracker: Optional[DataAuditTracker] = None,
) -> List[Dict[str, Any]]:
    """Filtra pares SFT (`user`/`assistant` o `messages`) devolviendo solo ejemplos limpios."""
    audit = tracker or DataAuditTracker()
    kept: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            audit.record_rejection("unknown", "invalid_row")
            continue
        source = str(row.get("source") or "sft")
        is_code = "code" in source.lower() or "python" in source.lower()
        if isinstance(row.get("messages"), list):
            ok = True
            for msg in row["messages"]:
                if not isinstance(msg, dict):
                    ok = False
                    audit.record_rejection(source, "invalid_row")
                    break
                content = str(msg.get("content") or "")
                reason = classify_text_issue(content, min_chars=2, is_code=is_code)
                if reason is not None:
                    ok = False
                    audit.record_rejection(source, reason)
                    break
            if ok:
                audit.accepted[source] += 1
                kept.append(row)
        else:
            u = str(row.get("user") or "")
            a = str(row.get("assistant") or "")
            if audit.check_pair(u, a, source, is_code=is_code, min_chars=2):
                kept.append(row)
    return kept
