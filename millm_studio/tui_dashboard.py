"""Monitor en vivo por terminal (TUI ASCII puro) para logs de entrenamiento MiLLM-ES."""

import argparse
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

SPARK_CHARS = " .:-=+*#%@"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP_RE = re.compile(r"Step\s*\[(\d+)\s*/\s*(\d+)\]")
_TOTAL_RE = re.compile(r"\(total\s+(\d+)\)")
_LOSS_RE = re.compile(r"\bloss:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_LR_RE = re.compile(r"\b(?:lr_scale|lr|scale):\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_TOKS_RE = re.compile(r"\btok/s:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_SEEN_RE = re.compile(r"\bseen:\s*([+-]?\d+(?:\.\d+)?)\s*([KMBkmb]?)")
_ETA_RE = re.compile(r"\bETA(?:_block|_total)?:\s*([+-]?\d+(?:\.\d+)?)\s*(min|m|h|s)?", re.IGNORECASE)


def parse_training_line(line: str) -> Optional[Dict[str, Any]]:
    """Extrae métricas estructuradas de una línea de log de MiLLM-ES (formatos v1 y v2)."""
    if not line:
        return None
    clean = _ANSI_RE.sub("", line).strip()
    if not clean:
        return None

    step_match = _STEP_RE.search(clean)
    loss_match = _LOSS_RE.search(clean)
    if not step_match or not loss_match:
        return None

    # Exigir al menos un indicador de entrenamiento conocido para evitar falsos positivos.
    if not (_LR_RE.search(clean) or _TOKS_RE.search(clean) or _ETA_RE.search(clean)):
        return None

    try:
        step = int(step_match.group(1))
        target = int(step_match.group(2))
        loss = float(loss_match.group(1))
    except ValueError:
        return None

    if not math.isfinite(loss):
        return None

    total_match = _TOTAL_RE.search(clean)
    total = int(total_match.group(1)) if total_match else target

    toks_match = _TOKS_RE.search(clean)
    tok_s = float(toks_match.group(1)) if toks_match else 0.0

    seen_m = 0.0
    seen_match = _SEEN_RE.search(clean)
    if seen_match:
        val = float(seen_match.group(1))
        unit = seen_match.group(2).upper()
        if unit == "K":
            seen_m = val / 1000.0
        elif unit == "B":
            seen_m = val * 1000.0
        else:
            seen_m = val

    eta_min = 0.0
    eta_match = _ETA_RE.search(clean)
    if eta_match:
        val = float(eta_match.group(1))
        unit = (eta_match.group(2) or "min").lower()
        if unit == "h":
            eta_min = val * 60.0
        elif unit == "s":
            eta_min = val / 60.0
        else:
            eta_min = val

    return {
        "step": step,
        "target": target,
        "total": total,
        "loss": loss,
        "tok_s": tok_s,
        "seen_m": seen_m,
        "eta_min": eta_min,
    }


def render_sparkline(values: Sequence[float], width: int = 40) -> str:
    """Renderiza una sparkline ASCII segura a partir de una serie numérica."""
    if width <= 0 or not values:
        return ""
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return ""

    n = len(clean)
    if n > width:
        sampled: List[float] = []
        for i in range(width):
            start = (i * n) // width
            end = ((i + 1) * n) // width
            bucket = clean[start:end]
            sampled.append(sum(bucket) / len(bucket))
    else:
        sampled = clean

    min_v = min(sampled)
    max_v = max(sampled)
    span = max_v - min_v
    if span <= 1e-12:
        return "=" * len(sampled)

    levels = len(SPARK_CHARS) - 1
    chars: List[str] = []
    for v in sampled:
        norm = (v - min_v) / span
        idx = min(levels, max(0, int(round(norm * levels))))
        chars.append(SPARK_CHARS[idx])
    return "".join(chars)


def render_dashboard(records: Sequence[Dict[str, Any]], title: str = "MiLLM-ES") -> str:
    """Construye el panel de estado en terminal para los registros de entrenamiento."""
    header = f"=== {title} | Monitor de Entrenamiento ==="
    if not records:
        return f"{header}\nEsperando registros..."

    latest = records[-1]
    step = int(latest.get("step", 0))
    target = int(latest.get("target", 0))
    total = int(latest.get("total", target))
    loss = float(latest.get("loss", 0.0))
    tok_s = float(latest.get("tok_s", 0.0))
    seen_m = float(latest.get("seen_m", 0.0))
    eta_min = float(latest.get("eta_min", 0.0))

    losses = [float(r["loss"]) for r in records if "loss" in r and math.isfinite(float(r["loss"]))]
    min_loss = min(losses) if losses else loss

    denom = target if target > 0 else max(1, total, step)
    pct = max(0.0, min(100.0, (step / denom) * 100.0))
    bar_width = 24
    filled = int(round((pct / 100.0) * bar_width))
    bar = "[" + "#" * filled + "." * (bar_width - filled) + f"] {pct:.1f}%"

    spark = render_sparkline(losses, width=40)
    sep = "-" * len(header)
    lines = [
        header,
        sep,
        f"Progreso : {bar}",
        f"Paso     : {step}/{target} (total {total})",
        f"Loss     : {loss:.4f} (min: {min_loss:.4f})",
        f"Velocidad: {tok_s:.0f} tok/s | Vistos: {seen_m:.2f}M tok | ETA: {eta_min:.1f} min",
        f"Tendencia: |{spark}|",
        sep,
    ]
    return "\n".join(lines)


def _read_records_from_file(log_path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parsed = parse_training_line(line)
            if parsed is not None:
                records.append(parsed)
    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada CLI para monitorear un archivo de log de entrenamiento."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Monitor en vivo de entrenamiento MiLLM-ES.")
    parser.add_argument("--log", default=None, help="Ruta al archivo de log de entrenamiento.")
    parser.add_argument("--follow", action="store_true", help="Permanece escuchando nuevas líneas.")
    parser.add_argument("--interval", type=float, default=2.0, help="Intervalo de refresco en segundos.")
    parser.add_argument("--title", default="MiLLM-ES", help="Título del panel.")
    args, _ = parser.parse_known_args(argv)

    if not args.log:
        if not sys.stdin.isatty():
            records = [p for p in (parse_training_line(line) for line in sys.stdin) if p is not None]
            print(render_dashboard(records, title=args.title))
            return 0
        print("Error: especificá --log <archivo> o enviá el log por stdin.", file=sys.stderr)
        return 1

    if not args.follow:
        if not os.path.exists(args.log):
            print(f"Error: no se encontró el log '{args.log}'.", file=sys.stderr)
            return 1
        records = _read_records_from_file(args.log)
        print(render_dashboard(records, title=args.title))
        return 0

    interval = max(0.1, float(args.interval))
    last_render: Optional[str] = None
    try:
        while True:
            records = _read_records_from_file(args.log) if os.path.exists(args.log) else []
            rendered = render_dashboard(records, title=args.title)
            if rendered != last_render:
                if sys.stdout.isatty():
                    sys.stdout.write("\033[2J\033[H")
                print(rendered, flush=True)
                last_render = rendered
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nMonitor detenido.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
