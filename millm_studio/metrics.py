"""Métricas reales de calidad (val_bpb, perplejidad held-out) y registro estructurado metrics.jsonl."""

from datetime import datetime, timezone
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence


def compute_val_bpb(total_nll_nats: float, total_utf8_bytes: int) -> float:
    """Calcula bits-per-byte (BPB) invariante al tamaño de vocabulario: NLL / (ln(2) * bytes)."""
    if isinstance(total_utf8_bytes, bool) or not isinstance(total_utf8_bytes, int) or total_utf8_bytes <= 0:
        raise ValueError(f"total_utf8_bytes debe ser un entero > 0 (recibido: {total_utf8_bytes!r}).")
    if isinstance(total_nll_nats, bool) or not isinstance(total_nll_nats, (int, float)):
        raise ValueError(f"total_nll_nats debe ser numérico (recibido: {total_nll_nats!r}).")
    nll = float(total_nll_nats)
    if not math.isfinite(nll) or nll < 0.0:
        raise ValueError(f"total_nll_nats debe ser finito y >= 0 (recibido: {total_nll_nats!r}).")
    return nll / (math.log(2.0) * float(total_utf8_bytes))


def compute_perplexity(mean_nll_nats: float) -> float:
    """Calcula exp(mean_nll_nats) acotando el exponente para evitar overflow numérico."""
    if isinstance(mean_nll_nats, bool) or not isinstance(mean_nll_nats, (int, float)):
        raise ValueError(f"mean_nll_nats debe ser numérico (recibido: {mean_nll_nats!r}).")
    loss = float(mean_nll_nats)
    if not math.isfinite(loss) or loss < 0.0:
        raise ValueError(f"mean_nll_nats debe ser finito y >= 0 (recibido: {mean_nll_nats!r}).")
    return math.exp(min(loss, 80.0))


def append_metric_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Agrega una línea JSON UTF-8 con timestamp ISO UTC al archivo metrics.jsonl."""
    if not isinstance(record, dict):
        raise ValueError("El registro de métrica debe ser un diccionario.")
    out_str = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(out_str))
    if parent:
        os.makedirs(parent, exist_ok=True)
    row = dict(record)
    row.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    with open(out_str, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def load_val_meta(meta_path: str) -> Dict[str, Any]:
    """Lee el manifiesto val_meta.json generado por data_pipeline."""
    file_path = os.fspath(meta_path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"No se encontró val_meta.json en '{file_path}'.")
    with open(file_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"El archivo '{file_path}' debe contener un objeto JSON.")
    return data


def estimate_eval_utf8_bytes(
    target_ids: Sequence[int],
    tok: Any = None,
    bytes_per_token: Optional[float] = None,
) -> int:
    """Calcula bytes UTF-8 exactos vía tokenizador o estimación desde bytes_per_token."""
    if not target_ids:
        raise ValueError("target_ids no puede estar vacío.")
    ids_list = [int(t) for t in target_ids]
    if tok is not None:
        decoded = tok.decode(ids_list, skip_special_tokens=False)
        n_bytes = len(decoded.encode("utf-8"))
        if n_bytes > 0:
            return n_bytes
    if bytes_per_token is not None:
        if isinstance(bytes_per_token, bool) or not isinstance(bytes_per_token, (int, float)):
            raise ValueError(f"bytes_per_token debe ser numérico (recibido: {bytes_per_token!r}).")
        bpt = float(bytes_per_token)
        if not math.isfinite(bpt) or bpt <= 0.0:
            raise ValueError(f"bytes_per_token debe ser finito y > 0 (recibido: {bytes_per_token!r}).")
        return max(1, int(round(len(ids_list) * bpt)))
    return max(1, len(ids_list))


def _slice_eval_blocks(token_ids: Any, block_len: int, max_blocks: int, np_mod: Any) -> List[Any]:
    if block_len < 2:
        raise ValueError(f"seq_len/block_len debe ser >= 2 (recibido: {block_len}).")
    if max_blocks < 1:
        raise ValueError(f"max_blocks debe ser >= 1 (recibido: {max_blocks}).")
    arr = np_mod.asarray(token_ids, dtype=np_mod.int64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Se requieren al menos 2 tokens para evaluar (recibidos: {arr.size}).")
    n_avail = int(arr.size) // block_len
    if n_avail > 0:
        count = min(int(max_blocks), n_avail)
        return [arr[i * block_len : (i + 1) * block_len] for i in range(count)]
    return [arr]


def evaluate_val_numpy(
    model: Any,
    token_ids: Sequence[int],
    seq_len: int = 512,
    max_blocks: int = 32,
    tok: Any = None,
    bytes_per_token: Optional[float] = None,
) -> Dict[str, Any]:
    """Evalúa val_loss, val_ppl y val_bpb en NumPy puro (sin PyTorch)."""
    import numpy as np

    max_ctx = int(getattr(model, "max_ctx", seq_len))
    # block[:-1] es la entrada al modelo, así que block_len <= max_ctx + 1 respeta max_ctx.
    block_len = min(int(seq_len), max_ctx + 1)
    blocks = _slice_eval_blocks(token_ids, block_len, int(max_blocks), np)

    total_nll = 0.0
    total_tokens = 0
    all_targets: List[int] = []

    for block in blocks:
        inputs = block[:-1].tolist()
        targets = block[1:]
        logits = np.asarray(model.forward_all_logits(inputs), dtype=np.float64)
        if logits.shape[0] != targets.size:
            raise ValueError(
                f"Longitud inesperada de logits ({logits.shape[0]}) vs targets ({targets.size})."
            )
        row_max = np.max(logits, axis=-1)
        lse = row_max + np.log(np.sum(np.exp(logits - row_max[:, None]), axis=-1))
        target_logits = logits[np.arange(targets.size), targets]
        total_nll += float(np.sum(lse - target_logits))
        total_tokens += int(targets.size)
        all_targets.extend(targets.tolist())

    eval_bytes = estimate_eval_utf8_bytes(all_targets, tok=tok, bytes_per_token=bytes_per_token)
    mean_loss = total_nll / float(total_tokens)
    val_ppl = compute_perplexity(mean_loss)
    val_bpb = compute_val_bpb(total_nll, eval_bytes)
    return {
        "val_loss": round(mean_loss, 6),
        "val_ppl": round(val_ppl, 4),
        "val_bpb": round(val_bpb, 6),
        "eval_tokens": int(total_tokens),
        "eval_bytes": int(eval_bytes),
        "eval_blocks": len(blocks),
    }


def evaluate_val_torch(
    model: Any,
    val_tokens: Sequence[int],
    seq_len: int,
    device: str,
    amp_dtype: Any,
    max_blocks: int = 32,
    tok: Any = None,
    bytes_per_token: Optional[float] = None,
) -> Dict[str, Any]:
    """Evalúa val_loss (CE puro sin z-Loss), val_ppl y val_bpb en PyTorch."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    max_ctx = int(getattr(getattr(model, "cfg", None), "max_position_embeddings", seq_len))
    block_len = min(int(seq_len), max_ctx)
    blocks = _slice_eval_blocks(val_tokens, block_len, int(max_blocks), np)

    was_training = bool(getattr(model, "training", False))
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    all_targets: List[int] = []
    use_cuda_amp = str(device).startswith("cuda")

    try:
        with torch.no_grad():
            for block in blocks:
                x = torch.from_numpy(np.asarray(block, dtype=np.int64)).unsqueeze(0).to(
                    device, non_blocking=True
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
                    logits, _, _ = model(x)
                shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1)).float()
                shift_targets = x[:, 1:].reshape(-1)
                nll = float(F.cross_entropy(shift_logits, shift_targets, reduction="sum").item())
                total_nll += nll
                total_tokens += int(shift_targets.numel())
                all_targets.extend(block[1:].tolist())
    finally:
        if was_training:
            model.train()

    eval_bytes = estimate_eval_utf8_bytes(all_targets, tok=tok, bytes_per_token=bytes_per_token)
    mean_loss = total_nll / float(total_tokens)
    val_ppl = compute_perplexity(mean_loss)
    val_bpb = compute_val_bpb(total_nll, eval_bytes)
    return {
        "val_loss": round(mean_loss, 6),
        "val_ppl": round(val_ppl, 4),
        "val_bpb": round(val_bpb, 6),
        "eval_tokens": int(total_tokens),
        "eval_bytes": int(eval_bytes),
        "eval_blocks": len(blocks),
    }
