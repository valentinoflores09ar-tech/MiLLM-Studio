"""Motor de fusión de modelos (Model Merging): Linear Soup, SLERP, Task Arithmetic, TIES y DARE-TIES."""

import argparse
from dataclasses import asdict, is_dataclass
import glob
import importlib.util
import io
import math
import os
import pickle
import random
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile


SUPPORTED_METHODS = ("linear", "slerp", "task_arithmetic", "ties", "dare_ties")
_NORM_EPS = 1e-12
_CHUNK_BUF_BYTES = 4 * 1024 * 1024


def _validate_non_empty_equal_vectors(vectors: Sequence[Sequence[float]], name: str = "vectors") -> int:
    if not vectors:
        raise ValueError(f"Se requiere al menos un vector en '{name}'.")
    dim = len(vectors[0])
    if dim == 0:
        raise ValueError(f"Los vectores en '{name}' no pueden estar vacíos.")
    for idx, vec in enumerate(vectors):
        if len(vec) != dim:
            raise ValueError(
                f"Dimensión incompatible en '{name}[{idx}]': esperada {dim}, recibida {len(vec)}."
            )
    return dim


def _normalize_weights(count: int, weights: Optional[Sequence[float]]) -> List[float]:
    if weights is None:
        return [1.0 / count] * count
    if len(weights) != count:
        raise ValueError(
            f"Cantidad de pesos ({len(weights)}) no coincide con la cantidad de vectores/modelos ({count})."
        )
    parsed = [float(w) for w in weights]
    if any(not math.isfinite(w) for w in parsed):
        raise ValueError("Todos los pesos deben ser números finitos.")
    total = sum(parsed)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"La suma de los pesos debe ser positiva (recibido: {total}).")
    return [w / total for w in parsed]


def _resolve_scales(count: int, scales: Optional[Sequence[float]]) -> List[float]:
    if scales is None:
        return [1.0] * count
    if len(scales) != count:
        raise ValueError(
            f"Cantidad de escalas ({len(scales)}) no coincide con la cantidad de especialistas ({count})."
        )
    parsed = [float(s) for s in scales]
    if any(not math.isfinite(s) for s in parsed):
        raise ValueError("Todas las escalas deben ser números finitos.")
    return parsed


def linear_merge_arrays(
    vectors: Sequence[Sequence[float]],
    weights: Optional[Sequence[float]] = None,
) -> List[float]:
    """Promedio ponderado de vectores normalizando pesos a suma 1.0."""
    dim = _validate_non_empty_equal_vectors(vectors, name="vectors")
    norm_weights = _normalize_weights(len(vectors), weights)
    result = [0.0] * dim
    for weight, vec in zip(norm_weights, vectors):
        for j in range(dim):
            result[j] += weight * float(vec[j])
    return result


def slerp_arrays(
    v0: Sequence[float],
    v1: Sequence[float],
    t: float = 0.5,
    dot_threshold: float = 0.9995,
) -> List[float]:
    """Interpolación esférica (SLERP) con interpolación lineal de norma y fallback seguro a LERP."""
    dim = _validate_non_empty_equal_vectors((v0, v1), name="v0/v1")
    t_val = float(t)
    if not math.isfinite(t_val):
        raise ValueError(f"El parámetro 't' debe ser finito (recibido: {t}).")
    if not math.isfinite(float(dot_threshold)):
        raise ValueError(f"El parámetro 'dot_threshold' debe ser finito (recibido: {dot_threshold}).")

    a = [float(x) for x in v0]
    b = [float(x) for x in v1]
    if t_val == 0.0:
        return a
    if t_val == 1.0:
        return b

    norm0 = math.sqrt(sum(x * x for x in a))
    norm1 = math.sqrt(sum(y * y for y in b))
    if norm0 <= _NORM_EPS or norm1 <= _NORM_EPS:
        return [(1.0 - t_val) * a[j] + t_val * b[j] for j in range(dim)]

    u0 = [x / norm0 for x in a]
    u1 = [y / norm1 for y in b]
    dot = sum(u0[j] * u1[j] for j in range(dim))
    dot = max(-1.0, min(1.0, dot))

    if abs(dot) > dot_threshold:
        return [(1.0 - t_val) * a[j] + t_val * b[j] for j in range(dim)]

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if sin_theta_0 <= _NORM_EPS:
        return [(1.0 - t_val) * a[j] + t_val * b[j] for j in range(dim)]

    theta_t = theta_0 * t_val
    s0 = math.sin(theta_0 - theta_t) / sin_theta_0
    s1 = math.sin(theta_t) / sin_theta_0
    target_norm = (1.0 - t_val) * norm0 + t_val * norm1
    return [target_norm * (s0 * u0[j] + s1 * u1[j]) for j in range(dim)]


def task_arithmetic_arrays(
    base_vec: Sequence[float],
    specialist_vecs: Sequence[Sequence[float]],
    scales: Optional[Sequence[float]] = None,
) -> List[float]:
    """Aritmética de tareas (Branch-Train-Merge): base + sum(scale_i * (spec_i - base))."""
    if len(base_vec) == 0:
        raise ValueError("El vector 'base_vec' no puede estar vacío.")
    dim = _validate_non_empty_equal_vectors(specialist_vecs, name="specialist_vecs")
    if len(base_vec) != dim:
        raise ValueError(
            f"Dimensión incompatible entre 'base_vec' ({len(base_vec)}) y 'specialist_vecs' ({dim})."
        )
    resolved_scales = _resolve_scales(len(specialist_vecs), scales)
    base = [float(x) for x in base_vec]
    result = list(base)
    for scale, spec in zip(resolved_scales, specialist_vecs):
        for j in range(dim):
            result[j] += scale * (float(spec[j]) - base[j])
    return result


def _validate_ties_params(
    density: float,
    drop_rate: Optional[float] = None,
    seed: int = 42,
) -> Tuple[float, Optional[float], int]:
    if isinstance(density, bool):
        raise ValueError(f"El parámetro 'density' debe ser numérico en (0, 1] (recibido: {density!r}).")
    d_val = float(density)
    if not math.isfinite(d_val) or d_val <= 0.0 or d_val > 1.0:
        raise ValueError(f"El parámetro 'density' debe estar en (0, 1] (recibido: {density!r}).")
    dr_val: Optional[float] = None
    if drop_rate is not None:
        if isinstance(drop_rate, bool):
            raise ValueError(f"El parámetro 'drop_rate' debe ser numérico en [0, 1) (recibido: {drop_rate!r}).")
        dr_val = float(drop_rate)
        if not math.isfinite(dr_val) or dr_val < 0.0 or dr_val >= 1.0:
            raise ValueError(f"El parámetro 'drop_rate' debe estar en [0, 1) (recibido: {drop_rate!r}).")
    if isinstance(seed, bool):
        raise ValueError(f"El parámetro 'seed' debe ser un entero (recibido: {seed!r}).")
    return d_val, dr_val, int(seed)


def _resolve_nonneg_scales(count: int, scales: Optional[Sequence[float]]) -> List[float]:
    resolved = _resolve_scales(count, scales)
    if any(s < 0.0 for s in resolved):
        raise ValueError("Las escalas para TIES/DARE-TIES deben ser >= 0.")
    return resolved


def _ties_from_deltas_arrays(
    base: Sequence[float],
    deltas: Sequence[List[float]],
    scales: Sequence[float],
    density: float,
) -> List[float]:
    """TIES exacto sobre deltas: trim top-density, signo mayoritario y media ponderada por signo electo.

    Normaliza cada coordenada por la suma de pesos de los especialistas que coinciden con el
    signo electo (si ninguno coincide con peso > 0, el delta resultante en esa coordenada es 0.0).
    """
    dim = len(base)
    k = max(1, min(dim, int(round(density * dim))))
    trimmed: List[List[float]] = []
    for delta in deltas:
        if k >= dim:
            trimmed.append(list(delta))
        else:
            keep_idx = set(sorted(range(dim), key=lambda idx: (-abs(delta[idx]), idx))[:k])
            trimmed.append([delta[j] if j in keep_idx else 0.0 for j in range(dim)])

    result = list(base)
    for j in range(dim):
        pos_mass = 0.0
        neg_mass = 0.0
        for sc, d in zip(scales, trimmed):
            weighted = sc * d[j]
            if weighted > 0.0:
                pos_mass += weighted
            elif weighted < 0.0:
                neg_mass += -weighted
        if pos_mass == 0.0 and neg_mass == 0.0:
            continue
        elect_pos = pos_mass >= neg_mass
        num = 0.0
        den = 0.0
        for sc, d in zip(scales, trimmed):
            val = d[j]
            if (elect_pos and val > 0.0) or ((not elect_pos) and val < 0.0):
                num += sc * val
                den += sc
        if den > 0.0:
            result[j] += num / max(den, 1e-12)
    return result


def ties_merge_arrays(
    base_vec: Sequence[float],
    specialist_vecs: Sequence[Sequence[float]],
    scales: Optional[Sequence[float]] = None,
    density: float = 0.5,
) -> List[float]:
    """Fusión TIES-Merging: Trim + Elect Sign + Disjoint Weighted Mean por coordenada."""
    if len(base_vec) == 0:
        raise ValueError("El vector 'base_vec' no puede estar vacío.")
    dim = _validate_non_empty_equal_vectors(specialist_vecs, name="specialist_vecs")
    if len(base_vec) != dim:
        raise ValueError(
            f"Dimensión incompatible entre 'base_vec' ({len(base_vec)}) y 'specialist_vecs' ({dim})."
        )
    d_val, _, _ = _validate_ties_params(density)
    resolved_scales = _resolve_nonneg_scales(len(specialist_vecs), scales)
    base = [float(x) for x in base_vec]
    deltas = [[float(spec[j]) - base[j] for j in range(dim)] for spec in specialist_vecs]
    return _ties_from_deltas_arrays(base, deltas, resolved_scales, d_val)


def dare_ties_merge_arrays(
    base_vec: Sequence[float],
    specialist_vecs: Sequence[Sequence[float]],
    scales: Optional[Sequence[float]] = None,
    density: float = 0.5,
    drop_rate: float = 0.3,
    seed: int = 42,
) -> List[float]:
    """Fusión DARE-TIES: máscara Bernoulli(1 - drop_rate) con reescalado 1/(1 - drop_rate) + TIES."""
    if len(base_vec) == 0:
        raise ValueError("El vector 'base_vec' no puede estar vacío.")
    dim = _validate_non_empty_equal_vectors(specialist_vecs, name="specialist_vecs")
    if len(base_vec) != dim:
        raise ValueError(
            f"Dimensión incompatible entre 'base_vec' ({len(base_vec)}) y 'specialist_vecs' ({dim})."
        )
    d_val, dr_val, seed_val = _validate_ties_params(density, drop_rate=drop_rate, seed=seed)
    assert dr_val is not None
    resolved_scales = _resolve_nonneg_scales(len(specialist_vecs), scales)
    base = [float(x) for x in base_vec]
    deltas = [[float(spec[j]) - base[j] for j in range(dim)] for spec in specialist_vecs]
    if dr_val > 0.0:
        keep = 1.0 - dr_val
        rng = random.Random(seed_val)
        for delta in deltas:
            for j in range(dim):
                delta[j] = (delta[j] / keep) if rng.random() < keep else 0.0
    return _ties_from_deltas_arrays(base, deltas, resolved_scales, d_val)


def _remove_stale_chunks(file_path: str) -> None:
    for old in glob.glob(file_path + ".part*"):
        if os.path.isfile(old):
            os.remove(old)


def write_chunks(file_path: str, chunk_mb: int = 50) -> int:
    """Divide un archivo en partes .partN <= chunk_mb MB en streaming."""
    if chunk_mb <= 0:
        raise ValueError(f"chunk_mb debe ser > 0 (recibido: {chunk_mb}).")
    _remove_stale_chunks(file_path)

    chunk_bytes = int(chunk_mb) * 1024 * 1024
    idx = 0
    with open(file_path, "rb") as src:
        while True:
            first = src.read(min(chunk_bytes, _CHUNK_BUF_BYTES))
            if not first:
                break
            part_path = f"{file_path}.part{idx}"
            remaining = chunk_bytes - len(first)
            with open(part_path, "wb") as dst:
                dst.write(first)
                while remaining > 0:
                    buf = src.read(min(remaining, _CHUNK_BUF_BYTES))
                    if not buf:
                        break
                    dst.write(buf)
                    remaining -= len(buf)
            idx += 1
    return idx


def _extract_checkpoint(obj: Any, path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not isinstance(obj, dict):
        raise ValueError(f"Formato de checkpoint inválido en '{path}': se esperaba dict.")
    if "model" in obj:
        raw_cfg = obj.get("config", {})
        state = obj["model"]
    else:
        raw_cfg = {}
        state = obj
    if not isinstance(state, dict) or not state:
        raise ValueError(f"State dict vacío o inválido en '{path}'.")
    if is_dataclass(raw_cfg):
        cfg = asdict(raw_cfg)
    elif isinstance(raw_cfg, dict):
        cfg = dict(raw_cfg)
    else:
        cfg = {}
    return cfg, state


def _validate_state_dicts(
    ref_state: Dict[str, Any],
    other_states: Sequence[Dict[str, Any]],
    ref_label: str,
    other_labels: Sequence[str],
) -> None:
    ref_keys = set(ref_state.keys())
    for label, state in zip(other_labels, other_states):
        cur_keys = set(state.keys())
        if cur_keys != ref_keys:
            missing = sorted(ref_keys - cur_keys)
            extra = sorted(cur_keys - ref_keys)
            raise ValueError(
                f"Las claves de '{label}' no coinciden con '{ref_label}'. "
                f"Faltantes: {missing[:5]}, Extra: {extra[:5]}."
            )
        for key in ref_state:
            if state[key].shape != ref_state[key].shape:
                raise ValueError(
                    f"Shape incompatible para '{key}' entre '{ref_label}' "
                    f"({tuple(ref_state[key].shape)}) y '{label}' ({tuple(state[key].shape)})."
                )


def _merge_tensor_linear(tensors: Sequence[Any], norm_weights: Sequence[float], torch_mod: Any) -> Any:
    acc = torch_mod.zeros_like(tensors[0], dtype=torch_mod.float32, device="cpu")
    for w, t in zip(norm_weights, tensors):
        acc.add_(t.detach().to(dtype=torch_mod.float32, device="cpu"), alpha=w)
    return acc


def _merge_tensor_slerp(
    t0: Any,
    t1: Any,
    t: float,
    torch_mod: Any,
    dot_threshold: float = 0.9995,
) -> Any:
    a = t0.detach().to(dtype=torch_mod.float32, device="cpu")
    b = t1.detach().to(dtype=torch_mod.float32, device="cpu")
    if t == 0.0:
        return a.clone()
    if t == 1.0:
        return b.clone()
    if a.numel() == 0:
        return a.clone()

    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    norm0 = float(torch_mod.linalg.vector_norm(a_flat).item())
    norm1 = float(torch_mod.linalg.vector_norm(b_flat).item())
    if norm0 <= _NORM_EPS or norm1 <= _NORM_EPS:
        return (1.0 - t) * a + t * b

    u0 = a_flat / norm0
    u1 = b_flat / norm1
    dot = max(-1.0, min(1.0, float(torch_mod.dot(u0, u1).item())))
    if abs(dot) > dot_threshold:
        return (1.0 - t) * a + t * b

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if sin_theta_0 <= _NORM_EPS:
        return (1.0 - t) * a + t * b

    theta_t = theta_0 * t
    s0 = math.sin(theta_0 - theta_t) / sin_theta_0
    s1 = math.sin(theta_t) / sin_theta_0
    target_norm = (1.0 - t) * norm0 + t * norm1
    return (target_norm * (s0 * u0 + s1 * u1)).reshape(a.shape)


def _merge_tensor_task_arithmetic(
    base_t: Any,
    spec_tensors: Sequence[Any],
    scales: Sequence[float],
    torch_mod: Any,
) -> Any:
    base_f32 = base_t.detach().to(dtype=torch_mod.float32, device="cpu")
    acc = base_f32.clone()
    for sc, spec_t in zip(scales, spec_tensors):
        spec_f32 = spec_t.detach().to(dtype=torch_mod.float32, device="cpu")
        acc.add_(spec_f32 - base_f32, alpha=sc)
    return acc


def _merge_tensor_ties_torch(
    base_t: Any,
    spec_tensors: Sequence[Any],
    scales: Sequence[float],
    density: float,
    torch_mod: Any,
    drop_rate: float = 0.0,
    generator: Optional[Any] = None,
) -> Any:
    base_f32 = base_t.detach().to(dtype=torch_mod.float32, device="cpu")
    n = base_f32.numel()
    if n == 0:
        return base_f32.clone()

    k = max(1, min(n, int(round(density * n))))
    keep = 1.0 - drop_rate
    deltas = []
    for spec_t in spec_tensors:
        d = spec_t.detach().to(dtype=torch_mod.float32, device="cpu") - base_f32
        if drop_rate > 0.0:
            mask = torch_mod.rand(d.shape, generator=generator, dtype=torch_mod.float32) < keep
            d = torch_mod.where(mask, d / keep, torch_mod.zeros_like(d))
        if k < n:
            flat = d.reshape(-1)
            _, keep_idx = torch_mod.topk(flat.abs(), k, sorted=False)
            trimmed_flat = torch_mod.zeros_like(flat)
            trimmed_flat[keep_idx] = flat[keep_idx]
            d = trimmed_flat.reshape(d.shape)
        deltas.append(d)

    stacked = torch_mod.stack(deltas, dim=0)
    scales_t = torch_mod.tensor(scales, dtype=torch_mod.float32).view((-1,) + (1,) * base_f32.ndim)
    weighted = stacked * scales_t
    pos_mass = torch_mod.clamp(weighted, min=0.0).sum(dim=0)
    neg_mass = torch_mod.clamp(-weighted, min=0.0).sum(dim=0)
    has_vote = (pos_mass > 0.0) | (neg_mass > 0.0)
    elect_pos = pos_mass >= neg_mass
    agree = torch_mod.where(elect_pos.unsqueeze(0), stacked > 0.0, stacked < 0.0) & has_vote.unsqueeze(0)
    num = torch_mod.where(agree, weighted, torch_mod.zeros_like(stacked)).sum(dim=0)
    den = torch_mod.where(agree, scales_t, torch_mod.zeros_like(stacked)).sum(dim=0)
    merged_delta = torch_mod.where(den > 0.0, num / den.clamp_min(1e-12), torch_mod.zeros_like(base_f32))
    return base_f32 + merged_delta


def _dare_spec_rng(
    np_mod: Any,
    seed: int,
    tensor_idx: int,
    spec_idx: int,
) -> Any:
    ss = np_mod.random.SeedSequence([int(seed) & 0xFFFFFFFFFFFFFFFF, int(tensor_idx), int(spec_idx)])
    return np_mod.random.default_rng(ss)


def _merge_tensor_ties_numpy(
    base_arr: Any,
    spec_arrays: Sequence[Any],
    scales: Sequence[float],
    density: float,
    np_mod: Any,
    drop_rate: float = 0.0,
    rng: Optional[Any] = None,
    seed: Optional[int] = None,
    tensor_idx: int = 0,
) -> Any:
    b32 = base_arr.astype(np_mod.float32, copy=True)
    orig_shape = b32.shape
    n = int(b32.size)
    if n == 0:
        return b32

    b32_flat = b32.reshape(-1)
    k = max(1, min(n, int(round(density * n))))
    keep = 1.0 - drop_rate
    keep_f32 = np_mod.float32(keep)

    spec_seeds: Optional[List[int]] = None
    if drop_rate > 0.0 and seed is None:
        if rng is None:
            raise ValueError("Se requiere 'seed' o 'rng' cuando drop_rate > 0.")
        spec_seeds = [int(rng.integers(0, 2**63)) for _ in range(len(spec_arrays))]

    def _trimmed_delta(st: Any, spec_idx: int) -> Any:
        d_flat = st.astype(np_mod.float32, copy=True).reshape(-1)
        d_flat -= b32_flat
        if drop_rate > 0.0:
            if seed is not None:
                spec_rng = _dare_spec_rng(np_mod, seed, tensor_idx, spec_idx)
            else:
                assert spec_seeds is not None
                spec_rng = np_mod.random.default_rng(spec_seeds[spec_idx])
            mask = spec_rng.random(size=n, dtype=np_mod.float32) < keep_f32
            d_flat[~mask] = np_mod.float32(0.0)
            d_flat /= keep_f32
            del mask
        if k < n:
            keep_idx = np_mod.argpartition(np_mod.abs(d_flat), -k)[-k:]
            keep_vals = d_flat[keep_idx]
            d_flat.fill(0.0)
            d_flat[keep_idx] = keep_vals
        return d_flat

    pos_mass = np_mod.zeros(n, dtype=np_mod.float32)
    neg_mass = np_mod.zeros(n, dtype=np_mod.float32)
    for spec_idx, (sc, st) in enumerate(zip(scales, spec_arrays)):
        sc_f32 = np_mod.float32(sc)
        if sc_f32 == 0.0:
            continue
        d_flat = _trimmed_delta(st, spec_idx)
        d_flat *= sc_f32
        pos_mask = d_flat > 0.0
        pos_mass[pos_mask] += d_flat[pos_mask]
        neg_mask = d_flat < 0.0
        neg_mass[neg_mask] -= d_flat[neg_mask]
        del d_flat, pos_mask, neg_mask

    has_vote = (pos_mass > 0.0) | (neg_mass > 0.0)
    elect_pos = pos_mass >= neg_mass
    del pos_mass, neg_mass

    num = np_mod.zeros(n, dtype=np_mod.float32)
    den = np_mod.zeros(n, dtype=np_mod.float32)
    for spec_idx, (sc, st) in enumerate(zip(scales, spec_arrays)):
        sc_f32 = np_mod.float32(sc)
        if sc_f32 == 0.0:
            continue
        d_flat = _trimmed_delta(st, spec_idx)
        agree = np_mod.where(elect_pos, d_flat > 0.0, d_flat < 0.0) & has_vote
        num[agree] += sc_f32 * d_flat[agree]
        den[agree] += sc_f32
        del d_flat, agree

    del has_vote, elect_pos
    safe_den = np_mod.where(
        den > 0.0, np_mod.maximum(den, np_mod.float32(1e-12)), np_mod.float32(1.0)
    )
    merged_delta = np_mod.where(den > 0.0, num / safe_den, np_mod.float32(0.0))
    del num, den, safe_den
    b32_flat += merged_delta
    return b32_flat.reshape(orig_shape)


def _dumps_p2_nomemo(obj: Any) -> bytes:
    bio = io.BytesIO()
    p = pickle._Pickler(bio, protocol=2)
    p.fast = True
    p.dump(obj)
    raw = bio.getvalue()
    return raw[2:-1]


def write_pt_without_torch(
    path: str,
    cfg: Dict[str, Any],
    state: Dict[str, Any],
    merge_info: Optional[Dict[str, Any]] = None,
) -> None:
    """Guarda un checkpoint .pt formato ZIP de PyTorch usando solo stdlib + numpy (float16)."""
    import numpy as np

    dtype_storage = {
        np.dtype("float16"): "HalfStorage",
        np.dtype("float32"): "FloatStorage",
        np.dtype("float64"): "DoubleStorage",
        np.dtype("int32"): "IntStorage",
        np.dtype("int64"): "LongStorage",
        np.dtype("uint8"): "ByteStorage",
        np.dtype("int8"): "CharStorage",
        np.dtype("bool"): "BoolStorage",
    }

    buf = bytearray(b"\x80\x02}(")
    buf += _dumps_p2_nomemo("config")
    buf += _dumps_p2_nomemo(dict(cfg))
    if merge_info is not None:
        buf += _dumps_p2_nomemo("merge_info")
        buf += _dumps_p2_nomemo(dict(merge_info))
    buf += _dumps_p2_nomemo("model")
    buf += b"}("

    key_idx = 0
    embed_key_info: Optional[Tuple[str, str, int, np.ndarray]] = None

    out_str = os.fspath(path)
    out_dir = os.path.dirname(os.path.abspath(out_str))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    arc_root = os.path.splitext(os.path.basename(out_str))[0] or "archive"
    tmp_path = out_str + ".tmp"

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for name, raw_arr in state.items():
                arr = np.asarray(raw_arr)
                if np.issubdtype(arr.dtype, np.floating) and arr.dtype != np.float16:
                    arr = arr.astype(np.float16)
                arr = np.ascontiguousarray(arr)
                storage_name = dtype_storage.get(arr.dtype)
                if storage_name is None:
                    arr = np.ascontiguousarray(arr.astype(np.float16))
                    storage_name = "HalfStorage"

                reused = False
                if (
                    name == "lm_head.weight"
                    and embed_key_info is not None
                    and arr.shape == embed_key_info[3].shape
                    and arr.dtype == embed_key_info[3].dtype
                    and np.array_equal(arr, embed_key_info[3])
                ):
                    s_key, storage_name, numel, _ = embed_key_info
                    reused = True

                if not reused:
                    s_key = str(key_idx)
                    key_idx += 1
                    numel = int(arr.size)
                    zf.writestr(f"{arc_root}/data/{s_key}", arr.tobytes())
                    if name == "embed_tokens.weight":
                        embed_key_info = (s_key, storage_name, numel, arr)

                if name == "lm_head.weight":
                    embed_key_info = None

                buf += _dumps_p2_nomemo(str(name))
                buf += b"ctorch._utils\n_rebuild_tensor_v2\n("
                buf += b"(" + _dumps_p2_nomemo("storage")
                buf += b"c" + f"torch\n{storage_name}\n".encode("ascii")
                buf += _dumps_p2_nomemo(s_key)
                buf += _dumps_p2_nomemo("cpu")
                buf += b"J" + struct.pack("<i", numel)
                buf += b"tQ"
                buf += b"K\x00"
                buf += _dumps_p2_nomemo(tuple(int(d) for d in arr.shape))
                strides = []
                acc = 1
                for d in reversed(arr.shape):
                    strides.append(acc)
                    acc *= int(d)
                strides.reverse()
                buf += _dumps_p2_nomemo(tuple(strides))
                buf += b"\x89N"
                buf += b"tR"

            buf += b"uu."
            zf.writestr(f"{arc_root}/data.pkl", bytes(buf))
            zf.writestr(f"{arc_root}/byteorder", b"little")
            zf.writestr(f"{arc_root}/version", b"3\n")
        os.replace(tmp_path, out_str)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def merge_checkpoints_numpy(
    method: str,
    ckpt_paths: Sequence[str],
    out_path: str,
    base_path: Optional[str] = None,
    weights: Optional[Sequence[float]] = None,
    scales: Optional[Sequence[float]] = None,
    t: float = 0.5,
    chunk_mb: int = 50,
    density: float = 0.5,
    drop_rate: float = 0.3,
    seed: int = 42,
) -> str:
    """Fusiona checkpoints (.pt o .safetensors) en float32 usando solo NumPy (sin PyTorch)."""
    import numpy as np
    from .numpy_engine import load_checkpoint_without_torch

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Método '{method}' no soportado. Usa uno de: {SUPPORTED_METHODS}.")
    if chunk_mb < 0:
        raise ValueError(f"chunk_mb debe ser >= 0 (recibido: {chunk_mb}).")

    paths = [os.fspath(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("Se requiere al menos un checkpoint en 'ckpt_paths'.")

    norm_weights: Optional[List[float]] = None
    resolved_scales: Optional[List[float]] = None
    t_val = float(t)
    density_val: Optional[float] = None
    drop_val: Optional[float] = None
    seed_val: Optional[int] = None

    if method == "linear":
        norm_weights = _normalize_weights(len(paths), weights)
    elif method == "slerp":
        if len(paths) != 2:
            raise ValueError(f"El método 'slerp' requiere exactamente 2 checkpoints (recibidos: {len(paths)}).")
        if not math.isfinite(t_val):
            raise ValueError(f"El parámetro 't' debe ser finito (recibido: {t}).")
    elif method == "task_arithmetic":
        if not base_path:
            raise ValueError("El método 'task_arithmetic' requiere 'base_path' (--base).")
        resolved_scales = _resolve_scales(len(paths), scales)
    elif method in ("ties", "dare_ties"):
        if not base_path:
            raise ValueError(f"El método '{method}' requiere 'base_path' (--base).")
        density_val, drop_val, seed_val = _validate_ties_params(
            density, drop_rate=(drop_rate if method == "dare_ties" else None), seed=seed
        )
        resolved_scales = _resolve_nonneg_scales(len(paths), scales)

    loaded = [load_checkpoint_without_torch(p) for p in paths]
    configs = [item[0] for item in loaded]
    states = [item[1] for item in loaded]

    base_state: Optional[Dict[str, np.ndarray]] = None
    if method in ("task_arithmetic", "ties", "dare_ties"):
        base_str = os.fspath(base_path)
        base_cfg, base_state = load_checkpoint_without_torch(base_str)
        _validate_state_dicts(base_state, states, base_str, paths)
        out_cfg = base_cfg or next((c for c in configs if c), {})
        ref_state = base_state
    else:
        _validate_state_dicts(states[0], states[1:], paths[0], paths[1:])
        out_cfg = next((c for c in configs if c), {})
        ref_state = states[0]

    del loaded
    keys = list(ref_state.keys())
    merged_state: Dict[str, np.ndarray] = {}
    for tensor_idx, key in enumerate(keys):
        ref_arr = ref_state[key]
        if not np.issubdtype(ref_arr.dtype, np.floating):
            merged_state[key] = ref_arr.copy()
        else:
            if method == "linear":
                assert norm_weights is not None
                acc = np.zeros(ref_arr.shape, dtype=np.float32)
                for w, st in zip(norm_weights, states):
                    acc += float(w) * st[key].astype(np.float32)
                merged_f32 = acc
            elif method == "slerp":
                a = states[0][key].astype(np.float32)
                b = states[1][key].astype(np.float32)
                if t_val == 0.0:
                    merged_f32 = a.copy()
                elif t_val == 1.0:
                    merged_f32 = b.copy()
                elif a.size == 0:
                    merged_f32 = a.copy()
                else:
                    af = a.reshape(-1)
                    bf = b.reshape(-1)
                    n0 = float(np.linalg.norm(af))
                    n1 = float(np.linalg.norm(bf))
                    if n0 <= _NORM_EPS or n1 <= _NORM_EPS:
                        merged_f32 = (1.0 - t_val) * a + t_val * b
                    else:
                        u0 = af / n0
                        u1 = bf / n1
                        dot = max(-1.0, min(1.0, float(np.dot(u0, u1))))
                        if abs(dot) > 0.9995:
                            merged_f32 = (1.0 - t_val) * a + t_val * b
                        else:
                            th0 = math.acos(dot)
                            sin0 = math.sin(th0)
                            if sin0 <= _NORM_EPS:
                                merged_f32 = (1.0 - t_val) * a + t_val * b
                            else:
                                tht = th0 * t_val
                                s0 = math.sin(th0 - tht) / sin0
                                s1 = math.sin(tht) / sin0
                                tn = (1.0 - t_val) * n0 + t_val * n1
                                merged_f32 = (tn * (s0 * u0 + s1 * u1)).reshape(a.shape)
            elif method == "task_arithmetic":
                assert base_state is not None and resolved_scales is not None
                b32 = base_state[key].astype(np.float32)
                acc = b32.copy()
                for sc, st in zip(resolved_scales, states):
                    acc += float(sc) * (st[key].astype(np.float32) - b32)
                merged_f32 = acc
            else:
                assert base_state is not None and resolved_scales is not None and density_val is not None
                merged_f32 = _merge_tensor_ties_numpy(
                    base_state[key],
                    [st[key] for st in states],
                    resolved_scales,
                    density=density_val,
                    np_mod=np,
                    drop_rate=drop_val or 0.0,
                    seed=seed_val if seed_val is not None else 42,
                    tensor_idx=tensor_idx,
                )

            merged_state[key] = merged_f32.astype(np.float16)

        for st in states:
            st.pop(key, None)
        if base_state is not None:
            base_state.pop(key, None)

    out_str = os.fspath(out_path)
    merge_info = {
        "method": method,
        "ckpt_paths": paths,
        "base_path": os.fspath(base_path) if base_path else None,
        "weights": norm_weights,
        "scales": resolved_scales,
        "t": t_val if method == "slerp" else None,
        "density": density_val if method in ("ties", "dare_ties") else None,
        "drop_rate": drop_val if method == "dare_ties" else None,
        "seed": seed_val if method == "dare_ties" else None,
        "num_tensors": len(merged_state),
        "engine": "numpy",
    }
    write_pt_without_torch(out_str, out_cfg, merged_state, merge_info=merge_info)
    if chunk_mb > 0:
        num_parts = write_chunks(out_str, chunk_mb=chunk_mb)
        print(
            f">>> Modelo fusionado NumPy ({method}) guardado en {out_str} ({num_parts} parte(s) <= {chunk_mb} MB)",
            flush=True,
        )
    else:
        _remove_stale_chunks(out_str)
        print(
            f">>> Modelo fusionado NumPy ({method}) guardado en {out_str} sin partes .partN (chunk_mb=0)",
            flush=True,
        )
    return out_str


def merge_checkpoints(
    method: str,
    ckpt_paths: Sequence[str],
    out_path: str,
    base_path: Optional[str] = None,
    weights: Optional[Sequence[float]] = None,
    scales: Optional[Sequence[float]] = None,
    t: float = 0.5,
    chunk_mb: int = 50,
    density: float = 0.5,
    drop_rate: float = 0.3,
    seed: int = 42,
) -> str:
    """Fusiona checkpoints PyTorch en float32, guarda en float16 y exporta partes <= chunk_mb MB."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Método '{method}' no soportado. Usa uno de: {SUPPORTED_METHODS}.")
    if chunk_mb < 0:
        raise ValueError(f"chunk_mb debe ser >= 0 (recibido: {chunk_mb}).")

    paths = [os.fspath(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("Se requiere al menos un checkpoint en 'ckpt_paths'.")

    norm_weights: Optional[List[float]] = None
    resolved_scales: Optional[List[float]] = None
    t_val = float(t)
    density_val: Optional[float] = None
    drop_val: Optional[float] = None
    seed_val: Optional[int] = None

    if method == "linear":
        norm_weights = _normalize_weights(len(paths), weights)
    elif method == "slerp":
        if len(paths) != 2:
            raise ValueError(f"El método 'slerp' requiere exactamente 2 checkpoints (recibidos: {len(paths)}).")
        if not math.isfinite(t_val):
            raise ValueError(f"El parámetro 't' debe ser finito (recibido: {t}).")
    elif method == "task_arithmetic":
        if not base_path:
            raise ValueError("El método 'task_arithmetic' requiere 'base_path' (--base).")
        resolved_scales = _resolve_scales(len(paths), scales)
    elif method in ("ties", "dare_ties"):
        if not base_path:
            raise ValueError(f"El método '{method}' requiere 'base_path' (--base).")
        density_val, drop_val, seed_val = _validate_ties_params(
            density, drop_rate=(drop_rate if method == "dare_ties" else None), seed=seed
        )
        resolved_scales = _resolve_nonneg_scales(len(paths), scales)

    if importlib.util.find_spec("torch") is None:
        return merge_checkpoints_numpy(
            method=method,
            ckpt_paths=ckpt_paths,
            out_path=out_path,
            base_path=base_path,
            weights=weights,
            scales=scales,
            t=t,
            chunk_mb=chunk_mb,
            density=density,
            drop_rate=drop_rate,
            seed=seed,
        )

    import torch

    def _load_torch_or_safetensors(path_str: str):
        if path_str.lower().endswith(".safetensors"):
            from .safetensors_io import load_safetensors

            cfg_sf, st_np = load_safetensors(path_str)
            return cfg_sf, {k: torch.from_numpy(v.copy()) for k, v in st_np.items()}
        return _extract_checkpoint(torch.load(path_str, map_location="cpu", weights_only=True), path_str)

    loaded = [_load_torch_or_safetensors(p) for p in paths]
    configs = [item[0] for item in loaded]
    states = [item[1] for item in loaded]

    base_state: Optional[Dict[str, Any]] = None
    if method in ("task_arithmetic", "ties", "dare_ties"):
        base_str = os.fspath(base_path)
        base_cfg, base_state = _load_torch_or_safetensors(base_str)
        _validate_state_dicts(base_state, states, base_str, paths)
        out_cfg = base_cfg or next((c for c in configs if c), {})
        ref_state = base_state
    else:
        _validate_state_dicts(states[0], states[1:], paths[0], paths[1:])
        out_cfg = next((c for c in configs if c), {})
        ref_state = states[0]

    gen = torch.Generator(device="cpu").manual_seed(seed_val) if (method == "dare_ties" and seed_val is not None) else None
    merged_state: Dict[str, Any] = {}
    with torch.no_grad():
        for key, ref_tensor in ref_state.items():
            if not ref_tensor.is_floating_point():
                merged_state[key] = ref_tensor.detach().cpu().clone()
                continue

            if method == "linear":
                assert norm_weights is not None
                merged_f32 = _merge_tensor_linear([st[key] for st in states], norm_weights, torch)
            elif method == "slerp":
                merged_f32 = _merge_tensor_slerp(states[0][key], states[1][key], t_val, torch)
            elif method == "task_arithmetic":
                assert base_state is not None and resolved_scales is not None
                merged_f32 = _merge_tensor_task_arithmetic(
                    base_state[key], [st[key] for st in states], resolved_scales, torch
                )
            else:
                assert base_state is not None and resolved_scales is not None and density_val is not None
                merged_f32 = _merge_tensor_ties_torch(
                    base_state[key],
                    [st[key] for st in states],
                    resolved_scales,
                    density=density_val,
                    torch_mod=torch,
                    drop_rate=drop_val or 0.0,
                    generator=gen,
                )
            merged_state[key] = merged_f32.to(dtype=torch.float16, device="cpu")

    out_str = os.fspath(out_path)
    parent = os.path.dirname(os.path.abspath(out_str))
    if parent:
        os.makedirs(parent, exist_ok=True)

    merge_info = {
        "method": method,
        "ckpt_paths": paths,
        "base_path": os.fspath(base_path) if base_path else None,
        "weights": norm_weights,
        "scales": resolved_scales,
        "t": t_val if method == "slerp" else None,
        "density": density_val if method in ("ties", "dare_ties") else None,
        "drop_rate": drop_val if method == "dare_ties" else None,
        "seed": seed_val if method == "dare_ties" else None,
        "num_tensors": len(merged_state),
    }
    torch.save({"config": out_cfg, "model": merged_state, "merge_info": merge_info}, out_str)
    if chunk_mb > 0:
        num_parts = write_chunks(out_str, chunk_mb=chunk_mb)
        print(f">>> Modelo fusionado ({method}) guardado en {out_str} ({num_parts} parte(s) <= {chunk_mb} MB)", flush=True)
    else:
        _remove_stale_chunks(out_str)
        print(
            f">>> Modelo fusionado ({method}) guardado en {out_str} sin partes .partN (chunk_mb=0)",
            flush=True,
        )
    return out_str


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fusión de modelos MiLLM (Linear Soup, SLERP, Task Arithmetic, TIES, DARE-TIES)."
    )
    parser.add_argument(
        "--method",
        choices=list(SUPPORTED_METHODS),
        default="linear",
        help="Método de fusión de pesos.",
    )
    parser.add_argument(
        "--ckpts",
        nargs="+",
        required=True,
        help="Checkpoints a fusionar (o especialistas en task_arithmetic/ties/dare_ties).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Ruta de salida para el checkpoint fusionado (.pt).",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Checkpoint base (requerido para task_arithmetic, ties y dare_ties).",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Pesos para linear merge (se normalizan a suma 1.0).",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Escalas para especialistas: en task_arithmetic escala la suma de task vectors; "
            "en ties/dare_ties pondera tanto el voto de signo como la media disjunta (>= 0)."
        ),
    )
    parser.add_argument(
        "--t",
        type=float,
        default=0.5,
        help="Factor de interpolación SLERP (0.0 = primer ckpt, 1.0 = segundo ckpt).",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.5,
        help="Fracción top-k de magnitud a conservar en TIES/DARE-TIES (0 < density <= 1).",
    )
    parser.add_argument(
        "--drop_rate",
        type=float,
        default=0.3,
        help="Tasa de descarte Bernoulli en DARE-TIES antes de reescalar (0 <= drop_rate < 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla RNG para DARE-TIES.",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=50,
        help="Tamaño máximo en MB para los fragmentos .partN (0 = solo .pt, sin partes).",
    )
    args, _ = parser.parse_known_args(argv)
    merge_checkpoints(
        method=args.method,
        ckpt_paths=args.ckpts,
        out_path=args.out,
        base_path=args.base,
        weights=args.weights,
        scales=args.scales,
        t=args.t,
        chunk_mb=args.chunk_mb,
        density=args.density,
        drop_rate=args.drop_rate,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
