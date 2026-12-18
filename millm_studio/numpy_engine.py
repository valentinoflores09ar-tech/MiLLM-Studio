"""Motor de inferencia 100 % en NumPy (sin PyTorch) para ejecutar checkpoints MiLLM .pt offline en CPU."""

from collections import OrderedDict
import io
import math
import os
import pickle
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np


class _BFloat16StorageMarker:
    """Marcador liviano para reconstruir tensores torch.BFloat16Storage sin PyTorch."""


_ALLOWED_STORAGES: Dict[str, Any] = {
    "HalfStorage": np.float16,
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "BFloat16Storage": _BFloat16StorageMarker,
    "IntStorage": np.int32,
    "LongStorage": np.int64,
    "ByteStorage": np.uint8,
    "CharStorage": np.int8,
    "BoolStorage": np.bool_,
}

# Límites defensivos para checkpoints .pt (evitan consumo excesivo y zip-bombs).
_MAX_PICKLE_BYTES = 64 * 1024 * 1024
_MAX_STORAGE_ENTRY_BYTES = 512 * 1024 * 1024
_MAX_TOTAL_STORAGE_BYTES = 1024 * 1024 * 1024
_MAX_ZIP_ENTRIES = 200_000


def _read_zip_entry_limited(zf: zipfile.ZipFile, name: str, max_bytes: int) -> bytes:
    """Lee una entrada del ZIP con tope en bytes descomprimidos (ignora tamaño declarado)."""
    if max_bytes < 0:
        raise ValueError(f"Límite inválido para la entrada '{name}'.")
    info = zf.getinfo(name)
    if info.file_size > max_bytes:
        raise ValueError(
            f"La entrada '{name}' declara {info.file_size} bytes, supera el límite de {max_bytes}."
        )
    if info.flag_bits & 0x1:
        raise ValueError(f"La entrada '{name}' está cifrada y no está soportada.")
    chunks: List[bytes] = []
    total = 0
    with zf.open(info, "r") as fh:
        while True:
            remaining = max_bytes - total
            block = fh.read(min(1024 * 1024, remaining + 1))
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise ValueError(
                    f"La entrada '{name}' excede el límite descomprimido de {max_bytes} bytes."
                )
            chunks.append(block)
    return b"".join(chunks)


def _rebuild_tensor_v2(
    storage: np.ndarray,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
    requires_grad: bool = False,
    backward_hooks: Optional[Any] = None,
) -> np.ndarray:
    del requires_grad, backward_hooks
    if not isinstance(storage, np.ndarray) or storage.ndim != 1:
        raise ValueError("El almacenamiento del tensor debe ser un arreglo NumPy 1-D.")
    try:
        shape = tuple(int(s) for s in size)
        strides_elems = tuple(int(s) for s in stride)
        offset = int(storage_offset)
    except (TypeError, ValueError) as exc:
        raise ValueError("Metadatos de tensor inválidos.") from exc

    if offset < 0 or offset > storage.size:
        raise ValueError(f"storage_offset fuera de rango: {offset} (tamaño {storage.size}).")
    if len(shape) != len(strides_elems):
        raise ValueError("La cantidad de dimensiones y strides no coincide.")
    if any(dim < 0 for dim in shape):
        raise ValueError(f"shape contiene dimensiones negativas: {shape!r}.")
    if any(st < 0 for st in strides_elems):
        raise ValueError(f"stride negativo rechazado: {strides_elems!r}.")

    if not shape:
        if storage.size == 0:
            raise ValueError("No se puede leer un escalar de un almacenamiento vacío.")
        if offset >= storage.size:
            raise ValueError(f"storage_offset fuera de rango para escalar: {offset}.")
        return np.asarray(storage[offset])

    if any(dim == 0 for dim in shape):
        if offset > storage.size:
            raise ValueError(f"storage_offset fuera de rango: {offset}.")
        return storage[offset:offset].reshape(shape)

    expected_elems = 1
    for dim in shape:
        expected_elems *= dim
        if expected_elems > storage.size:
            raise ValueError(
                f"El tensor solicitado ({shape!r}) excede el almacenamiento de {storage.size} elementos."
            )

    # Validación de límites para cualquier vista (contigua o con strides arbitrarios).
    max_index = offset
    for dim, st in zip(shape, strides_elems):
        max_index += (dim - 1) * st
        if max_index >= storage.size:
            raise ValueError(
                f"Vista de tensor fuera de rango (offset={offset}, shape={shape!r}, "
                f"strides={strides_elems!r}, storage={storage.size})."
            )

    # Ruta rápida contigua en C-order sin copiar cuando comparte almacenamiento (ej. tied weights)
    expected_stride = []
    acc = 1
    for dim in reversed(shape):
        expected_stride.append(acc)
        acc *= dim
    expected_stride.reverse()

    if strides_elems == tuple(expected_stride):
        return storage[offset : offset + expected_elems].reshape(shape)

    itemsize = storage.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(
        storage[offset:],
        shape=shape,
        strides=tuple(s * itemsize for s in strides_elems),
        writeable=False,
    )
    return np.ascontiguousarray(view)


class RestrictedTorchUnpickler(pickle.Unpickler):
    """Unpickler seguro: solo permite estructuras OrderedDict y tensores estándar de PyTorch."""

    def __init__(
        self,
        file_obj: io.BufferedIOBase,
        persistent_loader: Callable[[Any], Any],
    ):
        super().__init__(file_obj)
        self._persistent_loader = persistent_loader

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in _ALLOWED_STORAGES:
            return _ALLOWED_STORAGES[name]
        raise pickle.UnpicklingError(
            f"Clase no permitida en checkpoint .pt: '{module}.{name}'."
        )

    def persistent_load(self, pid: Any) -> Any:
        return self._persistent_loader(pid)


def _decode_storage_bytes(raw: bytes, storage_type: Any, byteorder_char: str) -> np.ndarray:
    if byteorder_char not in ("<", ">"):
        raise pickle.UnpicklingError(f"Byteorder inválido en checkpoint: {byteorder_char!r}.")
    if storage_type is _BFloat16StorageMarker:
        if len(raw) % 2 != 0:
            raise ValueError("Almacenamiento BFloat16 con longitud impar.")
        u16 = np.frombuffer(raw, dtype=np.dtype(f"{byteorder_char}u2"))
        return (u16.astype(np.uint32) << 16).view(np.float32)
    allowed_types = tuple(v for v in _ALLOWED_STORAGES.values() if v is not _BFloat16StorageMarker)
    if not (isinstance(storage_type, type) and storage_type in allowed_types):
        raise pickle.UnpicklingError(f"Tipo de almacenamiento no permitido: {storage_type!r}.")
    dt = np.dtype(storage_type)
    if len(raw) % dt.itemsize != 0:
        raise ValueError("Almacenamiento con longitud incompatible con su tipo.")
    dt = dt.newbyteorder(byteorder_char)
    return np.frombuffer(raw, dtype=dt).copy()


def load_pt_without_torch(path: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Carga (config_dict, state_dict_numpy) desde un archivo .pt ZIP de PyTorch sin importar torch."""
    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"El archivo '{path}' no es un ZIP/checkpoint .pt válido.") from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_ENTRIES:
            raise ValueError(
                f"El checkpoint contiene {len(infos)} entradas, supera el límite de {_MAX_ZIP_ENTRIES}."
            )
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("El checkpoint ZIP contiene entradas duplicadas.")
        pkl_matches = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_matches:
            raise ValueError(
                f"El archivo '{path}' no es un checkpoint ZIP válido de PyTorch (falta data.pkl)."
            )
        pkl_name = pkl_matches[0]
        prefix = pkl_name[: -len("data.pkl")]

        byteorder_char = "<"
        bo_name = f"{prefix}byteorder"
        if bo_name in names:
            bo_text = (
                _read_zip_entry_limited(zf, bo_name, 64)
                .decode("ascii", errors="ignore")
                .strip()
                .lower()
            )
            if bo_text == "big":
                byteorder_char = ">"

        storage_cache: Dict[Tuple[Any, str], np.ndarray] = {}
        total_storage_bytes = [0]

        def persistent_load(pid: Any) -> np.ndarray:
            if not isinstance(pid, tuple) or len(pid) < 4 or pid[0] != "storage":
                raise pickle.UnpicklingError(f"Persistent ID inválido en .pt: {pid!r}")
            storage_type, key = pid[1], str(pid[2])
            cache_key = (storage_type, key)
            if cache_key not in storage_cache:
                data_entry = f"{prefix}data/{key}"
                if data_entry not in names:
                    raise FileNotFoundError(f"Falta almacenamiento '{data_entry}' dentro de '{path}'.")
                raw = _read_zip_entry_limited(zf, data_entry, _MAX_STORAGE_ENTRY_BYTES)
                total_storage_bytes[0] += len(raw)
                if total_storage_bytes[0] > _MAX_TOTAL_STORAGE_BYTES:
                    raise ValueError(
                        "Los almacenamientos del checkpoint superan el límite total "
                        f"de {_MAX_TOTAL_STORAGE_BYTES} bytes."
                    )
                storage_cache[cache_key] = _decode_storage_bytes(raw, storage_type, byteorder_char)
            return storage_cache[cache_key]

        raw_pkl = _read_zip_entry_limited(zf, pkl_name, _MAX_PICKLE_BYTES)
        unpickler = RestrictedTorchUnpickler(io.BytesIO(raw_pkl), persistent_load)
        payload = unpickler.load()

    if not isinstance(payload, dict):
        raise ValueError("El contenido raíz del checkpoint debe ser un diccionario.")

    if "model" in payload and isinstance(payload["model"], dict):
        cfg = dict(payload.get("config", {}))
        raw_state = payload["model"]
    else:
        cfg = {}
        raw_state = payload

    state: Dict[str, np.ndarray] = {
        str(k): v for k, v in raw_state.items() if isinstance(v, np.ndarray)
    }
    if "use_qk_norm" not in cfg:
        has_qnorm = any(k.endswith(".attn.q_norm.weight") for k in state)
        cfg["use_qk_norm"] = has_qnorm
    return cfg, state


def load_checkpoint_without_torch(path: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Carga (config_dict, state_dict_numpy) desde .safetensors o .pt sin importar torch."""
    file_path = os.fspath(path)
    if file_path.lower().endswith(".safetensors"):
        from .safetensors_io import load_safetensors

        return load_safetensors(file_path)
    return load_pt_without_torch(file_path)


class LinearWeight:
    """Peso lineal (out_features, in_features) en fp32 contiguo o cuantizado simétrico int8."""

    def __init__(self, weight: np.ndarray, quant: str = "fp32", shared_from: Optional["LinearWeight"] = None):
        if quant not in ("fp32", "int8"):
            raise ValueError(f"Modo quant no soportado: {quant!r}. Usa 'fp32' o 'int8'.")
        if not isinstance(weight, np.ndarray) or weight.ndim != 2:
            raise ValueError("LinearWeight requiere una matriz NumPy 2-D.")
        if weight.shape[0] <= 0 or weight.shape[1] <= 0:
            raise ValueError(f"Dimensiones de peso inválidas: {weight.shape!r}.")
        if not (np.issubdtype(weight.dtype, np.floating) or np.issubdtype(weight.dtype, np.integer)):
            raise ValueError(f"Tipo de dato no numérico para peso: {weight.dtype}.")
        self.quant = quant
        self.shape = tuple(weight.shape)

        if shared_from is not None and shared_from.quant == quant:
            if shared_from.shape != self.shape:
                raise ValueError(
                    f"No se puede compartir peso con forma distinta: {shared_from.shape!r} vs {self.shape!r}."
                )
            self.w32 = shared_from.w32
            self.q8 = shared_from.q8
            self.scales = shared_from.scales
            return

        w_f32 = weight if weight.dtype == np.float32 else weight.astype(np.float32)
        if quant == "fp32":
            self.w32: Optional[np.ndarray] = np.ascontiguousarray(w_f32)
            self.q8: Optional[np.ndarray] = None
            self.scales: Optional[np.ndarray] = None
        else:
            row_max = np.max(np.abs(w_f32), axis=1)
            scales = np.maximum(row_max / 127.0, 1e-8).astype(np.float32)
            q8 = np.rint(w_f32 / scales[:, None]).clip(-127, 127).astype(np.int8)
            self.w32 = None
            self.q8 = np.ascontiguousarray(q8)
            self.scales = np.ascontiguousarray(scales)

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """Aplica proyección lineal para vector 1D (in,) o matriz 2D (seq, in)."""
        if self.quant == "fp32":
            assert self.w32 is not None
            if x.ndim == 1:
                return self.w32 @ x
            return x @ self.w32.T

        assert self.q8 is not None and self.scales is not None
        out_features = self.q8.shape[0]
        # En matrices grandes (ej. lm_head 16384x640), procesa por bloques para usar mínima RAM temporal
        block = 2048
        if x.ndim == 1:
            if out_features <= block:
                return (self.q8.astype(np.float32) @ x) * self.scales
            out = np.empty((out_features,), dtype=np.float32)
            for start in range(0, out_features, block):
                end = min(start + block, out_features)
                out[start:end] = (self.q8[start:end].astype(np.float32) @ x) * self.scales[start:end]
            return out

        seq_len = x.shape[0]
        if out_features <= block:
            return (x @ self.q8.astype(np.float32).T) * self.scales[None, :]
        out2d = np.empty((seq_len, out_features), dtype=np.float32)
        for start in range(0, out_features, block):
            end = min(start + block, out_features)
            out2d[:, start:end] = (x @ self.q8[start:end].astype(np.float32).T) * self.scales[None, start:end]
        return out2d

    def gather_rows(self, ids: Sequence[int]) -> np.ndarray:
        idx = np.asarray(ids, dtype=np.int64)
        if self.quant == "fp32":
            assert self.w32 is not None
            return np.ascontiguousarray(self.w32[idx])
        assert self.q8 is not None and self.scales is not None
        return self.q8[idx].astype(np.float32) * self.scales[idx, None]


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x32 = x if x.dtype == np.float32 else x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * inv_rms) * weight


def _precompute_rope(
    head_dim: int,
    max_seq_len: int,
    theta: float,
    scaling_factor: float = 1.0,
    scaling_type: str = "linear",
    original_max_position_embeddings: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(scaling_factor, bool) or not math.isfinite(float(scaling_factor)) or float(scaling_factor) < 1.0:
        raise ValueError(f"rope_scaling_factor debe ser finito y >= 1.0, recibido {scaling_factor!r}.")
    if scaling_type not in ("linear", "yarn"):
        raise ValueError(f"rope_scaling_type debe ser 'linear' o 'yarn', recibido {scaling_type!r}.")
    if original_max_position_embeddings is not None:
        if (
            isinstance(original_max_position_embeddings, bool)
            or not isinstance(original_max_position_embeddings, int)
            or original_max_position_embeddings <= 0
        ):
            raise ValueError(
                f"original_max_position_embeddings debe ser un entero positivo, recibido {original_max_position_embeddings!r}."
            )

    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    t = np.arange(max_seq_len, dtype=np.float32)
    scale = float(scaling_factor)
    if scaling_type == "yarn" and scale > 1.0:
        orig_ctx = (
            float(original_max_position_embeddings)
            if original_max_position_embeddings is not None
            else max(1.0, float(max_seq_len) / scale)
        )
        beta_fast, beta_slow = 32.0, 1.0
        wavelen = (2.0 * math.pi) / inv_freq
        smooth = np.clip((orig_ctx / wavelen - beta_slow) / (beta_fast - beta_slow), 0.0, 1.0).astype(np.float32)
        inv_freq = (np.float32(1.0) - smooth) * (inv_freq / np.float32(scale)) + smooth * inv_freq
        mscale = np.float32(0.1 * math.log(scale) + 1.0)
        freqs = np.outer(t, inv_freq)
        emb = np.concatenate((freqs, freqs), axis=-1)
        return (np.cos(emb) * mscale).astype(np.float32), (np.sin(emb) * mscale).astype(np.float32)

    if scale > 1.0:
        t = t / np.float32(scale)
    freqs = np.outer(t, inv_freq)
    emb = np.concatenate((freqs, freqs), axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    x1, x2 = np.split(x, 2, axis=-1)
    return np.concatenate((-x2, x1), axis=-1)


def _apply_rope(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    start_pos: int,
) -> Tuple[np.ndarray, np.ndarray]:
    seq_len = q.shape[1]
    c = cos[start_pos : start_pos + seq_len][None, :, :]
    s = sin[start_pos : start_pos + seq_len][None, :, :]
    return (q * c + _rotate_half(q) * s), (k * c + _rotate_half(k) * s)


def _silu(x: np.ndarray) -> np.ndarray:
    # Clamp negativo para evitar overflow en exp(-x)
    clamped = np.maximum(x, -80.0)
    return x / (1.0 + np.exp(-clamped))


class _QuantKVCache:
    """Almacenamiento KV-cache simetrico int8 con escala float16 por cabeza y token."""

    def __init__(self, n_kv_heads: int, max_len: int, head_dim: int):
        self.q8 = np.zeros((n_kv_heads, max_len, head_dim), dtype=np.int8)
        self.scales = np.ones((n_kv_heads, max_len, 1), dtype=np.float16)

    @property
    def nbytes(self) -> int:
        return int(self.q8.nbytes + self.scales.nbytes)

    def write(self, start_pos: int, total_len: int, tensor: np.ndarray) -> None:
        arr32 = tensor if tensor.dtype == np.float32 else tensor.astype(np.float32)
        amax = np.max(np.abs(arr32), axis=-1, keepdims=True)
        scales = np.maximum(amax / np.float32(127.0), np.float32(1e-6)).astype(np.float16)
        scales_f32 = scales.astype(np.float32)
        q8 = np.rint(arr32 / scales_f32).clip(-127, 127).astype(np.int8)
        self.q8[:, start_pos:total_len, :] = q8
        self.scales[:, start_pos:total_len, :] = scales

    def read(self, total_len: int) -> np.ndarray:
        return self.q8[:, :total_len, :].astype(np.float32) * self.scales[:, :total_len, :].astype(np.float32)


class _NumPyLayer:
    def __init__(
        self,
        state: Dict[str, np.ndarray],
        idx: int,
        quant: str,
        use_qk_norm: bool,
        num_experts: int = 0,
    ):
        p = f"layers.{idx}."
        self.input_norm = np.ascontiguousarray(state[f"{p}input_norm.weight"].astype(np.float32))
        self.post_attn_norm = np.ascontiguousarray(state[f"{p}post_attn_norm.weight"].astype(np.float32))
        self.q_proj = LinearWeight(state[f"{p}attn.q_proj.weight"], quant=quant)
        self.k_proj = LinearWeight(state[f"{p}attn.k_proj.weight"], quant=quant)
        self.v_proj = LinearWeight(state[f"{p}attn.v_proj.weight"], quant=quant)
        self.o_proj = LinearWeight(state[f"{p}attn.o_proj.weight"], quant=quant)

        self.use_qk_norm = use_qk_norm and f"{p}attn.q_norm.weight" in state
        if self.use_qk_norm:
            self.q_norm = np.ascontiguousarray(state[f"{p}attn.q_norm.weight"].astype(np.float32))
            self.k_norm = np.ascontiguousarray(state[f"{p}attn.k_norm.weight"].astype(np.float32))
        else:
            self.q_norm = None
            self.k_norm = None

        self.num_experts = num_experts
        if num_experts > 0:
            self.moe_gate: Optional[LinearWeight] = LinearWeight(state[f"{p}mlp.gate.weight"], quant=quant)
            self.experts: Optional[List[Tuple[LinearWeight, LinearWeight, LinearWeight]]] = [
                (
                    LinearWeight(state[f"{p}mlp.experts.{e}.gate_proj.weight"], quant=quant),
                    LinearWeight(state[f"{p}mlp.experts.{e}.up_proj.weight"], quant=quant),
                    LinearWeight(state[f"{p}mlp.experts.{e}.down_proj.weight"], quant=quant),
                )
                for e in range(num_experts)
            ]
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
        else:
            self.moe_gate = None
            self.experts = None
            self.gate_proj = LinearWeight(state[f"{p}mlp.gate_proj.weight"], quant=quant)
            self.up_proj = LinearWeight(state[f"{p}mlp.up_proj.weight"], quant=quant)
            self.down_proj = LinearWeight(state[f"{p}mlp.down_proj.weight"], quant=quant)


class NumPyMiLLM:
    """Implementación exacta de MiLLM v1/v2/v3 en NumPy puro con KV-cache (fp32 o int8) para CPU sin PyTorch."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        state: Dict[str, np.ndarray],
        quant: str = "fp32",
        kv_int8: bool = False,
    ):
        if not isinstance(cfg, dict) or not isinstance(state, dict):
            raise ValueError("cfg y state deben ser diccionarios.")
        self.cfg = dict(cfg)
        self.quant = quant
        self.kv_int8 = bool(kv_int8)

        def _positive_int(key: str, default: int) -> int:
            raw = self.cfg.get(key, default)
            if isinstance(raw, bool):
                raise ValueError(f"Configuración inválida para '{key}': {raw!r}.")
            try:
                value = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Configuración inválida para '{key}': {raw!r}.") from exc
            if value <= 0:
                raise ValueError(f"'{key}' debe ser positivo, recibido {value}.")
            return value

        self.vocab_size = _positive_int("vocab_size", 16384)
        self.hidden_size = _positive_int("hidden_size", 640)
        self.num_layers = _positive_int("num_hidden_layers", 10)
        self.n_heads = _positive_int("num_attention_heads", 10)
        self.n_kv_heads = _positive_int("num_key_value_heads", 2)
        self.max_ctx = _positive_int("max_position_embeddings", 512)

        if self.hidden_size % self.n_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) debe ser divisible por num_attention_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.n_heads}) debe ser divisible por num_key_value_heads ({self.n_kv_heads})."
            )
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.hidden_size // self.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim debe ser par para RoPE, recibido {self.head_dim}.")

        try:
            self.rope_theta = float(self.cfg.get("rope_theta", 10000.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("rope_theta inválido en la configuración.") from exc
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta debe ser finito y positivo, recibido {self.rope_theta!r}.")
        try:
            self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        except (TypeError, ValueError) as exc:
            raise ValueError("rms_norm_eps inválido en la configuración.") from exc
        if not math.isfinite(self.rms_eps) or self.rms_eps < 0.0:
            raise ValueError(f"rms_norm_eps debe ser finito y no negativo, recibido {self.rms_eps!r}.")
        self.use_qk_norm = bool(self.cfg.get("use_qk_norm", True))
        raw_scale = self.cfg.get("rope_scaling_factor", 1.0)
        if isinstance(raw_scale, bool):
            raise ValueError(f"rope_scaling_factor inválido en la configuración: {raw_scale!r}.")
        try:
            self.rope_scaling_factor = float(raw_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError("rope_scaling_factor inválido en la configuración.") from exc
        if not math.isfinite(self.rope_scaling_factor) or self.rope_scaling_factor < 1.0:
            raise ValueError(
                f"rope_scaling_factor debe ser finito y >= 1.0, recibido {self.rope_scaling_factor!r}."
            )
        raw_scaling_type = self.cfg.get("rope_scaling_type", "linear")
        self.rope_scaling_type = str(raw_scaling_type).strip().lower()
        if self.rope_scaling_type not in ("linear", "yarn"):
            raise ValueError(
                f"rope_scaling_type debe ser 'linear' o 'yarn', recibido {raw_scaling_type!r}."
            )
        raw_orig_ctx = self.cfg.get("original_max_position_embeddings")
        if raw_orig_ctx is not None:
            if isinstance(raw_orig_ctx, bool) or not isinstance(raw_orig_ctx, int) or raw_orig_ctx <= 0:
                raise ValueError(f"original_max_position_embeddings inválido: {raw_orig_ctx!r}.")
        self.original_max_position_embeddings: Optional[int] = raw_orig_ctx

        raw_num_experts = self.cfg.get("num_experts", 0)
        if isinstance(raw_num_experts, bool):
            raise ValueError(f"num_experts inválido en la configuración: {raw_num_experts!r}.")
        try:
            self.num_experts = int(raw_num_experts)
        except (TypeError, ValueError) as exc:
            raise ValueError("num_experts inválido en la configuración.") from exc
        if self.num_experts < 0:
            raise ValueError(f"num_experts debe ser >= 0, recibido {self.num_experts}.")

        raw_top_k = self.cfg.get("num_experts_per_tok", 2)
        if isinstance(raw_top_k, bool):
            raise ValueError(f"num_experts_per_tok inválido en la configuración: {raw_top_k!r}.")
        try:
            self.num_experts_per_tok = int(raw_top_k)
        except (TypeError, ValueError) as exc:
            raise ValueError("num_experts_per_tok inválido en la configuración.") from exc
        if self.num_experts_per_tok < 1:
            raise ValueError(f"num_experts_per_tok debe ser >= 1, recibido {self.num_experts_per_tok}.")
        if self.num_experts > 0 and self.num_experts_per_tok > self.num_experts:
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) > num_experts ({self.num_experts})."
            )

        def _get_state(name: str) -> np.ndarray:
            if name not in state:
                raise ValueError(f"Falta tensor requerido en el checkpoint: '{name}'.")
            arr = state[name]
            if not isinstance(arr, np.ndarray):
                raise ValueError(f"El tensor '{name}' no es un arreglo NumPy.")
            if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
                raise ValueError(f"El tensor '{name}' tiene tipo no numérico: {arr.dtype}.")
            return arr

        def _expect_shape(name: str, arr: np.ndarray, expected: Tuple[int, ...]) -> None:
            if tuple(arr.shape) != expected:
                raise ValueError(
                    f"Forma inesperada para '{name}': {tuple(arr.shape)!r}, se esperaba {expected!r}."
                )

        embed_arr = _get_state("embed_tokens.weight")
        _expect_shape("embed_tokens.weight", embed_arr, (self.vocab_size, self.hidden_size))
        lm_arr = _get_state("lm_head.weight") if "lm_head.weight" in state else embed_arr
        _expect_shape("lm_head.weight", lm_arr, (self.vocab_size, self.hidden_size))
        norm_arr = _get_state("norm.weight")
        _expect_shape("norm.weight", norm_arr, (self.hidden_size,))

        q_out = self.n_heads * self.head_dim
        kv_out = self.n_kv_heads * self.head_dim
        for idx in range(self.num_layers):
            p = f"layers.{idx}."
            _expect_shape(f"{p}input_norm.weight", _get_state(f"{p}input_norm.weight"), (self.hidden_size,))
            _expect_shape(
                f"{p}post_attn_norm.weight",
                _get_state(f"{p}post_attn_norm.weight"),
                (self.hidden_size,),
            )
            _expect_shape(f"{p}attn.q_proj.weight", _get_state(f"{p}attn.q_proj.weight"), (q_out, self.hidden_size))
            _expect_shape(f"{p}attn.k_proj.weight", _get_state(f"{p}attn.k_proj.weight"), (kv_out, self.hidden_size))
            _expect_shape(f"{p}attn.v_proj.weight", _get_state(f"{p}attn.v_proj.weight"), (kv_out, self.hidden_size))
            _expect_shape(f"{p}attn.o_proj.weight", _get_state(f"{p}attn.o_proj.weight"), (self.hidden_size, q_out))
            if self.num_experts > 0:
                _expect_shape(f"{p}mlp.gate.weight", _get_state(f"{p}mlp.gate.weight"), (self.num_experts, self.hidden_size))
                for e in range(self.num_experts):
                    ep = f"{p}mlp.experts.{e}."
                    gate = _get_state(f"{ep}gate_proj.weight")
                    up = _get_state(f"{ep}up_proj.weight")
                    down = _get_state(f"{ep}down_proj.weight")
                    if gate.ndim != 2 or up.ndim != 2 or down.ndim != 2:
                        raise ValueError(f"Pesos MoE inválidos en capa {idx} experto {e}.")
                    intermediate = gate.shape[0]
                    if intermediate <= 0:
                        raise ValueError(f"Dimensión intermedia inválida en capa {idx} experto {e}: {intermediate}.")
                    _expect_shape(f"{ep}gate_proj.weight", gate, (intermediate, self.hidden_size))
                    _expect_shape(f"{ep}up_proj.weight", up, (intermediate, self.hidden_size))
                    _expect_shape(f"{ep}down_proj.weight", down, (self.hidden_size, intermediate))
            else:
                gate = _get_state(f"{p}mlp.gate_proj.weight")
                up = _get_state(f"{p}mlp.up_proj.weight")
                down = _get_state(f"{p}mlp.down_proj.weight")
                if gate.ndim != 2 or up.ndim != 2 or down.ndim != 2:
                    raise ValueError(f"Pesos MLP inválidos en capa {idx}.")
                intermediate = gate.shape[0]
                if intermediate <= 0:
                    raise ValueError(f"Dimensión intermedia inválida en capa {idx}: {intermediate}.")
                _expect_shape(f"{p}mlp.gate_proj.weight", gate, (intermediate, self.hidden_size))
                _expect_shape(f"{p}mlp.up_proj.weight", up, (intermediate, self.hidden_size))
                _expect_shape(f"{p}mlp.down_proj.weight", down, (self.hidden_size, intermediate))
            if self.use_qk_norm and f"{p}attn.q_norm.weight" in state:
                _expect_shape(f"{p}attn.q_norm.weight", _get_state(f"{p}attn.q_norm.weight"), (self.head_dim,))
                _expect_shape(f"{p}attn.k_norm.weight", _get_state(f"{p}attn.k_norm.weight"), (self.head_dim,))

        self.embed = LinearWeight(embed_arr, quant=quant)
        # Reutiliza buffers si lm_head comparte peso exacto con embed_tokens
        tied = (lm_arr is embed_arr) or (
            lm_arr.shape == embed_arr.shape
            and (np.shares_memory(lm_arr, embed_arr) or np.array_equal(lm_arr, embed_arr))
        )
        self.lm_head = LinearWeight(lm_arr, quant=quant, shared_from=self.embed if tied else None)
        self.norm = np.ascontiguousarray(norm_arr.astype(np.float32))

        self.layers = [
            _NumPyLayer(
                state,
                idx,
                quant=quant,
                use_qk_norm=self.use_qk_norm,
                num_experts=self.num_experts,
            )
            for idx in range(self.num_layers)
        ]
        self.cos, self.sin = _precompute_rope(
            self.head_dim,
            self.max_ctx,
            self.rope_theta,
            self.rope_scaling_factor,
            scaling_type=self.rope_scaling_type,
            original_max_position_embeddings=self.original_max_position_embeddings,
        )
        self._inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        quant: str = "fp32",
        kv_int8: bool = False,
    ) -> Tuple["NumPyMiLLM", Dict[str, Any]]:
        cfg, state = load_checkpoint_without_torch(path)
        model = cls(cfg, state, quant=quant, kv_int8=kv_int8)
        return model, cfg

    def param_count(self) -> int:
        seen = set()
        total = self.vocab_size * self.hidden_size + self.hidden_size
        emb_buf = self.embed.w32 if self.embed.w32 is not None else self.embed.q8
        lm_buf = self.lm_head.w32 if self.lm_head.w32 is not None else self.lm_head.q8
        if id(lm_buf) != id(emb_buf):
            total += self.vocab_size * self.hidden_size
        for layer in self.layers:
            weights_to_count: List[LinearWeight] = [
                layer.q_proj,
                layer.k_proj,
                layer.v_proj,
                layer.o_proj,
            ]
            if layer.num_experts > 0 and layer.moe_gate is not None and layer.experts is not None:
                weights_to_count.append(layer.moe_gate)
                for eg, eu, ed in layer.experts:
                    weights_to_count.extend((eg, eu, ed))
            else:
                assert layer.gate_proj is not None and layer.up_proj is not None and layer.down_proj is not None
                weights_to_count.extend((layer.gate_proj, layer.up_proj, layer.down_proj))
            for lw in weights_to_count:
                if id(lw) not in seen:
                    seen.add(id(lw))
                    total += lw.shape[0] * lw.shape[1]
            total += 2 * self.hidden_size
            if layer.use_qk_norm:
                total += 2 * self.head_dim
        return total

    def _alloc_kv_caches(self, alloc_len: int) -> Tuple[List[Any], List[Any]]:
        if self.kv_int8:
            k_caches: List[Any] = [
                _QuantKVCache(self.n_kv_heads, alloc_len, self.head_dim)
                for _ in range(self.num_layers)
            ]
            v_caches: List[Any] = [
                _QuantKVCache(self.n_kv_heads, alloc_len, self.head_dim)
                for _ in range(self.num_layers)
            ]
            return k_caches, v_caches
        k_caches = [
            np.zeros((self.n_kv_heads, alloc_len, self.head_dim), dtype=np.float32)
            for _ in range(self.num_layers)
        ]
        v_caches = [
            np.zeros((self.n_kv_heads, alloc_len, self.head_dim), dtype=np.float32)
            for _ in range(self.num_layers)
        ]
        return k_caches, v_caches

    def kv_cache_bytes(self, seq_len: Optional[int] = None) -> int:
        """Devuelve la huella total en bytes del KV-cache (K+V) para seq_len o max_ctx."""
        length = int(self.max_ctx if seq_len is None else seq_len)
        k_caches, v_caches = self._alloc_kv_caches(max(1, length))
        total = 0
        for kc, vc in zip(k_caches, v_caches):
            total += int(kc.nbytes) + int(vc.nbytes)
        return total

    def _forward_hidden(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        k_caches: List[np.ndarray],
        v_caches: List[np.ndarray],
    ) -> np.ndarray:
        seq_len = len(token_ids)
        x = self.embed.gather_rows(token_ids)  # (seq_len, hidden)
        is_single = seq_len == 1
        if is_single:
            x_cur = x[0]
        else:
            x_cur = x

        total_len = start_pos + seq_len
        for idx, layer in enumerate(self.layers):
            h = _rms_norm(x_cur, layer.input_norm, self.rms_eps)
            q_flat = layer.q_proj.matmul(h)
            k_flat = layer.k_proj.matmul(h)
            v_flat = layer.v_proj.matmul(h)

            if is_single:
                q = q_flat.reshape(self.n_heads, 1, self.head_dim)
                k = k_flat.reshape(self.n_kv_heads, 1, self.head_dim)
                v = v_flat.reshape(self.n_kv_heads, 1, self.head_dim)
            else:
                q = q_flat.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
                k = k_flat.reshape(seq_len, self.n_kv_heads, self.head_dim).transpose(1, 0, 2)
                v = v_flat.reshape(seq_len, self.n_kv_heads, self.head_dim).transpose(1, 0, 2)

            if layer.use_qk_norm:
                assert layer.q_norm is not None and layer.k_norm is not None
                q = _rms_norm(q, layer.q_norm, self.rms_eps)
                k = _rms_norm(k, layer.k_norm, self.rms_eps)

            q, k = _apply_rope(q, k, self.cos, self.sin, start_pos=start_pos)
            kc = k_caches[idx]
            vc = v_caches[idx]
            if isinstance(kc, _QuantKVCache):
                assert isinstance(vc, _QuantKVCache)
                kc.write(start_pos, total_len, k)
                vc.write(start_pos, total_len, v)
                k_all = kc.read(total_len)
                v_all = vc.read(total_len)
            else:
                kc[:, start_pos:total_len, :] = k
                vc[:, start_pos:total_len, :] = v
                k_all = kc[:, :total_len, :]
                v_all = vc[:, :total_len, :]
            k_rep = np.repeat(k_all, self.n_rep, axis=0)
            v_rep = np.repeat(v_all, self.n_rep, axis=0)

            scores = np.matmul(q, np.swapaxes(k_rep, 1, 2)) * self._inv_sqrt_d
            if not is_single:
                causal = np.triu(
                    np.full((seq_len, total_len), -1e9, dtype=np.float32),
                    k=start_pos + 1,
                )
                scores = scores + causal[None, :, :]

            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.matmul(probs, v_rep)

            if is_single:
                attn_flat = attn_out.reshape(self.hidden_size)
            else:
                attn_flat = attn_out.transpose(1, 0, 2).reshape(seq_len, self.hidden_size)

            x_cur = x_cur + layer.o_proj.matmul(attn_flat)
            h_mlp = _rms_norm(x_cur, layer.post_attn_norm, self.rms_eps)
            if layer.num_experts > 0 and layer.moe_gate is not None and layer.experts is not None:
                k_top = self.num_experts_per_tok
                router_logits = layer.moe_gate.matmul(h_mlp)
                if is_single:
                    if k_top < layer.num_experts:
                        part = np.argpartition(router_logits, -k_top)[-k_top:]
                        topk_idx = part[np.argsort(router_logits[part])[::-1]]
                    else:
                        topk_idx = np.argsort(router_logits)[::-1]
                    sel = router_logits[topk_idx]
                    sel = sel - np.max(sel)
                    w = np.exp(sel)
                    w = w / np.sum(w)
                    mlp_out = np.zeros((self.hidden_size,), dtype=np.float32)
                    for eid, weight in zip(topk_idx, w):
                        eg, eu, ed = layer.experts[int(eid)]
                        mlp_out = mlp_out + np.float32(weight) * ed.matmul(
                            _silu(eg.matmul(h_mlp)) * eu.matmul(h_mlp)
                        )
                else:
                    if k_top < layer.num_experts:
                        topk_idx = np.argpartition(router_logits, -k_top, axis=-1)[:, -k_top:]
                    else:
                        topk_idx = np.broadcast_to(
                            np.arange(layer.num_experts, dtype=np.int64)[None, :],
                            (seq_len, layer.num_experts),
                        )
                    sel = np.take_along_axis(router_logits, topk_idx, axis=-1)
                    sel = sel - np.max(sel, axis=-1, keepdims=True)
                    exp_s = np.exp(sel)
                    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
                    mlp_out = np.zeros((seq_len, self.hidden_size), dtype=np.float32)
                    for e_idx, (eg, eu, ed) in enumerate(layer.experts):
                        mask = topk_idx == e_idx
                        if not np.any(mask):
                            continue
                        tok_rows, slot_cols = np.nonzero(mask)
                        h_sel = h_mlp[tok_rows]
                        e_out = ed.matmul(_silu(eg.matmul(h_sel)) * eu.matmul(h_sel))
                        np.add.at(mlp_out, tok_rows, e_out * weights[tok_rows, slot_cols, None])
            else:
                assert layer.gate_proj is not None and layer.up_proj is not None and layer.down_proj is not None
                mlp_out = layer.down_proj.matmul(
                    _silu(layer.gate_proj.matmul(h_mlp)) * layer.up_proj.matmul(h_mlp)
                )
            x_cur = x_cur + mlp_out
        return x_cur

    def _forward_step(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        k_caches: List[Any],
        v_caches: List[Any],
    ) -> np.ndarray:
        x_cur = self._forward_hidden(token_ids, start_pos=start_pos, k_caches=k_caches, v_caches=v_caches)
        last_vec = x_cur if len(token_ids) == 1 else x_cur[-1]
        last_norm = _rms_norm(last_vec, self.norm, self.rms_eps)
        return self.lm_head.matmul(last_norm)

    def forward_all_logits(self, token_ids: Sequence[int]) -> np.ndarray:
        """Ejecuta el forward completo sobre token_ids y devuelve logits (seq_len, vocab_size) en float32."""
        ids = [int(t) for t in token_ids]
        seq_len = len(ids)
        if seq_len == 0:
            raise ValueError("token_ids no puede estar vacío en forward_all_logits.")
        if seq_len > self.max_ctx:
            raise ValueError(f"La secuencia ({seq_len}) supera max_ctx ({self.max_ctx}).")
        k_caches, v_caches = self._alloc_kv_caches(seq_len)
        hidden = self._forward_hidden(ids, start_pos=0, k_caches=k_caches, v_caches=v_caches)
        if hidden.ndim == 1:
            hidden = hidden[None, :]
        normed = _rms_norm(hidden, self.norm, self.rms_eps)
        return np.ascontiguousarray(self.lm_head.matmul(normed), dtype=np.float32)

    def generate(
        self,
        input_ids: Sequence[int],
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_ids: Optional[Tuple[int, ...]] = (2, 6),
        on_token_id: Optional[Callable[[int], None]] = None,
        trace_top_k: int = 0,
        trace_out: Optional[List[Dict[str, Any]]] = None,
        seed: Optional[int] = None,
    ) -> List[int]:
        ids = [int(t) for t in input_ids]
        if not ids:
            raise ValueError("input_ids no puede estar vacío.")
        if len(ids) >= self.max_ctx:
            ids = ids[-(self.max_ctx - 1) :]

        k_caches, v_caches = self._alloc_kv_caches(self.max_ctx)

        generated = list(ids)
        eos_set = set(eos_token_ids or ())
        rng = np.random.default_rng(seed)

        next_logits = self._forward_step(ids, start_pos=0, k_caches=k_caches, v_caches=v_caches)
        pos = len(ids)

        for _ in range(max_new_tokens):
            if pos >= self.max_ctx:
                break

            logits = next_logits.copy()
            if repetition_penalty != 1.0:
                seen = np.unique(np.asarray(generated, dtype=np.int64))
                vals = logits[seen]
                logits[seen] = np.where(vals < 0.0, vals * repetition_penalty, vals / repetition_penalty)

            trace_probs = None
            top_idx_sorted = None
            top_vals_sorted = None
            if trace_top_k > 0 and trace_out is not None:
                logits_t = (logits / max(temperature, 1e-5)) if temperature > 0.0 else logits
                logits_t = logits_t - np.max(logits_t)
                exp_t = np.exp(logits_t)
                trace_probs = exp_t / np.sum(exp_t)
                k_top = min(int(trace_top_k), trace_probs.size)
                part_idx = np.argpartition(trace_probs, -k_top)[-k_top:]
                order = np.argsort(trace_probs[part_idx])[::-1]
                top_idx_sorted = part_idx[order]
                top_vals_sorted = trace_probs[top_idx_sorted]

            if temperature <= 0.0:
                tok_val = int(np.argmax(logits))
            else:
                scaled = logits / float(temperature)
                scaled = scaled - np.max(scaled)
                probs = np.exp(scaled)
                probs = probs / np.sum(probs)
                if 0.0 < top_p < 1.0:
                    order = np.argsort(probs)[::-1]
                    sorted_probs = probs[order]
                    cum = np.cumsum(sorted_probs)
                    keep = (cum - sorted_probs) <= top_p
                    keep[0] = True
                    filtered_idx = order[keep]
                    filtered_probs = sorted_probs[keep]
                    filtered_probs = filtered_probs / np.sum(filtered_probs)
                    tok_val = int(rng.choice(filtered_idx, p=filtered_probs))
                else:
                    tok_val = int(rng.choice(probs.size, p=probs))

            if trace_probs is not None and trace_out is not None and top_idx_sorted is not None and top_vals_sorted is not None:
                trace_out.append(
                    {
                        "token_id": tok_val,
                        "prob": float(trace_probs[tok_val]),
                        "top_k": [(int(i), float(p)) for i, p in zip(top_idx_sorted.tolist(), top_vals_sorted.tolist())],
                    }
                )

            generated.append(tok_val)
            if tok_val in eos_set:
                break
            if on_token_id is not None:
                on_token_id(tok_val)

            if pos < self.max_ctx - 1:
                next_logits = self._forward_step([tok_val], start_pos=pos, k_caches=k_caches, v_caches=v_caches)
            pos += 1

        return generated
