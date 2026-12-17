"""Lectura y escritura segura del formato Hugging Face Safetensors en Python/NumPy puro (sin PyTorch)."""

import argparse
import json
import os
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_TENSORS = 50_000
_MAX_TOTAL_DATA_BYTES = 2 * 1024 * 1024 * 1024

_DTYPE_ITEMSIZE: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def _sf_to_numpy_dtype(sf_dtype: str, np_mod: Any) -> Any:
    mapping = {
        "BOOL": np_mod.dtype("bool"),
        "U8": np_mod.dtype("<u1"),
        "I8": np_mod.dtype("<i1"),
        "U16": np_mod.dtype("<u2"),
        "I16": np_mod.dtype("<i2"),
        "F16": np_mod.dtype("<f2"),
        "U32": np_mod.dtype("<u4"),
        "I32": np_mod.dtype("<i4"),
        "F32": np_mod.dtype("<f4"),
        "U64": np_mod.dtype("<u8"),
        "I64": np_mod.dtype("<i8"),
        "F64": np_mod.dtype("<f8"),
    }
    return mapping[sf_dtype]


def _numpy_to_sf_dtype(np_dtype: Any, np_mod: Any) -> Tuple[str, str]:
    dt = np_mod.dtype(np_dtype)
    mapping = {
        np_mod.dtype("bool"): ("BOOL", "|b1"),
        np_mod.dtype("uint8"): ("U8", "<u1"),
        np_mod.dtype("int8"): ("I8", "<i1"),
        np_mod.dtype("uint16"): ("U16", "<u2"),
        np_mod.dtype("int16"): ("I16", "<i2"),
        np_mod.dtype("float16"): ("F16", "<f2"),
        np_mod.dtype("uint32"): ("U32", "<u4"),
        np_mod.dtype("int32"): ("I32", "<i4"),
        np_mod.dtype("float32"): ("F32", "<f4"),
        np_mod.dtype("uint64"): ("U64", "<u8"),
        np_mod.dtype("int64"): ("I64", "<i8"),
        np_mod.dtype("float64"): ("F64", "<f8"),
    }
    for key, val in mapping.items():
        if dt.type == key.type:
            return val
    raise ValueError(f"Dtype NumPy no soportado para safetensors: {dt!r}.")


def _encode_bf16_bytes(arr: Any, np_mod: Any) -> bytes:
    f32 = np_mod.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np_mod.uint32)
    lsb = (u32 >> 16) & np_mod.uint32(1)
    rounded = ((u32 + np_mod.uint32(0x7FFF) + lsb) >> 16).astype("<u2")
    return rounded.tobytes()


def _decode_bf16_array(raw: bytes, shape: Tuple[int, ...], np_mod: Any) -> Any:
    if len(raw) % 2 != 0:
        raise ValueError("Almacenamiento BF16 con longitud impar.")
    u16 = np_mod.frombuffer(raw, dtype="<u2")
    f32 = (u16.astype(np_mod.uint32) << 16).view(np_mod.float32)
    return np_mod.ascontiguousarray(f32.reshape(shape))


def _safe_numel(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Dimensión de tensor inválida en safetensors: {shape!r}.")
        total *= dim
    return total


def inspect_safetensors_header(path: str) -> Dict[str, Any]:
    """Valida e inspecciona la cabecera JSON de un archivo .safetensors (solo stdlib)."""
    file_path = os.fspath(path)
    file_size = os.path.getsize(file_path)
    if file_size < 8:
        raise ValueError(f"Archivo safetensors demasiado corto ({file_size} bytes): '{file_path}'.")

    with open(file_path, "rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
            raise ValueError(
                f"Longitud de cabecera safetensors inválida ({header_len} bytes; máximo {_MAX_HEADER_BYTES})."
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"Cabecera safetensors ({header_len} bytes) supera el tamaño del archivo ({file_size} bytes)."
            )
        raw_header = fh.read(header_len)

    try:
        header_text = raw_header.decode("utf-8")
        header = json.loads(header_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cabecera JSON safetensors inválida en '{file_path}': {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError("La cabecera safetensors debe ser un objeto JSON.")

    metadata: Dict[str, str] = {}
    if "__metadata__" in header:
        raw_meta = header["__metadata__"]
        if not isinstance(raw_meta, dict):
            raise ValueError("El campo '__metadata__' en safetensors debe ser un diccionario.")
        for k, v in raw_meta.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("Todos los valores de '__metadata__' en safetensors deben ser cadenas str.")
            metadata[k] = v

    data_offset = 8 + header_len
    payload_len = file_size - data_offset
    if payload_len > _MAX_TOTAL_DATA_BYTES:
        raise ValueError(
            f"Los datos safetensors ({payload_len} bytes) superan el límite de {_MAX_TOTAL_DATA_BYTES} bytes."
        )

    tensor_entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
    if len(tensor_entries) > _MAX_TENSORS:
        raise ValueError(
            f"Demasiados tensores en safetensors ({len(tensor_entries)} > {_MAX_TENSORS})."
        )

    tensors: List[Dict[str, Any]] = []
    intervals: List[Tuple[int, int, str]] = []
    for name, spec in tensor_entries:
        if not isinstance(name, str) or not name:
            raise ValueError("Nombre de tensor inválido en safetensors.")
        if not isinstance(spec, dict):
            raise ValueError(f"Entrada de tensor '{name}' debe ser un objeto.")
        sf_dtype = spec.get("dtype")
        if not isinstance(sf_dtype, str) or sf_dtype not in _DTYPE_ITEMSIZE:
            raise ValueError(f"Dtype no soportado en safetensors para '{name}': {sf_dtype!r}.")
        raw_shape = spec.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError(f"Shape inválido en safetensors para '{name}': {raw_shape!r}.")
        shape = tuple(raw_shape)
        numel = _safe_numel(shape)
        expected_nbytes = numel * _DTYPE_ITEMSIZE[sf_dtype]

        raw_offsets = spec.get("data_offsets")
        if not isinstance(raw_offsets, list) or len(raw_offsets) != 2:
            raise ValueError(f"data_offsets inválido en safetensors para '{name}': {raw_offsets!r}.")
        begin, end = raw_offsets[0], raw_offsets[1]
        if (
            isinstance(begin, bool)
            or isinstance(end, bool)
            or not isinstance(begin, int)
            or not isinstance(end, int)
        ):
            raise ValueError(f"data_offsets debe contener enteros para '{name}': {raw_offsets!r}.")
        if begin < 0 or end < begin or end > payload_len:
            raise ValueError(
                f"data_offsets fuera de rango para '{name}': [{begin}, {end}] (payload={payload_len})."
            )
        if (end - begin) != expected_nbytes:
            raise ValueError(
                f"Tamaño de '{name}' inconsistente en safetensors: {end - begin} != {expected_nbytes} bytes."
            )

        intervals.append((begin, end, name))
        tensors.append(
            {
                "name": name,
                "dtype": sf_dtype,
                "shape": shape,
                "data_offsets": (begin, end),
                "nbytes": expected_nbytes,
            }
        )

    intervals.sort(key=lambda item: (item[0], item[1], item[2]))
    prev_end = 0
    for begin, end, name in intervals:
        if begin < prev_end:
            raise ValueError(
                f"Solapamiento de data_offsets detectado en safetensors cerca de '{name}' ({begin} < {prev_end})."
            )
        prev_end = end

    tensors.sort(key=lambda item: (item["data_offsets"][0], item["name"]))
    return {
        "file_size": file_size,
        "header_len": header_len,
        "data_offset": data_offset,
        "n_tensors": len(tensors),
        "tensor_names": [t["name"] for t in tensors],
        "tensors": tensors,
        "metadata": metadata,
        "tied_lm_head": metadata.get("tied_lm_head") == "1",
    }


def save_safetensors(
    path: str,
    state: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, str]] = None,
    dtype: Optional[str] = "keep",
) -> str:
    """Guarda un diccionario de tensores en formato .safetensors con escritura atómica."""
    import numpy as np

    if dtype is None:
        dtype = "keep"
    if dtype not in ("keep", "f16", "f32", "bf16"):
        raise ValueError(f"Dtype no soportado para save_safetensors: {dtype!r}. Usa keep, f16, f32 o bf16.")
    if not isinstance(state, dict) or not state:
        raise ValueError("El diccionario de tensores 'state' no puede estar vacío.")

    meta: Dict[str, str] = {
        "format": "millm-safetensors",
        "millm_version": str(__version__),
    }
    if config is not None:
        meta["millm_config"] = json.dumps(dict(config), ensure_ascii=False, separators=(",", ":"))
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("'metadata' debe ser un diccionario str -> str.")
        for k, v in metadata.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("Todas las claves y valores de 'metadata' deben ser str.")
            meta[k] = v

    skip_lm_head = False
    if "embed_tokens.weight" in state and "lm_head.weight" in state:
        emb_raw = np.asarray(state["embed_tokens.weight"])
        lm_raw = np.asarray(state["lm_head.weight"])
        if (lm_raw is emb_raw) or (
            lm_raw.shape == emb_raw.shape
            and (np.shares_memory(lm_raw, emb_raw) or np.array_equal(lm_raw, emb_raw))
        ):
            skip_lm_head = True
            meta["tied_lm_head"] = "1"

    encoded_specs: List[Tuple[str, str, List[int], int, int, bytes]] = []
    cur_offset = 0
    for name in sorted(state.keys()):
        if skip_lm_head and name == "lm_head.weight":
            continue
        arr = np.asarray(state[name])
        is_float = np.issubdtype(arr.dtype, np.floating)
        if dtype == "bf16" and is_float:
            sf_dtype = "BF16"
            raw_bytes = _encode_bf16_bytes(arr, np)
        else:
            if is_float and dtype == "f16":
                arr = arr.astype(np.float16)
            elif is_float and dtype == "f32":
                arr = arr.astype(np.float32)
            sf_dtype, le_dtype = _numpy_to_sf_dtype(arr.dtype, np)
            arr_le = np.ascontiguousarray(arr, dtype=le_dtype)
            raw_bytes = arr_le.tobytes()

        begin = cur_offset
        end = begin + len(raw_bytes)
        cur_offset = end
        encoded_specs.append(
            (str(name), sf_dtype, [int(d) for d in arr.shape], begin, end, raw_bytes)
        )

    header_obj: Dict[str, Any] = {"__metadata__": meta}
    for name, sf_dtype, shape_list, begin, end, _raw in encoded_specs:
        header_obj[name] = {
            "dtype": sf_dtype,
            "shape": shape_list,
            "data_offsets": [begin, end],
        }

    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    out_str = os.fspath(path)
    out_dir = os.path.dirname(os.path.abspath(out_str))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = out_str + ".tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for _name, _sfd, _sh, _b, _e, raw_bytes in encoded_specs:
                fh.write(raw_bytes)
        os.replace(tmp_path, out_str)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return out_str


def load_safetensors(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Carga (config_dict, state_dict_numpy) desde un archivo .safetensors sin PyTorch."""
    import numpy as np

    file_path = os.fspath(path)
    info = inspect_safetensors_header(file_path)
    data_offset = int(info["data_offset"])
    state: Dict[str, np.ndarray] = {}

    with open(file_path, "rb") as fh:
        for spec in info["tensors"]:
            name = spec["name"]
            sf_dtype = spec["dtype"]
            shape = tuple(spec["shape"])
            begin, end = spec["data_offsets"]
            fh.seek(data_offset + begin)
            raw = fh.read(end - begin)
            if len(raw) != (end - begin):
                raise ValueError(f"Lectura incompleta para '{name}' en '{file_path}'.")
            if sf_dtype == "BF16":
                arr = _decode_bf16_array(raw, shape, np)
            else:
                np_dt = _sf_to_numpy_dtype(sf_dtype, np)
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
            state[name] = arr

    meta = info["metadata"]
    cfg: Dict[str, Any] = {}
    if "millm_config" in meta:
        try:
            parsed = json.loads(meta["millm_config"])
            if isinstance(parsed, dict):
                cfg = parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Metadata 'millm_config' corrupta en '{file_path}': {exc}") from exc

    if meta.get("tied_lm_head") == "1" and "embed_tokens.weight" in state and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["embed_tokens.weight"]

    if "use_qk_norm" not in cfg:
        cfg["use_qk_norm"] = any(k.endswith(".attn.q_norm.weight") for k in state)
    return cfg, state


def convert_pt_to_safetensors(
    ckpt_path: str,
    out_path: str,
    dtype: str = "f16",
) -> str:
    """Convierte un checkpoint (.pt o .safetensors) a .safetensors sin PyTorch."""
    from .numpy_engine import load_checkpoint_without_torch

    cfg, state = load_checkpoint_without_torch(ckpt_path)
    return save_safetensors(out_path, state, config=cfg, dtype=dtype)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exporta checkpoints .pt de MiLLM a formato seguro .safetensors (sin PyTorch)."
    )
    parser.add_argument("--ckpt", required=True, help="Ruta al checkpoint .pt de entrada.")
    parser.add_argument("--out", required=True, help="Ruta de salida .safetensors.")
    parser.add_argument(
        "--dtype",
        choices=["f16", "f32", "bf16", "keep"],
        default="f16",
        help="Precisión de tensores flotantes de salida (default: f16).",
    )
    args, _ = parser.parse_known_args(argv)

    out_file = convert_pt_to_safetensors(args.ckpt, args.out, dtype=args.dtype)
    info = inspect_safetensors_header(out_file)
    size_mb = os.path.getsize(out_file) / (1024.0 * 1024.0)
    print(
        f">>> Exportado safetensors ({info['n_tensors']} tensores, dtype={args.dtype}, {size_mb:.2f} MB) -> {out_file}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
