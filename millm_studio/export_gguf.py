"""Exportador GGUF v3 puro Python/NumPy (sin PyTorch) para checkpoints MiLLM v1/v2/v3.

Mapeo de arquitectura para compatibilidad con llama.cpp:
  - `use_qk_norm=False` (MiLLM v1): exporta como arquitectura `"llama"` (sin `attn_q_norm`/`attn_k_norm`).
    Nota llama.cpp: MiLLM usa RoPE split-half (estilo NeoX); los modelos `"llama"` clásicos en
    llama.cpp usan RoPE intercalado salvo que el loader use tipo NeoX.
  - `use_qk_norm=True` (MiLLM v2+): exporta como arquitectura `"qwen3"`, incluyendo los tensores
    `blk.{i}.attn_q_norm.weight` y `blk.{i}.attn_k_norm.weight`; `"qwen3"` en llama.cpp usa
    nativamente `LLAMA_ROPE_TYPE_NEOX`, coincidente con `rotate_half` de MiLLM.
  - SparseMoE (`num_experts > 0`, requiere `use_qk_norm=True`): exporta como `"qwen3moe"` con
    `blk.{i}.ffn_gate_inp.weight` (router `[n_expert, hidden]`), expertos apilados
    `ffn_gate_exps`/`ffn_up_exps` `[n_expert, n_ff, hidden]` y `ffn_down_exps`
    `[n_expert, hidden, n_ff]` (GGUF invierte las dimensiones), más `*.expert_count`,
    `*.expert_used_count` y `*.expert_feed_forward_length`. llama.cpp no tiene una arquitectura
    MoE sin QK-Norm ni expertos compartidos equivalente, por eso se rechaza `num_experts > 0`
    con `use_qk_norm=False`.
  - Si `rope_scaling_factor > 1.0`, agrega `*.rope.scaling.type` (`"linear"` o `"yarn"` según
    `rope_scaling_type`), `*.rope.scaling.factor` y `*.rope.scaling.original_context_length`
    (desde `original_max_position_embeddings` o `round(max_position_embeddings / factor)`).
    Para YaRN agrega además `*.rope.scaling.yarn_ext_factor=1.0`, `yarn_beta_fast=32.0`,
    `yarn_beta_slow=1.0` y `yarn_attn_factor=0.1*ln(factor)+1.0` (el mismo `mscale` de
    `precompute_rope`; con `ext_factor=1.0` llama.cpp deriva ese valor de `factor` y aplica
    `attn_factor=1.0` por defecto, por lo que el resultado efectivo coincide).
"""

import argparse
import json
import math
import os
import struct
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8

GGML_TYPE_NAMES = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q8_0: "Q8_0",
}

SUPPORTED_QUANTS = ("f32", "f16", "q8_0", "q4_0")
_FILE_TYPE_BY_QUANT = {
    "f32": 0,   # LLAMA_FTYPE_ALL_F32
    "f16": 1,   # LLAMA_FTYPE_MOSTLY_F16
    "q4_0": 2,  # LLAMA_FTYPE_MOSTLY_Q4_0
    "q8_0": 7,  # LLAMA_FTYPE_MOSTLY_Q8_0
}
_SPECIAL_CONTROL_TOKENS = frozenset(
    {"<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"}
)
_MAX_INSPECT_STRING = 16 * 1024 * 1024
_MAX_INSPECT_ARRAY = 1_000_000
_MAX_INSPECT_KV = 10_000
_MAX_INSPECT_TENSORS = 50_000


def _align_up(value: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_value(vtype: Any, value: Any) -> Tuple[int, bytes]:
    if isinstance(vtype, tuple) and len(vtype) == 2 and vtype[0] == GGUF_TYPE_ARRAY:
        elem_type = int(vtype[1])
        items = list(value)
        parts = [struct.pack("<IQ", elem_type, len(items))]
        for item in items:
            _, encoded = _pack_kv_scalar(elem_type, item)
            parts.append(encoded)
        return GGUF_TYPE_ARRAY, b"".join(parts)
    return _pack_kv_scalar(int(vtype), value)


def _pack_kv_scalar(vtype: int, value: Any) -> Tuple[int, bytes]:
    if vtype == GGUF_TYPE_UINT8:
        return vtype, struct.pack("<B", int(value))
    if vtype == GGUF_TYPE_INT8:
        return vtype, struct.pack("<b", int(value))
    if vtype == GGUF_TYPE_UINT16:
        return vtype, struct.pack("<H", int(value))
    if vtype == GGUF_TYPE_INT16:
        return vtype, struct.pack("<h", int(value))
    if vtype == GGUF_TYPE_UINT32:
        return vtype, struct.pack("<I", int(value))
    if vtype == GGUF_TYPE_INT32:
        return vtype, struct.pack("<i", int(value))
    if vtype == GGUF_TYPE_FLOAT32:
        return vtype, struct.pack("<f", float(value))
    if vtype == GGUF_TYPE_BOOL:
        return vtype, struct.pack("<B", 1 if value else 0)
    if vtype == GGUF_TYPE_STRING:
        return vtype, _pack_gguf_str(str(value))
    if vtype == GGUF_TYPE_UINT64:
        return vtype, struct.pack("<Q", int(value))
    if vtype == GGUF_TYPE_INT64:
        return vtype, struct.pack("<q", int(value))
    if vtype == GGUF_TYPE_FLOAT64:
        return vtype, struct.pack("<d", float(value))
    raise ValueError(f"Tipo GGUF no soportado para serialización: {vtype!r}.")


def _load_tokenizer_for_gguf(tokenizer_path: str, vocab_size: int) -> Dict[str, Any]:
    if not os.path.isfile(tokenizer_path):
        raise FileNotFoundError(f"No se encontró tokenizer.json en '{tokenizer_path}'.")
    with open(tokenizer_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Formato inválido en '{tokenizer_path}': se esperaba un objeto JSON.")

    model_section = data.get("model") or {}
    vocab_map = model_section.get("vocab") or {}
    if not isinstance(vocab_map, dict):
        raise ValueError(f"'model.vocab' inválido en '{tokenizer_path}'.")

    id_to_token: Dict[int, str] = {}
    special_ids = set()
    token_to_id: Dict[str, int] = {}

    for tok_str, tok_id in vocab_map.items():
        idx = int(tok_id)
        if 0 <= idx < vocab_size:
            id_to_token[idx] = str(tok_str)
            token_to_id[str(tok_str)] = idx
            if str(tok_str) in _SPECIAL_CONTROL_TOKENS:
                special_ids.add(idx)

    for entry in data.get("added_tokens") or []:
        if not isinstance(entry, dict):
            continue
        idx = int(entry.get("id", -1))
        content = str(entry.get("content", ""))
        if 0 <= idx < vocab_size and content:
            id_to_token[idx] = content
            token_to_id[content] = idx
            if entry.get("special") or content in _SPECIAL_CONTROL_TOKENS:
                special_ids.add(idx)

    if not id_to_token:
        raise ValueError(f"El tokenizador '{tokenizer_path}' no contiene tokens en vocab/added_tokens.")

    tokens: List[str] = []
    token_types: List[int] = []
    for idx in range(vocab_size):
        if idx in id_to_token:
            tokens.append(id_to_token[idx])
            token_types.append(3 if idx in special_ids else 1)
        else:
            tokens.append(f"<|extra_{idx}|>")
            token_types.append(3)

    merges_raw = model_section.get("merges") or []
    merges: List[str] = []
    for item in merges_raw:
        if isinstance(item, str):
            merges.append(item)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            merges.append(f"{item[0]} {item[1]}")

    pad_id = token_to_id.get("<|pad|>", 0)
    bos_id = token_to_id.get("<|bos|>", 1 if vocab_size > 1 else 0)
    eos_id = token_to_id.get("<|eos|>", 2 if vocab_size > 2 else 0)
    unk_id = token_to_id.get("<|unk|>", pad_id)
    eot_id = token_to_id.get("<|end|>")

    return {
        "tokens": tokens,
        "token_types": token_types,
        "merges": merges,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": unk_id,
        "eot_id": eot_id,
    }


def _resolve_ggml_type(arr: Any, quant: str) -> int:
    if arr.ndim == 1:
        return GGML_TYPE_F32
    if quant == "f32":
        return GGML_TYPE_F32
    if quant == "f16":
        return GGML_TYPE_F16
    if quant == "q8_0":
        if arr.shape[-1] % 32 == 0:
            return GGML_TYPE_Q8_0
        return GGML_TYPE_F16
    if quant == "q4_0":
        if arr.shape[-1] % 32 == 0:
            return GGML_TYPE_Q4_0
        return GGML_TYPE_F16
    raise ValueError(f"Cuantización no soportada: {quant!r}. Usa {SUPPORTED_QUANTS}.")


def _ggml_tensor_nbytes(numel: int, ggml_type: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return numel * 4
    if ggml_type == GGML_TYPE_F16:
        return numel * 2
    if ggml_type == GGML_TYPE_Q8_0:
        if numel % 32 != 0:
            raise ValueError(f"Q8_0 requiere cantidad de elementos múltiplo de 32 (recibido: {numel}).")
        return (numel // 32) * 34
    if ggml_type == GGML_TYPE_Q4_0:
        if numel % 32 != 0:
            raise ValueError(f"Q4_0 requiere cantidad de elementos múltiplo de 32 (recibido: {numel}).")
        return (numel // 32) * 18
    raise ValueError(f"Tipo GGML no soportado: {ggml_type!r}.")


def _encode_tensor_bytes(arr: Any, ggml_type: int, np_mod: Any) -> bytes:
    if ggml_type == GGML_TYPE_F32:
        return np_mod.ascontiguousarray(arr, dtype="<f4").tobytes()
    if ggml_type == GGML_TYPE_F16:
        return np_mod.ascontiguousarray(arr, dtype="<f2").tobytes()
    if ggml_type == GGML_TYPE_Q8_0:
        f32 = np_mod.ascontiguousarray(arr, dtype=np_mod.float32)
        blocks = f32.reshape(-1, 32)
        amax = np_mod.max(np_mod.abs(blocks), axis=1)
        d = (amax / np_mod.float32(127.0)).astype(np_mod.float16)
        d_f32 = d.astype(np_mod.float32)
        safe_d = np_mod.where(d_f32 > 0.0, d_f32, np_mod.float32(1.0))
        inv_d = np_mod.where(d_f32 > 0.0, np_mod.float32(1.0) / safe_d, np_mod.float32(0.0))[:, None]
        qs = np_mod.rint(blocks * inv_d).clip(-127, 127).astype(np_mod.int8)
        q8_dtype = np_mod.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        packed = np_mod.empty(blocks.shape[0], dtype=q8_dtype)
        packed["d"] = d.astype("<f2")
        packed["qs"] = qs
        return packed.tobytes()
    if ggml_type == GGML_TYPE_Q4_0:
        f32 = np_mod.ascontiguousarray(arr, dtype=np_mod.float32)
        blocks = f32.reshape(-1, 32)
        amax = np_mod.max(np_mod.abs(blocks), axis=1)
        d = (amax / np_mod.float32(7.0)).astype(np_mod.float16)
        d_f32 = d.astype(np_mod.float32)
        safe_d = np_mod.where(d_f32 > 0.0, d_f32, np_mod.float32(1.0))
        inv_d = np_mod.where(d_f32 > 0.0, np_mod.float32(1.0) / safe_d, np_mod.float32(0.0))[:, None]
        q = (np_mod.rint(blocks * inv_d).clip(-8, 7).astype(np_mod.int8) + np_mod.int8(8)).astype(
            np_mod.uint8
        )
        # 16 bytes por bloque: nibble bajo = elementos 0..15, nibble alto = 16..31.
        qs = q[:, :16] | np_mod.left_shift(q[:, 16:], 4)
        qs = np_mod.ascontiguousarray(qs, dtype=np_mod.uint8)
        q4_dtype = np_mod.dtype([("d", "<f2"), ("qs", "u1", (16,))])
        packed = np_mod.empty(blocks.shape[0], dtype=q4_dtype)
        packed["d"] = d.astype("<f2")
        packed["qs"] = qs
        return packed.tobytes()
    raise ValueError(f"Tipo GGML no soportado: {ggml_type!r}.")


def _collect_ordered_tensors(
    cfg: Dict[str, Any],
    state: Dict[str, Any],
    use_qk_norm: bool,
) -> List[Tuple[str, Any]]:
    import numpy as np

    num_layers = int(cfg["num_hidden_layers"])
    num_experts = int(cfg.get("num_experts", 0) or 0)
    hidden_size = cfg.get("hidden_size")
    intermediate_size = cfg.get("intermediate_size")

    def _get(pt_name: str) -> Any:
        if pt_name not in state:
            raise ValueError(f"Falta el tensor requerido '{pt_name}' en el checkpoint para exportar GGUF.")
        return state[pt_name]

    ordered: List[Tuple[str, Any]] = [
        ("token_embd.weight", _get("embed_tokens.weight")),
        ("output_norm.weight", _get("norm.weight")),
        (
            "output.weight",
            _get("lm_head.weight" if "lm_head.weight" in state else "embed_tokens.weight"),
        ),
    ]

    for i in range(num_layers):
        p = f"layers.{i}."
        ordered.extend(
            [
                (f"blk.{i}.attn_norm.weight", _get(f"{p}input_norm.weight")),
                (f"blk.{i}.attn_q.weight", _get(f"{p}attn.q_proj.weight")),
                (f"blk.{i}.attn_k.weight", _get(f"{p}attn.k_proj.weight")),
                (f"blk.{i}.attn_v.weight", _get(f"{p}attn.v_proj.weight")),
                (f"blk.{i}.attn_output.weight", _get(f"{p}attn.o_proj.weight")),
            ]
        )
        if use_qk_norm:
            ordered.extend(
                [
                    (f"blk.{i}.attn_q_norm.weight", _get(f"{p}attn.q_norm.weight")),
                    (f"blk.{i}.attn_k_norm.weight", _get(f"{p}attn.k_norm.weight")),
                ]
            )
        ordered.append((f"blk.{i}.ffn_norm.weight", _get(f"{p}post_attn_norm.weight")))

        if num_experts > 0:
            gate_inp = _get(f"{p}mlp.gate.weight")
            if getattr(gate_inp, "ndim", None) != 2:
                raise ValueError(
                    f"El router '{p}mlp.gate.weight' debe ser 2-D para exportar MoE "
                    f"(recibido: {getattr(gate_inp, 'shape', None)!r})."
                )
            if int(gate_inp.shape[0]) != num_experts or (
                hidden_size is not None and int(gate_inp.shape[1]) != int(hidden_size)
            ):
                raise ValueError(
                    f"Forma inválida para '{p}mlp.gate.weight': {tuple(gate_inp.shape)!r}; "
                    f"se esperaba ({num_experts}, {hidden_size})."
                )
            gate_experts: List[Any] = []
            up_experts: List[Any] = []
            down_experts: List[Any] = []
            for e in range(num_experts):
                ep = f"{p}mlp.experts.{e}."
                for w_name, is_down, bucket in (
                    ("gate_proj.weight", False, gate_experts),
                    ("up_proj.weight", False, up_experts),
                    ("down_proj.weight", True, down_experts),
                ):
                    w_arr = _get(ep + w_name)
                    if getattr(w_arr, "ndim", None) != 2:
                        raise ValueError(
                            f"El tensor '{ep}{w_name}' debe ser 2-D para apilar expertos "
                            f"(recibido: {getattr(w_arr, 'shape', None)!r})."
                        )
                    if hidden_size is not None and intermediate_size is not None:
                        expected = (
                            (int(hidden_size), int(intermediate_size))
                            if is_down
                            else (int(intermediate_size), int(hidden_size))
                        )
                        if tuple(int(d) for d in w_arr.shape) != expected:
                            raise ValueError(
                                f"Forma inválida para '{ep}{w_name}': {tuple(w_arr.shape)!r}; "
                                f"se esperaba {expected}."
                            )
                    bucket.append(w_arr)
            ordered.extend(
                [
                    (f"blk.{i}.ffn_gate_inp.weight", gate_inp),
                    (f"blk.{i}.ffn_gate_exps.weight", np.stack(gate_experts, axis=0)),
                    (f"blk.{i}.ffn_up_exps.weight", np.stack(up_experts, axis=0)),
                    (f"blk.{i}.ffn_down_exps.weight", np.stack(down_experts, axis=0)),
                ]
            )
        else:
            ordered.extend(
                [
                    (f"blk.{i}.ffn_gate.weight", _get(f"{p}mlp.gate_proj.weight")),
                    (f"blk.{i}.ffn_up.weight", _get(f"{p}mlp.up_proj.weight")),
                    (f"blk.{i}.ffn_down.weight", _get(f"{p}mlp.down_proj.weight")),
                ]
            )
    return ordered


def export_gguf(
    ckpt_path: str,
    tokenizer_path: str,
    out_path: str,
    quant: str = "q8_0",
    model_name: Optional[str] = None,
) -> str:
    """Exporta un checkpoint .pt o .safetensors de MiLLM y su tokenizer.json a GGUF v3."""
    import numpy as np
    from .numpy_engine import load_checkpoint_without_torch

    if quant not in SUPPORTED_QUANTS:
        raise ValueError(f"Cuantización '{quant}' no soportada. Usa una de: {SUPPORTED_QUANTS}.")

    ckpt_str = os.fspath(ckpt_path)
    tok_str = os.fspath(tokenizer_path)
    out_str = os.fspath(out_path)

    cfg, state = load_checkpoint_without_torch(ckpt_str)
    if "embed_tokens.weight" not in state:
        raise ValueError(f"El checkpoint '{ckpt_str}' no contiene 'embed_tokens.weight'.")

    embed = state["embed_tokens.weight"]
    vocab_size = int(cfg.get("vocab_size", embed.shape[0]))
    hidden_size = int(cfg.get("hidden_size", embed.shape[1]))
    num_layers = int(
        cfg.get(
            "num_hidden_layers",
            sum(1 for k in state if k.startswith("layers.") and k.endswith(".input_norm.weight")),
        )
    )
    n_heads = int(cfg.get("num_attention_heads", 10))
    n_kv_heads = int(cfg.get("num_key_value_heads", 2))
    intermediate_size = int(
        cfg.get(
            "intermediate_size",
            state["layers.0.mlp.gate_proj.weight"].shape[0]
            if "layers.0.mlp.gate_proj.weight" in state
            else (
                state["layers.0.mlp.experts.0.gate_proj.weight"].shape[0]
                if "layers.0.mlp.experts.0.gate_proj.weight" in state
                else 1728
            ),
        )
    )
    max_pos = int(cfg.get("max_position_embeddings", 512))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_scaling_factor = float(cfg.get("rope_scaling_factor", 1.0))
    if not math.isfinite(rope_scaling_factor) or rope_scaling_factor < 1.0:
        raise ValueError(f"rope_scaling_factor inválido: {rope_scaling_factor!r}.")

    if hidden_size <= 0 or n_heads <= 0 or hidden_size % n_heads != 0:
        raise ValueError(f"Configuración inválida de atención: hidden_size={hidden_size}, n_heads={n_heads}.")
    head_dim = hidden_size // n_heads

    use_qk_norm = bool(
        cfg.get("use_qk_norm", any(k.endswith(".attn.q_norm.weight") for k in state))
    )
    raw_num_experts = cfg.get("num_experts", 0) or 0
    if isinstance(raw_num_experts, bool):
        raise ValueError(f"num_experts inválido en la configuración: {raw_num_experts!r}.")
    try:
        num_experts = int(raw_num_experts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"num_experts inválido en la configuración: {raw_num_experts!r}.") from exc
    if num_experts < 0:
        raise ValueError(f"num_experts debe ser >= 0, recibido {num_experts}.")
    raw_topk = cfg.get("num_experts_per_tok", 2)
    if raw_topk is None:
        raw_topk = 2
    if isinstance(raw_topk, bool):
        raise ValueError(f"num_experts_per_tok inválido en la configuración: {raw_topk!r}.")
    try:
        num_experts_per_tok = int(raw_topk)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"num_experts_per_tok inválido en la configuración: {raw_topk!r}.") from exc
    if num_experts > 0:
        if not use_qk_norm:
            raise ValueError(
                "No se puede exportar SparseMoE (num_experts > 0) con use_qk_norm=False a GGUF: "
                "llama.cpp no tiene una arquitectura MoE compatible sin QK-Norm y expertos "
                "compartidos. Usa un checkpoint con use_qk_norm=True (MiLLM v3)."
            )
        if num_experts_per_tok < 1 or num_experts_per_tok > num_experts:
            raise ValueError(
                f"num_experts_per_tok inválido ({num_experts_per_tok}) para num_experts={num_experts}."
            )
        arch = "qwen3moe"
    else:
        arch = "qwen3" if use_qk_norm else "llama"
    rope_scaling_type = str(cfg.get("rope_scaling_type", "linear")).strip().lower()
    if rope_scaling_type not in ("linear", "yarn"):
        raise ValueError(
            f"rope_scaling_type inválido: {cfg.get('rope_scaling_type')!r} (se esperaba 'linear' o 'yarn')."
        )
    raw_orig_ctx = cfg.get("original_max_position_embeddings")
    if raw_orig_ctx is not None and (
        isinstance(raw_orig_ctx, bool) or not isinstance(raw_orig_ctx, int) or raw_orig_ctx <= 0
    ):
        raise ValueError(
            f"original_max_position_embeddings inválido: {raw_orig_ctx!r} (entero positivo esperado)."
        )
    resolved_name = model_name or (os.path.splitext(os.path.basename(ckpt_str))[0] or "MiLLM-ES")

    norm_cfg = dict(cfg)
    norm_cfg["num_hidden_layers"] = num_layers
    ordered_tensors = _collect_ordered_tensors(norm_cfg, state, use_qk_norm=use_qk_norm)
    tok_info = _load_tokenizer_for_gguf(tok_str, vocab_size=vocab_size)

    kv_entries: List[Tuple[str, Any, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, resolved_name),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("general.file_type", GGUF_TYPE_UINT32, _FILE_TYPE_BY_QUANT[quant]),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, max_pos),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, hidden_size),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, num_layers),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, intermediate_size),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv_heads),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta),
    ]
    if num_experts > 0:
        kv_entries.extend(
            [
                (f"{arch}.expert_count", GGUF_TYPE_UINT32, num_experts),
                (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, num_experts_per_tok),
                (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, intermediate_size),
            ]
        )
    if rope_scaling_factor > 1.0:
        if raw_orig_ctx is not None:
            orig_ctx = int(raw_orig_ctx)
        else:
            orig_ctx = max(1, int(round(max_pos / rope_scaling_factor)))
        kv_entries.extend(
            [
                (f"{arch}.rope.scaling.type", GGUF_TYPE_STRING, rope_scaling_type),
                (f"{arch}.rope.scaling.factor", GGUF_TYPE_FLOAT32, rope_scaling_factor),
                (f"{arch}.rope.scaling.original_context_length", GGUF_TYPE_UINT32, orig_ctx),
            ]
        )
        if rope_scaling_type == "yarn":
            mscale = 0.1 * math.log(rope_scaling_factor) + 1.0
            kv_entries.extend(
                [
                    (f"{arch}.rope.scaling.yarn_ext_factor", GGUF_TYPE_FLOAT32, 1.0),
                    (f"{arch}.rope.scaling.yarn_beta_fast", GGUF_TYPE_FLOAT32, 32.0),
                    (f"{arch}.rope.scaling.yarn_beta_slow", GGUF_TYPE_FLOAT32, 1.0),
                    (f"{arch}.rope.scaling.yarn_attn_factor", GGUF_TYPE_FLOAT32, mscale),
                ]
            )

    kv_entries.extend(
        [
            ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
            ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "gpt-2"),
            ("tokenizer.ggml.tokens", (GGUF_TYPE_ARRAY, GGUF_TYPE_STRING), tok_info["tokens"]),
            ("tokenizer.ggml.token_type", (GGUF_TYPE_ARRAY, GGUF_TYPE_INT32), tok_info["token_types"]),
            ("tokenizer.ggml.merges", (GGUF_TYPE_ARRAY, GGUF_TYPE_STRING), tok_info["merges"]),
            ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, tok_info["bos_id"]),
            ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, tok_info["eos_id"]),
            ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, tok_info["pad_id"]),
            ("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, tok_info["unk_id"]),
        ]
    )
    if tok_info["eot_id"] is not None:
        kv_entries.append(("tokenizer.ggml.eot_token_id", GGUF_TYPE_UINT32, tok_info["eot_id"]))
    kv_entries.extend(
        [
            ("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, False),
            ("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, False),
        ]
    )

    header_buf = bytearray()
    header_buf += GGUF_MAGIC
    header_buf += struct.pack("<IQQ", GGUF_VERSION, len(ordered_tensors), len(kv_entries))

    for key, vtype, val in kv_entries:
        packed_type, packed_val = _pack_kv_value(vtype, val)
        header_buf += _pack_gguf_str(key)
        header_buf += struct.pack("<I", packed_type)
        header_buf += packed_val

    tensor_specs: List[Tuple[str, Any, int, int, int]] = []
    cur_offset = 0
    for name, arr in ordered_tensors:
        ggml_type = _resolve_ggml_type(arr, quant)
        dims = tuple(int(d) for d in reversed(arr.shape))
        nbytes = _ggml_tensor_nbytes(int(arr.size), ggml_type)
        header_buf += _pack_gguf_str(name)
        header_buf += struct.pack("<I", len(dims))
        for d in dims:
            header_buf += struct.pack("<Q", d)
        header_buf += struct.pack("<IQ", ggml_type, cur_offset)
        tensor_specs.append((name, arr, ggml_type, cur_offset, nbytes))
        cur_offset = _align_up(cur_offset + nbytes, GGUF_DEFAULT_ALIGNMENT)

    pad_len = _align_up(len(header_buf), GGUF_DEFAULT_ALIGNMENT) - len(header_buf)
    if pad_len > 0:
        header_buf += b"\x00" * pad_len

    parent = os.path.dirname(os.path.abspath(out_str))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = out_str + ".tmp"
    try:
        with open(tmp_path, "wb") as fout:
            fout.write(header_buf)
            for _name, arr, ggml_type, _off, nbytes in tensor_specs:
                blob = _encode_tensor_bytes(arr, ggml_type, np)
                if len(blob) != nbytes:
                    raise RuntimeError(f"Tamaño inesperado al codificar '{_name}': {len(blob)} != {nbytes}.")
                fout.write(blob)
                t_pad = _align_up(nbytes, GGUF_DEFAULT_ALIGNMENT) - nbytes
                if t_pad > 0:
                    fout.write(b"\x00" * t_pad)
        os.replace(tmp_path, out_str)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return out_str


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"Fin inesperado del archivo GGUF (esperados {n} bytes, leídos {len(data)}).")
    return data


def _read_gguf_str(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > _MAX_INSPECT_STRING:
        raise ValueError(f"Cadena GGUF demasiado larga: {length} bytes.")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _read_gguf_scalar(fh: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", _read_exact(fh, 1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", _read_exact(fh, 1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", _read_exact(fh, 2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", _read_exact(fh, 2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", _read_exact(fh, 4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", _read_exact(fh, 4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", _read_exact(fh, 4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", _read_exact(fh, 1))[0])
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_str(fh)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", _read_exact(fh, 8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", _read_exact(fh, 8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", _read_exact(fh, 8))[0]
    raise ValueError(f"Tipo GGUF inválido o no soportado: {vtype!r}.")


def _read_gguf_value(fh: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > _MAX_INSPECT_ARRAY:
            raise ValueError(f"Arreglo GGUF demasiado grande: {count} elementos.")
        return [_read_gguf_value(fh, elem_type) for _ in range(count)]
    return _read_gguf_scalar(fh, vtype)


def inspect_gguf_header(path: str) -> Dict[str, Any]:
    """Parsea cabecera, metadatos KV y descriptores de tensores de un archivo GGUF v3 (solo stdlib)."""
    file_path = os.fspath(path)
    with open(file_path, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Magia GGUF inválida en '{file_path}': {magic!r}.")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"Versión GGUF no soportada en '{file_path}': {version} (se esperaba 3).")
        if n_kv > _MAX_INSPECT_KV or n_tensors > _MAX_INSPECT_TENSORS:
            raise ValueError(f"Conteos GGUF fuera de rango: n_kv={n_kv}, n_tensors={n_tensors}.")

        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            kv[key] = _read_gguf_value(fh, vtype)

        tensors: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            if n_dims > 8:
                raise ValueError(f"n_dims inválido para '{name}': {n_dims}.")
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)) if n_dims else ()
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            tensors.append(
                {
                    "name": name,
                    "n_dims": n_dims,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "type_name": GGML_TYPE_NAMES.get(ggml_type, str(ggml_type)),
                    "offset": offset,
                }
            )

        alignment = int(kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0:
            alignment = GGUF_DEFAULT_ALIGNMENT
        data_offset = _align_up(fh.tell(), alignment)

    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "keys": list(kv.keys()),
        "kv": kv,
        "tensor_names": [t["name"] for t in tensors],
        "tensors": tensors,
        "alignment": alignment,
        "data_offset": data_offset,
    }


def generate_ollama_modelfile(
    gguf_filename: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.5,
    top_p: float = 0.9,
    repeat_penalty: float = 1.15,
    num_ctx: int = 1024,
) -> str:
    """Genera el contenido de un Modelfile de Ollama usando la plantilla real de chat de MiLLM."""
    gguf_ref = str(gguf_filename or "").strip()
    if not gguf_ref:
        raise ValueError("gguf_filename no puede estar vacío.")
    if isinstance(num_ctx, bool) or int(num_ctx) <= 0:
        raise ValueError(f"num_ctx debe ser un entero positivo (recibido: {num_ctx!r}).")
    if isinstance(temperature, bool) or not math.isfinite(float(temperature)) or float(temperature) < 0.0:
        raise ValueError(f"temperature debe ser finito y >= 0 (recibido: {temperature!r}).")
    if isinstance(top_p, bool) or not math.isfinite(float(top_p)) or not (0.0 < float(top_p) <= 1.0):
        raise ValueError(f"top_p debe estar en (0, 1] (recibido: {top_p!r}).")
    if (
        isinstance(repeat_penalty, bool)
        or not math.isfinite(float(repeat_penalty))
        or float(repeat_penalty) <= 0.0
    ):
        raise ValueError(f"repeat_penalty debe ser finito y > 0 (recibido: {repeat_penalty!r}).")

    default_sys = "Sos MiLLM-ES, un asistente útil que responde en español y programación."
    sys_text = default_sys if system_prompt is None else str(system_prompt).strip()
    sys_escaped = sys_text.replace('"""', '\\"\\"\\"')

    template_block = (
        'TEMPLATE """{{- if .System }}<|system|>\n'
        "{{ .System }}\n"
        '{{ end }}{{- if .Messages }}{{- range .Messages }}{{- if eq .Role "system" }}<|system|>\n'
        "{{ .Content }}\n"
        '{{ else if eq .Role "user" }}<|user|>\n'
        "{{ .Content }}\n"
        '{{ else if eq .Role "assistant" }}<|assistant|>\n'
        "{{ .Content }}\n"
        "<|end|>\n"
        "{{ end }}{{- end }}{{- else if .Prompt }}<|user|>\n"
        "{{ .Prompt }}\n"
        "{{ end }}<|assistant|>\n"
        "{{ if .Response }}{{ .Response }}\n"
        "<|end|>\n"
        '{{ end }}"""'
    )

    lines = [f"FROM {gguf_ref}", ""]
    if sys_escaped:
        lines.append(f'SYSTEM """{sys_escaped}"""')
        lines.append("")
    lines.extend(
        [
            template_block,
            "",
            f"PARAMETER temperature {float(temperature):g}",
            f"PARAMETER top_p {float(top_p):g}",
            f"PARAMETER repeat_penalty {float(repeat_penalty):g}",
            f"PARAMETER num_ctx {int(num_ctx)}",
            'PARAMETER stop "<|end|>"',
            'PARAMETER stop "<|eos|>"',
            'PARAMETER stop "<|user|>"',
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exporta checkpoints .pt de MiLLM a formato binario GGUF v3 (puro Python/NumPy)."
    )
    parser.add_argument("--ckpt", required=True, help="Ruta al checkpoint .pt de MiLLM.")
    parser.add_argument("--tokenizer", required=True, help="Ruta al archivo tokenizer.json.")
    parser.add_argument("--out", required=True, help="Ruta de salida para el archivo .gguf.")
    parser.add_argument(
        "--quant",
        choices=list(SUPPORTED_QUANTS),
        default="q8_0",
        help="Formato de pesos en GGUF (default: q8_0).",
    )
    parser.add_argument("--name", default=None, help="Nombre opcional en metadata general.name.")
    parser.add_argument(
        "--modelfile",
        default=None,
        help="Ruta opcional donde guardar un Modelfile de Ollama apuntando al .gguf.",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=0,
        help="Tamaño máximo en MB por fragmento .partN del .gguf (0 = sin dividir).",
    )
    args, _ = parser.parse_known_args(argv)

    if args.chunk_mb < 0:
        raise ValueError(f"chunk_mb debe ser >= 0 (recibido: {args.chunk_mb}).")

    out_file = export_gguf(
        ckpt_path=args.ckpt,
        tokenizer_path=args.tokenizer,
        out_path=args.out,
        quant=args.quant,
        model_name=args.name,
    )
    info = inspect_gguf_header(out_file)
    size_mb = os.path.getsize(out_file) / (1024.0 * 1024.0)
    print(
        f">>> Exportado GGUF v{info['version']} ({info['kv'].get('general.architecture')}, "
        f"quant={args.quant}, {info['n_tensors']} tensores, {info['n_kv']} KV, {size_mb:.2f} MB) -> {out_file}",
        flush=True,
    )

    if args.chunk_mb > 0:
        from .merge_models import write_chunks

        num_parts = write_chunks(out_file, chunk_mb=args.chunk_mb)
        print(
            f">>> GGUF dividido en {num_parts} parte(s) .partN <= {args.chunk_mb} MB",
            flush=True,
        )

    if args.modelfile:
        modelfile_path = os.fspath(args.modelfile)
        modelfile_dir = os.path.dirname(os.path.abspath(modelfile_path))
        if modelfile_dir:
            os.makedirs(modelfile_dir, exist_ok=True)
        try:
            rel_gguf = os.path.relpath(os.path.abspath(out_file), modelfile_dir or os.getcwd())
        except ValueError:
            rel_gguf = os.path.abspath(out_file)
        rel_gguf = rel_gguf.replace("\\", "/")
        if not os.path.isabs(rel_gguf) and not rel_gguf.startswith((".", "/")):
            rel_gguf = f"./{rel_gguf}"
        arch = str(info["kv"].get("general.architecture", "qwen3"))
        num_ctx = int(info["kv"].get(f"{arch}.context_length", 1024))
        content = generate_ollama_modelfile(rel_gguf, num_ctx=num_ctx)
        tmp_mf = modelfile_path + ".tmp"
        try:
            with open(tmp_mf, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            os.replace(tmp_mf, modelfile_path)
        except BaseException:
            if os.path.exists(tmp_mf):
                try:
                    os.remove(tmp_mf)
                except OSError:
                    pass
            raise
        print(f">>> Modelfile Ollama guardado en {modelfile_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
