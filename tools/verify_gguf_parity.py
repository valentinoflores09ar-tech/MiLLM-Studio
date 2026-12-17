#!/usr/bin/env python3
"""Verificador standalone de paridad de pesos y runtime C++ para archivos GGUF v3 de MiLLM."""

import argparse
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_repo_on_path() -> None:
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def decode_gguf_tensor_bytes(
    raw: bytes,
    ggml_type: int,
    shape: Tuple[int, ...],
    np_mod: Any,
) -> Any:
    """Decodifica bytes de un tensor GGUF (F32, F16 o Q8_0) a float32 con el shape original."""
    norm_shape = tuple(int(d) for d in shape)
    if any(d < 0 for d in norm_shape):
        raise ValueError(f"Shape inválido con dimensiones negativas: {norm_shape!r}.")
    numel = 1
    for dim in norm_shape:
        numel *= dim

    if ggml_type == 0:  # GGML_TYPE_F32
        expected = numel * 4
        if len(raw) != expected:
            raise ValueError(
                f"Longitud inválida para tensor F32 {norm_shape!r}: {len(raw)} != {expected} bytes."
            )
        if numel == 0:
            return np_mod.empty(norm_shape, dtype=np_mod.float32)
        return np_mod.frombuffer(raw, dtype="<f4").reshape(norm_shape).astype(np_mod.float32, copy=True)

    if ggml_type == 1:  # GGML_TYPE_F16
        expected = numel * 2
        if len(raw) != expected:
            raise ValueError(
                f"Longitud inválida para tensor F16 {norm_shape!r}: {len(raw)} != {expected} bytes."
            )
        if numel == 0:
            return np_mod.empty(norm_shape, dtype=np_mod.float32)
        return np_mod.frombuffer(raw, dtype="<f2").reshape(norm_shape).astype(np_mod.float32, copy=True)

    if ggml_type == 8:  # GGML_TYPE_Q8_0
        if numel % 32 != 0:
            raise ValueError(
                f"Q8_0 requiere cantidad de elementos múltiplo de 32 (recibido: {numel})."
            )
        n_blocks = numel // 32
        expected = n_blocks * 34
        if len(raw) != expected:
            raise ValueError(
                f"Longitud inválida para tensor Q8_0 {norm_shape!r}: {len(raw)} != {expected} bytes."
            )
        if n_blocks == 0:
            return np_mod.empty(norm_shape, dtype=np_mod.float32)
        q8_dtype = np_mod.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        packed = np_mod.frombuffer(raw, dtype=q8_dtype)
        d = packed["d"].astype(np_mod.float32)[:, None]
        qs = packed["qs"].astype(np_mod.float32)
        return np_mod.ascontiguousarray((d * qs).reshape(norm_shape), dtype=np_mod.float32)

    raise ValueError(f"Tipo GGML no soportado para decodificación: {ggml_type!r}.")


def verify_gguf_weights_parity(
    ckpt_path: str,
    gguf_path: str,
    quant: str = "f16",
    max_diff_f16: float = 1e-3,
    max_diff_q8: float = 2e-2,
) -> Dict[str, Any]:
    """Compara arquitectura, tensores QK-Norm, shapes y pesos decodificados entre checkpoint y GGUF."""
    _ensure_repo_on_path()
    import numpy as np
    from millm_studio.export_gguf import (
        SUPPORTED_QUANTS,
        _collect_ordered_tensors,
        _ggml_tensor_nbytes,
        inspect_gguf_header,
    )
    from millm_studio.numpy_engine import load_checkpoint_without_torch

    quant_norm = str(quant).strip().lower()
    if quant_norm not in SUPPORTED_QUANTS:
        raise ValueError(f"Cuantización no soportada: {quant!r}. Usa una de {SUPPORTED_QUANTS}.")

    threshold = float(max_diff_q8 if quant_norm == "q8_0" else max_diff_f16)
    ckpt_str = os.fspath(ckpt_path)
    gguf_str = os.fspath(gguf_path)

    cfg, state = load_checkpoint_without_torch(ckpt_str)
    info = inspect_gguf_header(gguf_str)

    num_layers = int(
        cfg.get(
            "num_hidden_layers",
            sum(1 for k in state if k.startswith("layers.") and k.endswith(".input_norm.weight")),
        )
    )
    use_qk_norm = bool(
        cfg.get("use_qk_norm", any(k.endswith(".attn.q_norm.weight") for k in state))
    )
    expected_arch = "qwen3" if use_qk_norm else "llama"
    actual_arch = info["kv"].get("general.architecture")

    errors: List[str] = []
    if actual_arch != expected_arch:
        errors.append(
            f"general.architecture='{actual_arch}' no coincide con el esperado '{expected_arch}' "
            f"(use_qk_norm={use_qk_norm})."
        )

    norm_cfg = dict(cfg)
    norm_cfg["num_hidden_layers"] = num_layers
    expected_tensors = _collect_ordered_tensors(norm_cfg, state, use_qk_norm=use_qk_norm)
    tensor_map = {t["name"]: t for t in info["tensors"]}

    if use_qk_norm:
        for i in range(num_layers):
            q_name = f"blk.{i}.attn_q_norm.weight"
            k_name = f"blk.{i}.attn_k_norm.weight"
            if q_name not in tensor_map:
                errors.append(f"Falta tensor esperado de QK-Norm: '{q_name}'.")
            if k_name not in tensor_map:
                errors.append(f"Falta tensor esperado de QK-Norm: '{k_name}'.")
    else:
        unexpected_qk = [
            name
            for name in tensor_map
            if name.endswith(".attn_q_norm.weight") or name.endswith(".attn_k_norm.weight")
        ]
        if unexpected_qk:
            errors.append(
                f"Se encontraron tensores QK-Norm con use_qk_norm=False: {unexpected_qk[:4]}."
            )

    expected_names = {name for name, _ in expected_tensors}
    missing_names = sorted(expected_names - set(tensor_map.keys()))
    extra_names = sorted(set(tensor_map.keys()) - expected_names)
    if missing_names:
        errors.append(f"Faltan tensores en GGUF: {missing_names[:5]}.")
    if extra_names:
        errors.append(f"Tensores inesperados en GGUF: {extra_names[:5]}.")

    data_offset = int(info["data_offset"])
    max_abs_diff = 0.0
    worst_tensor = ""
    checked_tensors = 0

    with open(gguf_str, "rb") as fh:
        for gguf_name, ref_arr in expected_tensors:
            if gguf_name not in tensor_map:
                continue
            spec = tensor_map[gguf_name]
            gguf_shape = tuple(int(d) for d in reversed(spec["dims"]))
            ref_shape = tuple(int(d) for d in ref_arr.shape)
            if gguf_shape != ref_shape:
                errors.append(
                    f"Shape incompatible en '{gguf_name}': GGUF {gguf_shape!r} != ckpt {ref_shape!r}."
                )
                continue

            ggml_type = int(spec["ggml_type"])
            numel = int(ref_arr.size)
            nbytes = _ggml_tensor_nbytes(numel, ggml_type)
            fh.seek(data_offset + int(spec["offset"]))
            raw = fh.read(nbytes)
            if len(raw) != nbytes:
                errors.append(
                    f"Lectura incompleta para '{gguf_name}': {len(raw)} != {nbytes} bytes."
                )
                continue

            decoded = decode_gguf_tensor_bytes(raw, ggml_type, gguf_shape, np)
            ref_f32 = np.asarray(ref_arr, dtype=np.float32)
            if np.isfinite(ref_f32).all() and not np.isfinite(decoded).all():
                errors.append(f"Valores no finitos decodificados en '{gguf_name}'.")
                continue

            diff = float(np.max(np.abs(decoded - ref_f32))) if numel > 0 else 0.0
            checked_tensors += 1
            if not worst_tensor or diff > max_abs_diff:
                max_abs_diff = diff
                worst_tensor = gguf_name
            if diff > threshold:
                errors.append(
                    f"Diferencia en '{gguf_name}' supera el umbral: {diff:.6g} > {threshold:.6g}."
                )

    return {
        "ok": len(errors) == 0,
        "architecture": actual_arch,
        "expected_architecture": expected_arch,
        "use_qk_norm": use_qk_norm,
        "quant": quant_norm,
        "threshold": threshold,
        "n_tensors": int(info["n_tensors"]),
        "checked_tensors": checked_tensors,
        "max_abs_diff": max_abs_diff,
        "worst_tensor": worst_tensor,
        "errors": errors,
    }


def find_llama_binary(explicit_bin: Optional[str] = None) -> Optional[str]:
    """Busca el binario llama-cli o llama-completion en --llama_bin o PATH."""
    if explicit_bin:
        candidate = os.fspath(explicit_bin)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        raise FileNotFoundError(f"No se encontró el binario de llama.cpp en '{explicit_bin}'.")

    for name in ("llama-cli", "llama-completion", "llama-cli.exe", "llama-completion.exe"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def run_llama_cpp_smoke(
    llama_bin: str,
    gguf_path: str,
    prompt: str,
    n_predict: int = 16,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """Ejecuta una generación corta determinística con llama-cli/llama-completion."""
    formatted_prompt = f"<|user|>\n{prompt.strip()}\n<|assistant|>\n"
    cmd = [
        os.fspath(llama_bin),
        "-m",
        os.fspath(gguf_path),
        "-p",
        formatted_prompt,
        "--temp",
        "0",
        "-n",
        str(int(n_predict)),
    ]
    proc = subprocess.run(
        cmd,
        input="",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )
    output = (proc.stdout or "").strip()
    stderr_tail = (proc.stderr or "").strip()[-400:]
    ok = proc.returncode == 0 and bool(output)
    return {
        "ok": ok,
        "returncode": int(proc.returncode),
        "cmd": cmd,
        "output": output,
        "stderr_tail": stderr_tail,
    }


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verifica paridad numérica y de arquitectura entre checkpoint MiLLM y GGUF v3."
    )
    parser.add_argument("--ckpt", default=None, help="Ruta al checkpoint .pt o .safetensors.")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Ruta a tokenizer.json (requerida si --gguf no existe aún y debe exportarse).",
    )
    parser.add_argument("--gguf", default=None, help="Ruta al archivo .gguf a validar o exportar.")
    parser.add_argument(
        "--quant",
        choices=["f16", "q8_0"],
        default="f16",
        help="Cuantización esperada o a exportar si falta --gguf (default: f16).",
    )
    parser.add_argument(
        "--llama_bin",
        default=None,
        help="Ruta opcional al binario llama-cli o llama-completion de llama.cpp.",
    )
    parser.add_argument(
        "--prompt",
        default="Hola, ¿quién sos?",
        help="Prompt de prueba para la validación opcional en runtime C++.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Imprime los pasos de verificación sin exigir archivos existentes ni escribir en disco.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args, _ = parser.parse_known_args(raw_argv)

    ckpt_disp = args.ckpt or "<ruta/al/checkpoint.pt>"
    tok_disp = args.tokenizer or "<ruta/al/tokenizer.json>"
    gguf_disp = args.gguf or "<ruta/al/modelo.gguf>"

    if args.dry_run:
        print("[dry-run] Plan de verificación de paridad GGUF v3:")
        if args.gguf and os.path.exists(args.gguf):
            print(f"  1. Validar GGUF existente: {gguf_disp}")
        else:
            print(
                f"  1. Si no existe '{gguf_disp}', exportar desde '{ckpt_disp}' + '{tok_disp}' "
                f"(quant={args.quant})."
            )
        print(
            f"  2. Inspeccionar cabecera GGUF, arquitectura ('qwen3'/'llama'), tensores QK-Norm, "
            f"shapes y max_abs_diff contra '{ckpt_disp}'."
        )
        print(
            f"  3. Buscar llama-cli/llama-completion (o --llama_bin {args.llama_bin or 'auto'}) "
            f"y ejecutar smoke --temp 0 -n 16 con prompt={args.prompt!r} si está disponible."
        )
        return 0

    if not args.ckpt:
        parser.error("--ckpt es obligatorio cuando no se usa --dry_run.")
    if not args.gguf:
        parser.error("--gguf es obligatorio cuando no se usa --dry_run.")

    ckpt_path = os.fspath(args.ckpt)
    gguf_path = os.fspath(args.gguf)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"No se encontró el checkpoint '{ckpt_path}'.")

    _ensure_repo_on_path()
    quant = args.quant
    quant_explicit = any(tok == "--quant" or tok.startswith("--quant=") for tok in raw_argv)

    if not os.path.isfile(gguf_path):
        if not args.tokenizer:
            raise ValueError(
                f"No existe '{gguf_path}' y falta --tokenizer para exportarlo desde '{ckpt_path}'."
            )
        if not os.path.isfile(args.tokenizer):
            raise FileNotFoundError(f"No se encontró tokenizer.json en '{args.tokenizer}'.")
        from millm_studio.export_gguf import export_gguf

        print(f">>> Exportando GGUF ({quant}) -> {gguf_path}", flush=True)
        export_gguf(ckpt_path, args.tokenizer, gguf_path, quant=quant)
    elif not quant_explicit:
        from millm_studio.export_gguf import inspect_gguf_header

        hdr = inspect_gguf_header(gguf_path)
        ftype = hdr["kv"].get("general.file_type")
        if ftype == 7:
            quant = "q8_0"
            print(">>> Detectado GGUF Q8_0 (general.file_type=7) en archivo existente.", flush=True)
        elif ftype == 0:
            quant = "f32"

    summary = verify_gguf_weights_parity(ckpt_path, gguf_path, quant=quant)
    print(
        f">>> Paridad pesos GGUF: ok={summary['ok']} | arch={summary['architecture']} "
        f"(esperada={summary['expected_architecture']}) | tensores={summary['checked_tensors']}/{summary['n_tensors']} | "
        f"max_abs_diff={summary['max_abs_diff']:.6g} (umbral={summary['threshold']:.6g}, "
        f"peor={summary['worst_tensor']})",
        flush=True,
    )
    if not summary["ok"]:
        for err in summary["errors"]:
            print(f"ERROR: {err}", file=sys.stderr, flush=True)
        return 1

    llama_bin = find_llama_binary(args.llama_bin)
    if not llama_bin:
        print(
            ">>> Prueba runtime C++ omitida: no se encontró 'llama-cli' ni 'llama-completion' "
            "en PATH (ni se pasó --llama_bin).",
            flush=True,
        )
        return 0

    print(f">>> Ejecutando smoke runtime C++ con {llama_bin} (--temp 0 -n 16)...", flush=True)
    smoke = run_llama_cpp_smoke(llama_bin, gguf_path, args.prompt, n_predict=16)
    if not smoke["ok"]:
        print(
            f"ERROR: fallo en runtime llama.cpp (exit={smoke['returncode']}): {smoke['stderr_tail']}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    preview = smoke["output"].replace("\n", " ")[:160]
    print(f">>> Runtime C++ OK (exit=0): {preview}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
