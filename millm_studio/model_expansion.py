"""Expansión de parámetros y especialización de modelos base (MiLLM y Hugging Face Qwen/Llama).

Implementa bajo licencia MIT:
1. ``block_expansion`` (estilo Llama-Pro, Wu et al. 2024): inserta bloques Transformer nuevos
   distribuidos uniformemente con ``o_proj = 0`` y ``down_proj = 0`` (identidad exacta al paso 0:
   cero olvido catastrófico y suma real de parámetros entrenables).
2. ``moe_upcycling`` (estilo Sparse Upcycling, Komatsuzaki et al. 2023): convierte capas MLP
   densas en ``SparseMoE`` de ``num_experts`` expertos especializados por dominio.
3. Funciona 100 % en NumPy + Safetensors sin PyTorch para checkpoints ``MiLLM`` locales, y usa
   PyTorch + ``transformers`` perezosamente cuando se pasa ``--hf_model`` / ``--base_model`` de
   Hugging Face (ej. ``Qwen/Qwen2.5-1.5B-Instruct``) en GPU o Google Colab.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .safetensors_io import load_safetensors, save_safetensors

SUPPORTED_STRATEGIES = ("block_expansion", "moe_upcycling", "lora", "continual_sft")

DOMAIN_CURRICULA: Dict[str, List[Tuple[str, str]]] = {
    "ciberseguridad_defensiva": [
        (
            "¿Cómo mitigar vulnerabilidades de inyección SQL y XSS en una API web?",
            "Usá consultas parametrizadas (prepared statements), validación estricta de esquemas de entrada, escape contextual en plantillas HTML y una política Content-Security-Policy (CSP) sin 'unsafe-inline'.",
        ),
        (
            "¿Qué controles revisar en una auditoría de seguridad de un servidor Linux o servicio en Rust?",
            "1) Principio de mínimo privilegio y usuario sin root; 2) binds loopback para administración y TLS 1.3; 3) hashing Argon2id para credenciales y comparación en tiempo constante; 4) límites de tamaño de payload y timeouts para evitar agotamiento de RAM.",
        ),
        (
            "¿Cómo detectar credenciales expuestas o path traversal en revisión de código?",
            "Verificá que ninguna ruta de usuario se concatene sin canonicalizar y validar prefijo dentro del directorio permitido, y que secretos o tokens jamás se impriman en logs, trazas de error ni respuestas HTTP.",
        ),
    ],
    "programacion_sistemas": [
        (
            "¿Cuándo conviene usar memmap2 y buffers reutilizables en Rust o Python?",
            "Cuando procesás tensores o archivos mayores que la RAM libre: mapeás páginas de solo lectura y procesás un bloque a la vez, manteniendo el RSS pico por debajo de 200 MB incluso en equipos de 4 GB.",
        ),
        (
            "Escribí una función en Python que valide paréntesis balanceados en O(n).",
            "```python\ndef parentesis_balanceados(texto: str) -> bool:\n    pares = {')': '(', ']': '[', '}': '{'}\n    pila = []\n    for ch in texto:\n        if ch in '([{':\n            pila.append(ch)\n        elif ch in pares:\n            if not pila or pila.pop() != pares[ch]:\n                return False\n    return len(pila) == 0\n```",
        ),
    ],
    "razonamiento_verificable": [
        (
            "Si un servidor procesa 240 solicitudes por minuto y optimizamos la latencia para subir el throughput un 25 %, ¿cuántas procesa en 10 minutos?",
            "<think>Throughput inicial: 240 req/min. Con +25 %: 240 * 1.25 = 300 req/min. En 10 minutos: 300 * 10 = 3000 solicitudes.</think>Procesa 3.000 solicitudes en 10 minutos.",
        ),
    ],
    "especialista_espanol": [
        (
            "Resumí en tres puntos claros cómo aprender un tema técnico complejo sin frustrarse.",
            "1) Dividí el tema en bloques chicos que puedas probar en práctica el mismo día. 2) Medí lo que entendiste explicándolo con tus propias palabras sin copiar definiciones. 3) Iterá sobre tus errores reales en vez de releer teoría pasivamente.",
        ),
    ],
}


def count_unique_state_params(state: Dict[str, np.ndarray]) -> int:
    """Cuenta parámetros únicos respetando pesos compartidos (`embed_tokens` == `lm_head`)."""
    has_emb = "embed_tokens.weight" in state
    total = 0
    for name, arr in state.items():
        if name == "lm_head.weight" and has_emb:
            emb = state["embed_tokens.weight"]
            if (arr is emb) or (
                arr.shape == emb.shape and (np.shares_memory(arr, emb) or np.array_equal(arr, emb))
            ):
                continue
        total += int(np.asarray(arr).size)
    return total


def estimate_millm_layer_params(cfg: Dict[str, Any], state: Dict[str, np.ndarray]) -> int:
    """Calcula cuántos parámetros aporta 1 bloque Decoder de MiLLM."""
    layer0_prefix = "layers.0."
    layer_total = sum(int(arr.size) for k, arr in state.items() if k.startswith(layer0_prefix))
    if layer_total > 0:
        return layer_total
    h = int(cfg.get("hidden_size", 640))
    inter = int(cfg.get("intermediate_size", 1728))
    heads = int(cfg.get("num_attention_heads", 10))
    kv = int(cfg.get("num_key_value_heads", 2))
    head_dim = h // max(1, heads)
    return (h * heads * head_dim) + 2 * (h * kv * head_dim) + (heads * head_dim * h) + 3 * (h * inter) + 2 * h


def expand_millm_blocks_numpy(
    cfg: Dict[str, Any],
    state: Dict[str, np.ndarray],
    add_layers: Optional[int] = None,
    add_params_m: float = 0.0,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]:
    """Expande un modelo MiLLM en NumPy insertando bloques identidad estilo Llama-Pro (`o_proj=0`, `down_proj=0`)."""
    base_layers = int(cfg.get("num_hidden_layers", 0))
    if base_layers <= 0:
        raise ValueError("cfg.num_hidden_layers debe ser un entero positivo para expandir bloques.")

    per_layer = estimate_millm_layer_params(cfg, state)
    if add_layers is not None and int(add_layers) > 0:
        extra_layers = int(add_layers)
    elif add_params_m > 0.0:
        extra_layers = max(1, int(round((float(add_params_m) * 1_000_000.0) / max(1, per_layer))))
    else:
        extra_layers = max(1, base_layers // 4)

    base_params = count_unique_state_params(state)

    # Distribuir los bloques nuevos de manera uniforme copiando bloques existentes
    # e inicializando `o_proj` y `down_proj` exactamente en cero para preservar identidad f(x) = x.
    plan_sources: List[Tuple[int, bool]] = []
    inserted = 0
    for idx in range(base_layers):
        plan_sources.append((idx, False))
        target_after = int(round(((idx + 1) * extra_layers) / base_layers))
        while inserted < target_after:
            plan_sources.append((idx, True))
            inserted += 1

    new_state: Dict[str, np.ndarray] = {}
    for k, v in state.items():
        if not k.startswith("layers."):
            if k == "lm_head.weight" and "embed_tokens.weight" in new_state:
                emb = state["embed_tokens.weight"]
                if (v is emb) or (v.shape == emb.shape and np.array_equal(v, emb)):
                    new_state[k] = new_state["embed_tokens.weight"]
                    continue
            new_state[k] = np.asarray(v).copy()

    trainable_new_layers: List[int] = []
    for new_idx, (src_idx, is_new_identity) in enumerate(plan_sources):
        src_prefix = f"layers.{src_idx}."
        dst_prefix = f"layers.{new_idx}."
        if is_new_identity:
            trainable_new_layers.append(new_idx)
        for key, arr in state.items():
            if not key.startswith(src_prefix):
                continue
            suffix = key[len(src_prefix) :]
            copied = np.asarray(arr).copy()
            if is_new_identity and (
                suffix == "attn.o_proj.weight"
                or suffix == "mlp.down_proj.weight"
                or (suffix.startswith("mlp.experts.") and suffix.endswith(".down_proj.weight"))
            ):
                copied.fill(0)
            new_state[dst_prefix + suffix] = copied

    if "embed_tokens.weight" in new_state and "lm_head.weight" in state:
        emb_orig = state["embed_tokens.weight"]
        lm_orig = state["lm_head.weight"]
        if (lm_orig is emb_orig) or (lm_orig.shape == emb_orig.shape and np.array_equal(lm_orig, emb_orig)):
            new_state["lm_head.weight"] = new_state["embed_tokens.weight"]

    new_cfg = dict(cfg)
    new_cfg["num_hidden_layers"] = base_layers + extra_layers
    expanded_params = count_unique_state_params(new_state)

    report = {
        "strategy": "block_expansion",
        "base_layers": base_layers,
        "added_layers": extra_layers,
        "total_layers": base_layers + extra_layers,
        "base_params": base_params,
        "expanded_params": expanded_params,
        "added_params": expanded_params - base_params,
        "trainable_new_layers": trainable_new_layers,
        "identity_preserved": True,
    }
    return new_cfg, new_state, report


def upcycle_millm_to_moe_numpy(
    cfg: Dict[str, Any],
    state: Dict[str, np.ndarray],
    num_experts: int = 4,
    top_k: int = 2,
    jitter_std: float = 1e-3,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]:
    """Convierte un modelo MiLLM denso en `SparseMoE` replicando el MLP en `num_experts` expertos."""
    if int(cfg.get("num_experts", 0)) > 0:
        raise ValueError("El checkpoint ya es SparseMoE (cfg.num_experts > 0).")
    if num_experts < 2 or num_experts > 32:
        raise ValueError("num_experts debe estar entre 2 y 32 para MoE Upcycling.")
    top_k = max(1, min(int(top_k), int(num_experts)))

    num_layers = int(cfg.get("num_hidden_layers", 0))
    hidden_size = int(cfg.get("hidden_size", 0))
    if num_layers <= 0 or hidden_size <= 0:
        raise ValueError("Configuración MiLLM inválida para MoE Upcycling.")

    base_params = count_unique_state_params(state)
    rng = np.random.default_rng(seed)

    new_state: Dict[str, np.ndarray] = {}
    for key, arr in state.items():
        if ".mlp.gate_proj.weight" in key or ".mlp.up_proj.weight" in key or ".mlp.down_proj.weight" in key:
            continue
        new_state[key] = np.asarray(arr).copy()

    for idx in range(num_layers):
        p = f"layers.{idx}."
        gate_w = np.asarray(state[f"{p}mlp.gate_proj.weight"])
        up_w = np.asarray(state[f"{p}mlp.up_proj.weight"])
        down_w = np.asarray(state[f"{p}mlp.down_proj.weight"])
        orig_dtype = gate_w.dtype

        # Router inicializado uniforme (cero) + mínima perturbación para romper simetría
        router = rng.normal(0.0, 1e-3, size=(num_experts, hidden_size)).astype(orig_dtype)
        new_state[f"{p}mlp.gate.weight"] = router

        for e in range(num_experts):
            ep = f"{p}mlp.experts.{e}."
            if e == 0 or jitter_std <= 0.0:
                new_state[f"{ep}gate_proj.weight"] = gate_w.copy()
                new_state[f"{ep}up_proj.weight"] = up_w.copy()
            else:
                g_noise = rng.normal(0.0, jitter_std, size=gate_w.shape).astype(np.float32)
                u_noise = rng.normal(0.0, jitter_std, size=up_w.shape).astype(np.float32)
                new_state[f"{ep}gate_proj.weight"] = (gate_w.astype(np.float32) + g_noise).astype(orig_dtype)
                new_state[f"{ep}up_proj.weight"] = (up_w.astype(np.float32) + u_noise).astype(orig_dtype)
            new_state[f"{ep}down_proj.weight"] = down_w.copy()

    if "embed_tokens.weight" in new_state and "lm_head.weight" in state:
        if np.array_equal(state["lm_head.weight"], state["embed_tokens.weight"]):
            new_state["lm_head.weight"] = new_state["embed_tokens.weight"]

    new_cfg = dict(cfg)
    new_cfg["num_experts"] = int(num_experts)
    new_cfg["num_experts_per_tok"] = int(top_k)
    expanded_params = count_unique_state_params(new_state)

    report = {
        "strategy": "moe_upcycling",
        "num_layers": num_layers,
        "num_experts": int(num_experts),
        "num_experts_per_tok": int(top_k),
        "base_params": base_params,
        "expanded_params": expanded_params,
        "added_params": expanded_params - base_params,
    }
    return new_cfg, new_state, report


def build_domain_seed_dataset(
    out_jsonl: str,
    domain: str = "ciberseguridad_defensiva",
    goal: str = "",
    extra_jsonl: Optional[str] = None,
) -> Dict[str, Any]:
    """Construye un dataset SFT semilla limpio en español para especializar las nuevas capas/expertos."""
    clean_domain = domain.strip().lower() if domain else "especialista_espanol"
    pairs = list(DOMAIN_CURRICULA.get(clean_domain, DOMAIN_CURRICULA["especialista_espanol"]))
    sys_prompt = (
        f"Sos un modelo especializado entrenado en MiLLM-Studio ({clean_domain}). "
        + (f"Objetivo específico: {goal.strip()}" if goal.strip() else "Respondé con precisión técnica y sin relleno.")
    )

    rows: List[Dict[str, str]] = []
    for user_q, assistant_a in pairs:
        rows.append({"system": sys_prompt, "user": user_q, "assistant": assistant_a})

    if extra_jsonl and os.path.isfile(extra_jsonl):
        with open(extra_jsonl, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict) and "user" in obj and "assistant" in obj:
                    rows.append(
                        {
                            "system": str(obj.get("system") or sys_prompt),
                            "user": str(obj["user"]),
                            "assistant": str(obj["assistant"]),
                        }
                    )

    out_dir = os.path.dirname(os.path.abspath(out_jsonl))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as out_fh:
        for row in rows:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"dataset_path": out_jsonl, "num_examples": len(rows), "domain": clean_domain}


def _expand_huggingface_model_torch(
    base_model_id: str,
    out_dir: str,
    strategy: str,
    add_params_m: float,
    add_layers: Optional[int],
) -> Dict[str, Any]:
    """Expande un modelo Hugging Face (ej. Qwen/Llama) en GPU/CPU con PyTorch + transformers."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        raise RuntimeError(
            "Para expandir un modelo Hugging Face externo (ej. Qwen) se requieren 'torch' y 'transformers' "
            "(ejecutá este comando en Google Colab GPU o en un entorno con PyTorch)."
        )
    import copy
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    base_params = sum(p.numel() for p in model.parameters())

    if strategy == "block_expansion" and hasattr(model, "model") and hasattr(model.model, "layers"):
        layers_mod = model.model.layers
        base_n = len(layers_mod)
        per_layer = sum(p.numel() for p in layers_mod[0].parameters())
        extra = (
            int(add_layers)
            if (add_layers is not None and int(add_layers) > 0)
            else max(1, int(round((float(add_params_m) * 1_000_000.0) / max(1, per_layer))))
        )
        new_list = []
        inserted = 0
        trainable_indices: List[int] = []
        for idx in range(base_n):
            new_list.append(layers_mod[idx])
            target_after = int(round(((idx + 1) * extra) / base_n))
            while inserted < target_after:
                cloned = copy.deepcopy(layers_mod[idx])
                with torch.no_grad():
                    for name, param in cloned.named_parameters():
                        if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                            param.zero_()
                trainable_indices.append(len(new_list))
                new_list.append(cloned)
                inserted += 1
        model.model.layers = torch.nn.ModuleList(new_list)
        model.config.num_hidden_layers = len(new_list)
    else:
        trainable_indices = []

    expanded_params = sum(p.numel() for p in model.parameters())
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    return {
        "base_model": base_model_id,
        "strategy": strategy,
        "base_params": int(base_params),
        "expanded_params": int(expanded_params),
        "added_params": int(expanded_params - base_params),
        "trainable_new_layers": trainable_indices,
        "saved_to": out_dir,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="millm_studio expand",
        description="Expande parámetros (Block Expansion / Sparse MoE Upcycling) y especializa modelos MiLLM o Hugging Face (Qwen/Llama).",
    )
    parser.add_argument(
        "--base_model",
        required=True,
        help="Ruta local (.safetensors / .pt) o ID de Hugging Face (ej. Qwen/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--strategy",
        choices=list(SUPPORTED_STRATEGIES),
        default="block_expansion",
        help="Técnica de expansión: block_expansion (+capas identidad), moe_upcycling (+expertos), lora o continual_sft.",
    )
    parser.add_argument(
        "--add_params_m",
        type=float,
        default=250.0,
        help="Parámetros nuevos objetivo a sumar en millones (ej. 500 o 2000 para +2B; default: 250).",
    )
    parser.add_argument(
        "--add_layers",
        type=int,
        default=0,
        help="Cantidad exacta de bloques nuevos a insertar (0 = calcular automáticamente desde --add_params_m).",
    )
    parser.add_argument(
        "--num_experts",
        type=int,
        default=4,
        help="Cantidad de expertos cuando --strategy=moe_upcycling (default: 4).",
    )
    parser.add_argument(
        "--moe_top_k",
        type=int,
        default=2,
        help="Expertos activos por token en moe_upcycling (default: 2).",
    )
    parser.add_argument(
        "--domain",
        default="ciberseguridad_defensiva",
        help="Dominio objetivo para el dataset semilla de especialización.",
    )
    parser.add_argument(
        "--goal",
        default="",
        help="Descripción en lenguaje natural de lo que debe aprender el modelo expandido.",
    )
    parser.add_argument(
        "--extra_jsonl",
        default="",
        help="Ruta opcional a un archivo .jsonl propio de pares user/assistant.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1500,
        help="Pasos objetivo recomendados para registrar en el plan de entrenamiento.",
    )
    parser.add_argument(
        "--dtype",
        choices=["keep", "f16", "f32", "bf16"],
        default="f16",
        help="Precisión al guardar .safetensors expandido (default: f16).",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Carpeta de salida para el checkpoint expandido, dataset semilla y reporte.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinística (default: 42).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    seed_jsonl = os.path.join(args.out_dir, "domain_seed_sft.jsonl")
    ds_info = build_domain_seed_dataset(
        seed_jsonl,
        domain=args.domain,
        goal=args.goal,
        extra_jsonl=args.extra_jsonl or None,
    )

    is_local_file = os.path.isfile(args.base_model)
    if is_local_file:
        from .numpy_engine import load_checkpoint_without_torch

        if args.base_model.lower().endswith(".safetensors"):
            cfg, state = load_safetensors(args.base_model)
        else:
            cfg, state = load_checkpoint_without_torch(args.base_model)

        if args.strategy == "block_expansion":
            new_cfg, new_state, rep = expand_millm_blocks_numpy(
                cfg,
                state,
                add_layers=args.add_layers if args.add_layers > 0 else None,
                add_params_m=args.add_params_m,
            )
        elif args.strategy == "moe_upcycling":
            new_cfg, new_state, rep = upcycle_millm_to_moe_numpy(
                cfg,
                state,
                num_experts=args.num_experts,
                top_k=args.moe_top_k,
                seed=args.seed,
            )
        else:
            new_cfg, new_state = dict(cfg), state
            base_p = count_unique_state_params(state)
            rep = {
                "strategy": args.strategy,
                "base_params": base_p,
                "expanded_params": base_p,
                "added_params": 0,
            }

        out_ckpt = os.path.join(args.out_dir, "expanded_model.safetensors")
        save_safetensors(
            out_ckpt,
            new_state,
            config=new_cfg,
            metadata={"expanded_by": "millm-studio-mit", "strategy": args.strategy, "domain": args.domain},
            dtype=args.dtype,
        )
        rep["saved_to"] = out_ckpt
    else:
        rep = _expand_huggingface_model_torch(
            args.base_model,
            args.out_dir,
            strategy=args.strategy,
            add_params_m=args.add_params_m,
            add_layers=args.add_layers if args.add_layers > 0 else None,
        )

    rep["dataset"] = ds_info
    rep["recommended_steps"] = int(args.steps)
    report_path = os.path.join(args.out_dir, "expansion_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)

    print(
        f">>> Expansión completada ({rep['strategy']}): {rep['base_params']:,} -> {rep['expanded_params']:,} params "
        f"(+{rep['added_params']:,}) | guardado en {rep['saved_to']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
