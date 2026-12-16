"""Adaptadores LoRA livianos para MiLLM con imports de PyTorch 100 % perezosos."""

import importlib.util
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_LORA_LINEAR_CLS: Optional[type] = None


def _build_lora_linear_cls() -> type:
    global _LORA_LINEAR_CLS
    if _LORA_LINEAR_CLS is not None:
        return _LORA_LINEAR_CLS

    if importlib.util.find_spec("torch") is None:
        class _MissingTorchLoRALinear:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs
                raise ModuleNotFoundError("Se requiere PyTorch para instanciar LoRALinear.")

        _LORA_LINEAR_CLS = _MissingTorchLoRALinear
        return _LORA_LINEAR_CLS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        """Envoltorio LoRA (W + (alpha / rank) * B @ A) sobre un nn.Linear congelado."""

        def __init__(
            self,
            base_layer: nn.Linear,
            rank: int = 8,
            alpha: float = 16.0,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if not isinstance(base_layer, nn.Linear):
                raise TypeError("LoRALinear requiere una capa torch.nn.Linear.")
            if isinstance(rank, bool) or int(rank) <= 0:
                raise ValueError(f"LoRA rank debe ser > 0, recibido {rank!r}.")
            if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
                raise ValueError(f"LoRA alpha debe ser finito y > 0, recibido {alpha!r}.")
            if isinstance(dropout, bool) or not (0.0 <= float(dropout) < 1.0):
                raise ValueError(f"LoRA dropout debe estar en [0, 1), recibido {dropout!r}.")

            self.base = base_layer
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.rank)
            self.lora_dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

            w = base_layer.weight
            self.lora_A = nn.Parameter(
                torch.empty((self.rank, base_layer.in_features), dtype=w.dtype, device=w.device)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((base_layer.out_features, self.rank), dtype=w.dtype, device=w.device)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            lora_in = self.lora_dropout(x).to(self.lora_A.dtype)
            delta = F.linear(F.linear(lora_in, self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(out.dtype)

        @torch.no_grad()
        def merge(self) -> nn.Linear:
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
            self.base.weight.data.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
            return self.base

    _LORA_LINEAR_CLS = LoRALinear
    return LoRALinear


def __getattr__(name: str) -> Any:
    if name == "LoRALinear":
        cls = _build_lora_linear_cls()
        globals()["LoRALinear"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _resolve_parent_and_attr(root: Any, full_name: str) -> Tuple[Any, str]:
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject_lora(
    model: Any,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGETS,
    dropout: float = 0.0,
    freeze_base: bool = True,
) -> List[str]:
    """Congela pesos base e inyecta LoRALinear en los módulos lineales objetivo."""
    import torch.nn as nn

    if isinstance(rank, bool) or int(rank) <= 0:
        raise ValueError(f"LoRA rank debe ser > 0, recibido {rank!r}.")
    lora_cls = _build_lora_linear_cls()
    targets = set(target_modules)

    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

    candidates: List[Tuple[str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not full_name:
            continue
        leaf = full_name.split(".")[-1]
        if leaf == "lm_head" or leaf not in targets:
            continue
        if isinstance(mod, nn.Linear):
            candidates.append((full_name, mod))

    adapted: List[str] = []
    for full_name, linear_mod in candidates:
        parent, attr = _resolve_parent_and_attr(model, full_name)
        setattr(parent, attr, lora_cls(linear_mod, rank=rank, alpha=alpha, dropout=dropout))
        adapted.append(full_name)
    return adapted


def merge_lora_weights(model: Any) -> int:
    """Fusiona todas las capas LoRALinear en sus nn.Linear base y restaura nombres estándar."""
    lora_cls = _build_lora_linear_cls()
    to_merge = [
        (full_name, mod)
        for full_name, mod in model.named_modules()
        if isinstance(mod, lora_cls)
    ]
    for full_name, lora_mod in to_merge:
        parent, attr = _resolve_parent_and_attr(model, full_name)
        setattr(parent, attr, lora_mod.merge())
    return len(to_merge)


def extract_lora_state_dict(model: Any) -> Dict[str, Any]:
    """Extrae únicamente los tensores lora_A / lora_B del modelo (en CPU)."""
    lora_cls = _build_lora_linear_cls()
    out: Dict[str, Any] = {}
    for full_name, mod in model.named_modules():
        if isinstance(mod, lora_cls):
            out[f"{full_name}.lora_A"] = mod.lora_A.detach().cpu().clone()
            out[f"{full_name}.lora_B"] = mod.lora_B.detach().cpu().clone()
    return out


def save_lora_adapter(
    model: Any,
    path: str,
    rank: Optional[int] = None,
    alpha: Optional[float] = None,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGETS,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Guarda los pesos LoRA y metadatos en un archivo .pt liviano."""
    import torch

    lora_cls = _build_lora_linear_cls()
    inferred_rank = rank
    inferred_alpha = alpha
    for _name, mod in model.named_modules():
        if isinstance(mod, lora_cls):
            if inferred_rank is None:
                inferred_rank = mod.rank
            if inferred_alpha is None:
                inferred_alpha = mod.alpha
            break

    lora_state = extract_lora_state_dict(model)
    if not lora_state:
        raise ValueError("El modelo no contiene capas LoRALinear activas para guardar.")

    out_path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "lora_state": lora_state,
        "rank": int(inferred_rank or 8),
        "alpha": float(inferred_alpha or 16.0),
        "target_modules": list(target_modules),
        "meta": dict(extra_meta or {}),
    }
    torch.save(payload, out_path)
    return out_path


def load_lora_adapter(
    model: Any,
    path: str,
    device: str = "cpu",
    merge: bool = False,
) -> Dict[str, Any]:
    """Carga un adaptador LoRA sobre el modelo (inyectando LoRALinear si aún no existen)."""
    import torch

    ckpt = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "lora_state" not in ckpt:
        raise ValueError(f"Archivo de adaptador LoRA inválido: '{path}'.")

    lora_state = ckpt["lora_state"]
    rank = int(ckpt.get("rank", 8))
    alpha = float(ckpt.get("alpha", 16.0))
    targets = tuple(ckpt.get("target_modules", DEFAULT_LORA_TARGETS))
    lora_cls = _build_lora_linear_cls()

    has_lora = any(isinstance(mod, lora_cls) for _, mod in model.named_modules())
    if not has_lora:
        inject_lora(model, rank=rank, alpha=alpha, target_modules=targets)

    modules_map = dict(model.named_modules())
    loaded_count = 0
    with torch.no_grad():
        for key, tensor in lora_state.items():
            if key.endswith(".lora_A"):
                mod_name = key[: -len(".lora_A")]
                attr = "lora_A"
            elif key.endswith(".lora_B"):
                mod_name = key[: -len(".lora_B")]
                attr = "lora_B"
            else:
                continue
            mod = modules_map.get(mod_name)
            if mod is not None and isinstance(mod, lora_cls):
                param = getattr(mod, attr)
                param.copy_(tensor.to(dtype=param.dtype, device=device))
                loaded_count += 1

    if loaded_count == 0:
        raise ValueError(f"Ninguna capa del modelo coincidió con el adaptador LoRA en '{path}'.")

    if merge:
        merge_lora_weights(model)

    return {
        "rank": rank,
        "alpha": alpha,
        "target_modules": list(targets),
        "tensors_loaded": loaded_count,
        "meta": ckpt.get("meta", {}),
    }
