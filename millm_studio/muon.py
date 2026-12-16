"""Optimizador híbrido Muon + AdamW para entrenar LLMs pequeños más rápido desde cero."""

from typing import Iterable, List, Tuple

import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Ortogonalización iterativa Newton-Schulz (quintic) para matrices 2D."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = G.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum Orthogonalized optimizer para matrices lineales 2D ocultas."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"Muon requiere tensores 2D; recibido shape {tuple(p.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf

                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                aspect_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * aspect_scale)

        return loss


class HybridMuonAdamW:
    """Combina Muon (matrices 2D ocultas) + AdamW (embeddings, lm_head, normas, 1D)."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adamw_lr: float = 6e-4,
        weight_decay: float = 0.1,
    ):
        muon_params: List[torch.nn.Parameter] = []
        adamw_decay: List[torch.nn.Parameter] = []
        adamw_nodecay: List[torch.nn.Parameter] = []
        seen = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed_or_head = ("embed_tokens" in name) or ("lm_head" in name)
            if p.ndim == 2 and not is_embed_or_head:
                muon_params.append(p)
            elif p.ndim >= 2:
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)

        self.base_muon_lr = muon_lr
        self.base_adamw_lr = adamw_lr
        self.optimizers: List[torch.optim.Optimizer] = []
        self.muon_opt = Muon(muon_params, lr=muon_lr, weight_decay=0.01) if muon_params else None
        if self.muon_opt is not None:
            self.optimizers.append(self.muon_opt)

        adam_groups = []
        if adamw_decay:
            adam_groups.append({"params": adamw_decay, "weight_decay": weight_decay})
        if adamw_nodecay:
            adam_groups.append({"params": adamw_nodecay, "weight_decay": 0.0})
        self.adamw_opt = torch.optim.AdamW(adam_groups, lr=adamw_lr, betas=(0.9, 0.95), eps=1e-8)
        self.optimizers.append(self.adamw_opt)

        self.counts: Tuple[int, int] = (
            sum(p.numel() for p in muon_params),
            sum(p.numel() for p in adamw_decay) + sum(p.numel() for p in adamw_nodecay),
        )

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float):
        if self.muon_opt is not None:
            for pg in self.muon_opt.param_groups:
                pg["lr"] = self.base_muon_lr * scale
        for pg in self.adamw_opt.param_groups:
            pg["lr"] = self.base_adamw_lr * scale

    def unscale_clip_step(self, scaler, params: Iterable[torch.nn.Parameter], max_grad_norm: float = 1.0):
        for opt in self.optimizers:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        for opt in self.optimizers:
            scaler.step(opt)
        scaler.update()

    def state_dict(self) -> dict:
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw": self.adamw_opt.state_dict(),
        }

    def load_state_dict(self, state: dict):
        if self.muon_opt is not None and state.get("muon") is not None:
            self.muon_opt.load_state_dict(state["muon"])
        self.adamw_opt.load_state_dict(state["adamw"])
