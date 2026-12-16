"""Arquitectura MiLLM v1/v2 en PyTorch puro: GQA, RoPE, SwiGLU, RMSNorm, QK-Norm y z-Loss."""

from dataclasses import asdict, dataclass, fields
import math
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiLLMConfig:
    vocab_size: int = 16384
    hidden_size: int = 640
    num_hidden_layers: int = 10
    num_attention_heads: int = 10
    num_key_value_heads: int = 2
    intermediate_size: int = 1728
    max_position_embeddings: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    use_qk_norm: bool = True
    z_loss_weight: float = 1e-4
    rope_scaling_factor: float = 1.0

    def __post_init__(self) -> None:
        int_fields = (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "max_position_embeddings",
        )
        for name in int_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"MiLLMConfig.{name} debe ser un entero positivo, recibido {value!r}.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "MiLLMConfig.num_attention_heads debe ser divisible por num_key_value_heads."
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "MiLLMConfig.hidden_size debe ser divisible por num_attention_heads."
            )
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 2 != 0:
            raise ValueError(f"MiLLMConfig.head_dim debe ser par para RoPE, recibido {head_dim}.")
        if not math.isfinite(float(self.rope_theta)) or self.rope_theta <= 0.0:
            raise ValueError("MiLLMConfig.rope_theta debe ser finito y positivo.")
        if not math.isfinite(float(self.rms_norm_eps)) or self.rms_norm_eps < 0.0:
            raise ValueError("MiLLMConfig.rms_norm_eps debe ser finito y no negativo.")
        if not math.isfinite(float(self.z_loss_weight)) or self.z_loss_weight < 0.0:
            raise ValueError("MiLLMConfig.z_loss_weight debe ser finito y no negativo.")
        if (
            isinstance(self.rope_scaling_factor, bool)
            or not math.isfinite(float(self.rope_scaling_factor))
            or float(self.rope_scaling_factor) < 1.0
        ):
            raise ValueError("MiLLMConfig.rope_scaling_factor debe ser finito y >= 1.0.")

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    scaling_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(scaling_factor, bool) or not math.isfinite(float(scaling_factor)) or float(scaling_factor) < 1.0:
        raise ValueError(f"scaling_factor debe ser finito y >= 1.0, recibido {scaling_factor!r}.")
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    if float(scaling_factor) > 1.0:
        t = t / float(scaling_factor)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.shape[2]
    c = cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0).to(q.dtype)
    s = sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0).to(q.dtype)
    return (q * c + rotate_half(q) * s), (k * c + rotate_half(k) * s)


class GQAAttention(nn.Module):
    def __init__(self, cfg: MiLLMConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.hidden_size // self.n_heads
        self.use_qk_norm = cfg.use_qk_norm

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        start_pos = past_kv[0].shape[2] if past_kv is not None else 0
        q, k = apply_rope(q, k, cos, sin, start_pos=start_pos)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None

        k_rep = k.repeat_interleave(self.n_rep, dim=1)
        v_rep = v.repeat_interleave(self.n_rep, dim=1)

        if past_kv is None and seq_len > 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        else:
            kv_len = k_rep.shape[2]
            mask = torch.ones((seq_len, kv_len), dtype=torch.bool, device=q.device).tril(diagonal=start_pos)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)

        out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out), new_kv


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: MiLLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: MiLLMConfig):
        super().__init__()
        self.input_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.post_attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        h, new_kv = self.attn(self.input_norm(x), cos, sin, past_kv=past_kv, use_cache=use_cache)
        x = x + h
        x = x + self.mlp(self.post_attn_norm(x))
        return x, new_kv


class MiLLM(nn.Module):
    def __init__(self, cfg: MiLLMConfig):
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing: bool = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        head_dim = cfg.hidden_size // cfg.num_attention_heads
        cos, sin = precompute_rope(
            head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            cfg.rope_scaling_factor,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        resid_std = 0.02 / math.sqrt(2 * self.cfg.num_hidden_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = resid_std if (name.endswith("o_proj") or name.endswith("down_proj")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        device: str = "cpu",
        max_position_embeddings: Optional[int] = None,
        rope_theta: Optional[float] = None,
        rope_scaling_factor: Optional[float] = None,
    ) -> Tuple["MiLLM", MiLLMConfig]:
        """Carga checkpoints tanto v1 (sin qk_norm) como v2 (con qk_norm y z_loss)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        raw_cfg = dict(ckpt.get("config", {}))
        if "use_qk_norm" not in raw_cfg:
            raw_cfg["use_qk_norm"] = False
            raw_cfg.setdefault("z_loss_weight", 0.0)
        if max_position_embeddings is not None:
            raw_cfg["max_position_embeddings"] = int(max_position_embeddings)
        if rope_theta is not None:
            raw_cfg["rope_theta"] = float(rope_theta)
        if rope_scaling_factor is not None:
            raw_cfg["rope_scaling_factor"] = float(rope_scaling_factor)
        valid_fields = {f.name for f in fields(MiLLMConfig)}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        cfg = MiLLMConfig(**filtered)
        model = cls(cfg)
        state = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.to(device)
        return model, cfg

    @staticmethod
    def _compute_chunked_ce_and_z_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        z_loss_weight: float,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Calcula CE + z-Loss por bloques para evitar convertir todo (B*T, V) a fp32."""
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1)
        valid_total = int((shift_labels != -100).sum().item())
        if valid_total == 0:
            return logits.sum() * 0.0

        ce_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
        z_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
        total_rows = shift_logits.size(0)
        for start in range(0, total_rows, chunk_size):
            end = min(start + chunk_size, total_rows)
            chunk_logits = shift_logits[start:end].float()
            chunk_labels = shift_labels[start:end]
            ce_sum = ce_sum + F.cross_entropy(
                chunk_logits, chunk_labels, ignore_index=-100, reduction="sum"
            )
            if z_loss_weight > 0.0:
                valid = chunk_labels != -100
                if valid.any():
                    lse = torch.logsumexp(chunk_logits[valid], dim=-1)
                    z_sum = z_sum + (lse * lse).sum()

        loss = ce_sum / valid_total
        if z_loss_weight > 0.0:
            loss = loss + z_loss_weight * (z_sum / valid_total)
        return loss

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ):
        x = self.embed_tokens(input_ids)
        new_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None

        for idx, layer in enumerate(self.layers):
            past_kv = past_key_values[idx] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                x, kv = torch.utils.checkpoint.checkpoint(
                    layer, x, self.rope_cos, self.rope_sin, None, False, use_reentrant=False
                )
            else:
                x, kv = layer(x, self.rope_cos, self.rope_sin, past_kv=past_kv, use_cache=use_cache)
            if use_cache and new_kvs is not None and kv is not None:
                new_kvs.append(kv)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = self._compute_chunked_ce_and_z_loss(
                logits, labels, self.cfg.z_loss_weight, chunk_size=512
            )
        return logits, loss, new_kvs

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_ids: Optional[Tuple[int, ...]] = (2, 6),
        on_token_id: Optional[Callable[[int], None]] = None,
        trace_top_k: int = 0,
        trace_out: Optional[List[dict]] = None,
    ) -> torch.Tensor:
        self.eval()
        max_ctx = self.cfg.max_position_embeddings
        if input_ids.shape[1] >= max_ctx:
            input_ids = input_ids[:, -(max_ctx - 1) :]

        logits, _, past_kvs = self.forward(input_ids, use_cache=True)
        generated = input_ids
        eos_set = set(eos_token_ids or ())

        for _ in range(max_new_tokens):
            if generated.shape[1] >= max_ctx:
                break
            next_logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                seen = generated[0].unique()
                vals = next_logits[0, seen]
                next_logits[0, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)

            trace_probs = None
            if trace_top_k > 0 and trace_out is not None:
                logits_for_trace = (next_logits / max(temperature, 1e-5)) if temperature > 0.0 else next_logits
                trace_probs = F.softmax(logits_for_trace, dim=-1)
                k_top = min(trace_top_k, trace_probs.size(-1))
                top_vals, top_idx = torch.topk(trace_probs, k=k_top, dim=-1)

            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                probs = F.softmax(next_logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = (cum_probs - sorted_probs) > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_tok = torch.gather(sorted_idx, -1, sampled)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)

            tok_val = int(next_tok.item())
            if trace_probs is not None and trace_out is not None:
                trace_out.append(
                    {
                        "token_id": tok_val,
                        "prob": float(trace_probs[0, tok_val].item()),
                        "top_k": [(int(i), float(p)) for i, p in zip(top_idx[0].tolist(), top_vals[0].tolist())],
                    }
                )
            generated = torch.cat([generated, next_tok], dim=1)
            if tok_val in eos_set:
                break
            if on_token_id is not None:
                on_token_id(tok_val)
            logits, _, past_kvs = self.forward(next_tok, past_key_values=past_kvs, use_cache=True)

        return generated
