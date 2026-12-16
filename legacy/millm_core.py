# LEGACY - millm_core.py (parte 1 de 5). Historico: NO lo importa millm_studio.
"""MiLLM-ES-Pro (LEGACY): nucleo historico de los scripts 40-43 y la fusion.

ADVERTENCIA: archivo LEGACY conservado solo como historial. El paquete
`millm_studio` NO lo importa ni lo usa, y la API es antigua (CFG propio,
funciones sueltas), por lo que no hay garantias de compatibilidad.

Los nombres de capas de este archivo NO coinciden con `millm_studio/model.py`:
aqui se usan `input_layernorm` y `post_attention_layernorm`, mientras que la
arquitectura actual v1/v2 usa `input_norm` y `post_attn_norm`. Un checkpoint
entrenado con este codigo NO carga directo con `millm_studio` (y viceversa).

Incluye el modelo, el tokenizer, checkpoints .pt con dict plano (config, model
fp16, step, stage, metrics) compatibles con RestrictedTorchUnpickler, particion
y reensamblado en trozos de 45 MB con sha256, optimizadores Muon + AdamW,
schedule WSD, perdida enmascarada, generacion y smoke test.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import time
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

CFG = {
    "vocab_size": 16384, "hidden_size": 640, "num_hidden_layers": 10,
    "num_attention_heads": 10, "num_key_value_heads": 2, "head_dim": 64,
    "intermediate_size": 1728, "max_position_embeddings": 512,
    "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "use_qk_norm": True,
    "z_loss_weight": 1e-4,
}
PAD, BOS, EOS, SYS, USER, ASSIST, END = range(7)
SEQ = CFG["max_position_embeddings"]
SMOKE_PROMPTS = [
    "hola", "que decis", "Hola, ¿quién sos?",
    "Escribí una función sumar(a, b) en Python",
    "¿Qué es una variable en Python?", "¿Por qué el cielo es azul?",
]


def log(msg):
    print(msg, flush=True)


# ---------------- dispositivo y tokenizer ----------------
def setup_device():
    if not torch.cuda.is_available():
        log("[aviso] no hay GPU: solo sirve para pruebas en CPU")
        return torch.device("cpu"), torch.float32, False
    major = torch.cuda.get_device_capability(0)[0]
    # T4 es sm_75 (sin bf16 nativo): fp16 + GradScaler. L4/A100 (sm_80+): bf16.
    amp = torch.bfloat16 if major >= 8 else torch.float16
    prec = "bf16" if major >= 8 else "fp16 + GradScaler"
    log(f"[gpu] {torch.cuda.get_device_name(0)} | precision={prec}")
    return torch.device("cuda"), amp, major < 8


def load_tokenizer(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(path)
    if tok.get_vocab_size() != CFG["vocab_size"]:
        raise ValueError(f"tokenizer con {tok.get_vocab_size()} tokens, se esperaban {CFG['vocab_size']}")
    return tok


def enc(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


# ---------------- transferencia por partes y checkpoints ----------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_file(path, chunk_mb=45.0):
    chunk, i = int(chunk_mb * 1024 * 1024), 0
    with open(path, "rb") as src:
        while True:
            data = src.read(chunk)
            if not data:
                break
            with open(f"{path}.part{i}", "wb") as dst:
                dst.write(data)
            i += 1
    log(f"[ckpt] {path} dividido en {i} partes de <= {chunk_mb:g} MB")


def ensure_file(path):
    """Devuelve path. Si no existe pero hay path.part0, path.part1, ..., los reensambla y verifica sha256."""
    if os.path.exists(path):
        return path
    parts = [p for p in glob.glob(path + ".part*") if p.rsplit(".part", 1)[-1].isdigit()]
    if not parts:
        return None
    idx = sorted(int(p.rsplit(".part", 1)[-1]) for p in parts)
    if idx != list(range(len(idx))):
        raise RuntimeError(f"faltan partes de {path}: encontradas {idx}")
    with open(path, "wb") as out:
        for i in idx:
            with open(f"{path}.part{i}", "rb") as src:
                shutil.copyfileobj(src, out, 1 << 20)
    log(f"[ckpt] reensamblado {path} desde {len(idx)} partes")
    if os.path.exists(path + ".sha256"):
        with open(path + ".sha256") as f:
            ref = f.read().split()[0]
        if sha256_file(path) != ref:
            raise RuntimeError(f"sha256 no coincide en {path}: revisa la transferencia")
        log("[ckpt] sha256 verificado")
    return path


def save_checkpoint(model, path, step, stage, metrics, chunk_mb=45.0):
    """Dict plano: config, model (OrderedDict fp16 en CPU), step, stage, metrics."""
    out, memo = OrderedDict(), {}
    for k, v in model.state_dict().items():
        key = (v.data_ptr(), tuple(v.shape))  # lm_head y embed_tokens comparten storage
        if key not in memo:
            memo[key] = v.detach().to(torch.float16).cpu().contiguous()
        out[k] = memo[key]
    payload = {"config": dict(CFG), "model": out, "step": int(step), "stage": str(stage),
               "metrics": {k: float(v) for k, v in metrics.items()}}
    tmp = path + ".tmp"
    torch.save(payload, tmp, _use_new_zipfile_serialization=True)
    os.replace(tmp, path)
    digest = sha256_file(path)
    with open(path + ".sha256", "w") as f:
        f.write(f"{digest}  {os.path.basename(path)}\n")
    split_file(path, chunk_mb)
    log(f"[ckpt] guardado {path} ({os.path.getsize(path) / 1e6:.1f} MB) sha256={digest[:12]}")


def load_init(model, path):
    path = ensure_file(path)
    if path is None:
        raise FileNotFoundError("no encuentro el checkpoint ni sus partes .partN")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg_ck = ck.get("config", {})
    for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
              "num_key_value_heads", "head_dim", "intermediate_size"):
        if k in cfg_ck and int(cfg_ck[k]) != CFG[k]:
            raise ValueError(f"config incompatible en {k}: checkpoint={cfg_ck[k]}, script={CFG[k]}")
    res = model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    bad = [k for k in res.missing_keys if k != "lm_head.weight"] + list(res.unexpected_keys)
    if bad:
        raise ValueError(f"las claves no coinciden con model.py: {bad[:6]}")
    log(f"[init] {path} cargado | step previo {ck.get('step')} | stage {ck.get('stage')}")
    return path


def save_resume(model, opts, step, out):
    path = out + ".resume.pt"
    torch.save({"model": {k: v.detach().float().cpu() for k, v in model.state_dict().items()},
                "opts": [o.state_dict() for o in opts], "step": int(step)}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_resume(model, opts, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    for o, sd in zip(opts, ck["opts"]):
        o.load_state_dict(sd)
    log(f"[resume] continúo desde el step {ck['step']}")
    return int(ck["step"])


# ---------------- modelo (mismos nombres de capas que model.py) ----------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(T, head_dim, theta, device="cpu"):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos(), emb.sin()


def rot_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.H, self.KV, self.D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.q_proj = nn.Linear(c["hidden_size"], self.H * self.D, bias=False)
        self.k_proj = nn.Linear(c["hidden_size"], self.KV * self.D, bias=False)
        self.v_proj = nn.Linear(c["hidden_size"], self.KV * self.D, bias=False)
        self.o_proj = nn.Linear(self.H * self.D, c["hidden_size"], bias=False)
        self.qk_norm = c["use_qk_norm"]
        if self.qk_norm:
            self.q_norm = RMSNorm(self.D, c["rms_norm_eps"])
            self.k_norm = RMSNorm(self.D, c["rms_norm_eps"])

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.KV, self.D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.KV, self.D).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = cos[:T].to(q.dtype), sin[:T].to(q.dtype)
        q = q * cos + rot_half(q) * sin
        k = k * cos + rot_half(k) * sin
        r = self.H // self.KV
        k, v = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.H * self.D))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def forward(self, x, cos, sin):
        x = x + self.attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class MiLLM(nn.Module):
    def __init__(self, c=CFG):
        super().__init__()
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList(Block(c) for _ in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        self.lm_head.weight = self.embed_tokens.weight  # pesos atados
        cos, sin = rope_tables(c["max_position_embeddings"], c["head_dim"], c["rope_theta"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.grad_ckpt = False

    def forward(self, ids):
        h = self.embed_tokens(ids)
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                h = ckpt.checkpoint(layer, h, self.cos, self.sin, use_reentrant=False)
            else:
                h = layer(h, self.cos, self.sin)
        return self.lm_head(self.norm(h))


# ---------------- optimizadores y schedule ----------------
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    flip = X.size(0) > X.size(1)
    if flip:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if flip else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                st["buf"].mul_(g["momentum"]).add_(p.grad)
                upd = newton_schulz(p.grad.add(st["buf"], alpha=g["momentum"]))
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd.to(p.dtype), alpha=-g["lr"] * scale)


def make_optimizers(model, args):
    hidden, rest = [], []
    for name, p in model.named_parameters():
        use_muon = p.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name and not args.no_muon
        (hidden if use_muon else rest).append(p)
    opts = [torch.optim.AdamW(rest, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)]
    if hidden:
        opts.append(Muon(hidden, lr=args.muon_lr))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


def wsd_factor(prog, warmup=0.03, decay=0.2, final=0.1):
    """Warmup lineal, fase estable y decaimiento lineal hasta final * pico. Devuelve un factor."""
    if prog < warmup:
        return max(prog / warmup, 1e-3)
    if prog < 1.0 - decay:
        return 1.0
    return 1.0 - (1.0 - final) * min((prog - (1.0 - decay)) / decay, 1.0)


# ---------------- lotes, perdida enmascarada, validacion ----------------
def to_batch(rows, masks=None, L=SEQ):
    """rows: listas de ids. masks: listas 0/1 (None = todo es real). Devuelve inp, tgt, tm."""
    B = len(rows)
    x = torch.full((B, L), PAD, dtype=torch.long)
    m = torch.zeros((B, L), dtype=torch.bool)
    for i, r in enumerate(rows):
        n = min(len(r), L)
        x[i, :n] = torch.tensor(r[:n], dtype=torch.long)
        m[i, :n] = True if masks is None else torch.tensor(masks[i][:n], dtype=torch.bool)
    return x[:, :-1], x[:, 1:], m[:, 1:]


def lm_loss(logits, tgt, tm, z_w):
    logits = logits.float()
    n = tm.sum().clamp(min=1)
    lab = tgt.masked_fill(~tm, -100)
    ce_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab.reshape(-1),
                             ignore_index=-100, reduction="sum")
    loss = ce_sum / n
    if z_w > 0:
        lse = torch.logsumexp(logits, dim=-1)
        loss = loss + z_w * ((lse ** 2) * tm).sum() / n
    return loss, ce_sum.detach() / n


@torch.no_grad()
def eval_loss(model, batches, dev, amp):
    was = model.training
    model.eval()
    tot = 0.0
    for inp, tgt, tm in batches:
        inp, tgt, tm = inp.to(dev), tgt.to(dev), tm.to(dev)
        with torch.autocast(device_type=dev.type, dtype=amp, enabled=dev.type == "cuda"):
            logits = model(inp)
        tot += lm_loss(logits, tgt, tm, 0.0)[1].item()
    model.train(was)
    return tot / max(len(batches), 1)


def make_val_batches(items, B):
    out = []
    for i in range(0, len(items), B):
        chunk = items[i:i + B]
        out.append(to_batch([c[0] for c in chunk], [c[1] for c in chunk]))
    return out


def dump_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for ids, msk in items:
            f.write(json.dumps({"ids": ids, "mask": msk}) + "\n")


# ---------------- generacion y smoke test ----------------
@torch.no_grad()
def generate_ids(model, tok, prompt, dev, amp, max_new=160, temperature=0.45, top_p=0.9, rep=1.15):
    was = model.training
    model.eval()
    ids = [USER] + enc(tok, "\n" + prompt + "\n") + [ASSIST] + enc(tok, "\n")
    out = []
    for _ in range(max_new):
        ctx = torch.tensor([ids[-SEQ:]], device=dev)
        with torch.autocast(device_type=dev.type, dtype=amp, enabled=dev.type == "cuda"):
            logits = model(ctx)[0, -1].float()
        if rep > 1.0:
            seen = torch.tensor(sorted(set(ids[-SEQ:])), device=dev)
            vals = logits[seen]
            logits[seen] = torch.where(vals < 0, vals * rep, vals / rep)
        probs = torch.softmax(logits / max(temperature, 1e-4), dim=-1)
        sp, si = probs.sort(descending=True)
        sp = sp * ((sp.cumsum(0) - sp) <= top_p).float()
        nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])
        if nxt in (END, EOS):
            break
        ids.append(nxt)
        out.append(nxt)
    model.train(was)
    return out


def smoke_test(model, tok, dev, amp):
    log("\n[smoke] temperature=0.45 top_p=0.9 repetition_penalty=1.15")
    for p in SMOKE_PROMPTS:
        text = tok.decode(generate_ids(model, tok, p, dev, amp)).strip()
        log(f"> {p}\n  {text}\n")


# ---------------- CLI, preparacion, entrenamiento y cierre ----------------
def base_args(desc, steps, lr, muon_lr, wd, init, out):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--steps", type=int, default=steps, help="pasos totales (define el schedule WSD)")
    p.add_argument("--lr", type=float, default=lr, help="pico AdamW")
    p.add_argument("--muon-lr", type=float, default=muon_lr, help="pico Muon")
    p.add_argument("--wd", type=float, default=wd)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-hours", type=float, default=0.0, help="corta esta sesion tras N horas y guarda resume")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--chunk-mb", type=float, default=45.0)
    p.add_argument("--init", default=init)
    p.add_argument("--out", default=out)
    p.add_argument("--tokenizer", default="/content/tokenizer.json")
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--grad-ckpt", action="store_true", help="activalo si la VRAM no alcanza")
    p.add_argument("--no-muon", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    return p


def prepare(args, build_data=None, val_name="val"):
    dev, amp, use_scaler = setup_device()
    tok = load_tokenizer(args.tokenizer)
    model = MiLLM(CFG).to(dev)
    model.grad_ckpt = args.grad_ckpt
    log(f"[modelo] {sum(p.numel() for p in model.parameters()):,} parametros (esperado 53,508,480)")
    load_init(model, args.init)
    S = {"dev": dev, "amp": amp, "scaler": use_scaler, "tok": tok, "model": model,
         "train": None, "val": [], "opts": []}
    if build_data is not None:
        S["train"], val_items = build_data(tok, args)
        S["val"] = make_val_batches(val_items, args.batch_size)
        if val_items:
            folder = os.path.dirname(os.path.abspath(args.out))
            dump_jsonl(os.path.join(folder, f"val_{val_name}.jsonl"), val_items)
        if S["val"]:
            l0 = eval_loss(model, S["val"], dev, amp)
            log(f"[init] perdida inicial en validacion: {l0:.3f} (ln V = {math.log(CFG['vocab_size']):.2f})")
            if l0 > 7.0:
                log("[aviso] perdida inicial alta: revisa que model.py tenga la misma arquitectura (RoPE, QK-norm, GQA)")
    S["opts"] = make_optimizers(model, args)
    args.resume_step = 0
    if args.resume and os.path.exists(args.out + ".resume.pt"):
        args.resume_step = load_resume(model, S["opts"], args.out + ".resume.pt")
    return S


def train_loop(S, args, stage):
    model, opts, dev, amp = S["model"], S["opts"], S["dev"], S["amp"]
    scaler = torch.cuda.amp.GradScaler(enabled=S["scaler"])
    step, t0, last = args.resume_step, time.time(), time.time()
    acc_loss, acc_n, acc_tok = 0.0, 0, 0
    model.train()
    while step < args.steps:
        if args.max_hours > 0 and time.time() - t0 > args.max_hours * 3600:
            break
        f = wsd_factor(step / args.steps, args.warmup)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * f
        for _ in range(args.grad_accum):
            inp, tgt, tm = (t.to(dev) for t in next(S["train"]))
            with torch.autocast(device_type=dev.type, dtype=amp, enabled=dev.type == "cuda"):
                logits = model(inp)
            loss, ce = lm_loss(logits, tgt, tm, CFG["z_loss_weight"])
            scaler.scale(loss / args.grad_accum).backward()
            acc_loss += ce.item()
            acc_n += 1
            acc_tok += int(tm.sum())
        for o in opts:
            scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            scaler.step(o)
        scaler.update()
        for o in opts:
            o.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0:
            now = time.time()
            vram = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
            eta = (now - t0) / max(step - args.resume_step, 1) * (args.steps - step) / 60
            log(f"[{stage}] step {step}/{args.steps} | loss {acc_loss / acc_n:.4f} | "
                f"lr {args.lr * f:.2e} | {acc_tok / max(now - last, 1e-6):,.0f} tok/s | "
                f"VRAM pico {vram:.2f} GB | ETA ~{eta:.0f} min")
            acc_loss, acc_n, acc_tok, last = 0.0, 0, 0, now
        if S["val"] and step % args.val_every == 0:
            log(f"[{stage}] step {step} | val_loss {eval_loss(model, S['val'], dev, amp):.4f}")
        if step % args.save_every == 0:
            save_resume(model, opts, step, args.out)
    return step


def finish(S, args, stage, step):
    save_resume(S["model"], S["opts"], step, args.out)
    if step >= args.steps:
        vl = eval_loss(S["model"], S["val"], S["dev"], S["amp"]) if S["val"] else float("nan")
        save_checkpoint(S["model"], args.out, step, stage, {"val_loss": vl, "steps": step}, args.chunk_mb)
    else:
        log(f"[sesion] parcial: {step}/{args.steps}. Volve a correr con --resume para seguir.")
    smoke_test(S["model"], S["tok"], S["dev"], S["amp"])
