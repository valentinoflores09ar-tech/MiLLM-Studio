"""Interfaz web local estilo nanochat (100% stdlib + NumPy offline, sin PyTorch)."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import threading
from urllib.parse import urlsplit
import webbrowser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .reasoning import split_reasoning

_MAX_BODY_BYTES = 256 * 1024
_LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_PACKAGE_ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_PACKAGE_ASSETS = {
    "/assets/logo-mark.png": ("logo-mark.png", "image/png"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
}


def _is_safe_ckpt_name(name: str) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name.endswith((".pt", ".safetensors"))
        and os.path.basename(name) == name
        and "/" not in name
        and "\\" not in name
        and ".." not in name
    )


def _validate_number(
    payload: Dict[str, Any],
    key: str,
    default: float,
    min_value: float,
    max_value: float,
    *,
    min_exclusive: bool = False,
) -> float:
    raw = payload.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"El campo '{key}' debe ser numérico.")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"El campo '{key}' debe ser finito.")
    if min_exclusive:
        if not (value > min_value and value <= max_value):
            raise ValueError(f"El campo '{key}' debe estar en ({min_value}, {max_value}].")
    elif not (min_value <= value <= max_value):
        raise ValueError(f"El campo '{key}' debe estar entre {min_value} y {max_value}.")
    return value


def _validate_int(
    payload: Dict[str, Any],
    key: str,
    default: int,
    min_value: int,
    max_value: int,
) -> int:
    raw = payload.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"El campo '{key}' debe ser un entero.")
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        value = int(raw)
    else:
        raise ValueError(f"El campo '{key}' debe ser un entero.")
    if not (min_value <= value <= max_value):
        raise ValueError(f"El campo '{key}' debe estar entre {min_value} y {max_value}.")
    return value


def _validate_bool(payload: Dict[str, Any], key: str, default: bool) -> bool:
    raw = payload.get(key, default)
    if not isinstance(raw, bool):
        raise ValueError(f"El campo '{key}' debe ser booleano.")
    return raw

_DEFAULT_HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MiLLM-Studio v1.2 — Web UI Local</title>
<link rel="icon" href="/favicon.ico" sizes="any" />
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --card: #192234;
    --border: #28354f;
    --text: #e6edf7;
    --muted: #93a4bf;
    --accent: #38bdf8;
    --accent2: #22c55e;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh;
  }
  header {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 12px 18px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
  }
  header h1 { margin: 0; font-size: 1.05rem; letter-spacing: 0.3px; }
  .brand-row { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .brand-logo { display: block; height: 36px; width: auto; flex: 0 0 auto; border-radius: 7px; }
  .badge {
    font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
    background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.35);
  }
  .controls {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 10px 18px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 0.86rem;
  }
  label { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); }
  select, input[type="range"] { accent-color: var(--accent); }
  select {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 8px;
  }
  #chat {
    flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px;
    max-width: 960px; width: 100%; margin: 0 auto;
  }
  .msg { padding: 12px 15px; border-radius: 10px; line-height: 1.5; max-width: 88%; white-space: pre-wrap; }
  .msg.user { align-self: flex-end; background: #1d3557; border: 1px solid #2b4f82; }
  .msg.bot { align-self: flex-start; background: var(--card); border: 1px solid var(--border); width: 100%; max-width: 88%; }
  .meta { font-size: 0.75rem; color: var(--muted); margin-top: 8px; display: flex; gap: 12px; flex-wrap: wrap; }
  details.think, details.trace {
    margin: 8px 0; background: rgba(11,15,23,0.65); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.83rem;
  }
  details summary { cursor: pointer; color: var(--accent); font-weight: 600; }
  .trace-row {
    display: grid; grid-template-columns: 150px 1fr; gap: 8px; padding: 4px 0;
    border-bottom: 1px dashed rgba(255,255,255,0.06); font-family: ui-monospace, Consolas, monospace; font-size: 0.78rem;
  }
  .bar-wrap { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .cand { background: rgba(255,255,255,0.05); border-radius: 4px; padding: 2px 6px; display: inline-flex; align-items: center; gap: 5px; }
  .bar { height: 6px; background: var(--accent2); border-radius: 3px; min-width: 4px; }
  pre { background: #090d14; padding: 10px; border-radius: 6px; overflow-x: auto; border: 1px solid var(--border); }
  footer {
    background: var(--panel); border-top: 1px solid var(--border); padding: 12px 18px;
  }
  form { max-width: 960px; margin: 0 auto; display: flex; gap: 10px; }
  textarea {
    flex: 1; resize: none; min-height: 46px; max-height: 140px; border-radius: 8px; padding: 10px 12px;
    background: var(--card); color: var(--text); border: 1px solid var(--border); font-family: inherit; font-size: 0.95rem;
  }
  button {
    background: var(--accent); color: #06121f; border: none; border-radius: 8px;
    padding: 0 20px; font-weight: 700; cursor: pointer;
  }
  button:disabled { opacity: 0.5; cursor: wait; }
</style>
</head>
<body>
<header>
  <div class="brand-row">
    <img class="brand-logo" src="/assets/logo-mark.png" alt="" width="59" height="36" />
    <h1>MiLLM-Studio v1.2 · Modo Offline (NumPy, 0 PyTorch)</h1>
  </div>
  <span id="statusBadge" class="badge">Cargando estado...</span>
</header>
<div class="controls">
  <label>Checkpoint <select id="ckptSelect"></select></label>
  <label>Precisión
    <select id="quantSelect">
      <option value="fp32">fp32 (más rápido)</option>
      <option value="int8">int8 (mínima RAM)</option>
    </select>
  </label>
  <label>Temp <input id="tempInput" type="range" min="0" max="1.2" step="0.05" value="0.5" /><span id="tempVal">0.50</span></label>
  <label>Max tokens <input id="tokInput" type="range" min="32" max="256" step="16" value="128" /><span id="tokVal">128</span></label>
  <label><input id="showThink" type="checkbox" checked /> Ver &lt;think&gt;</label>
  <label><input id="forceThink" type="checkbox" /> Forzar &lt;think&gt;</label>
  <label><input id="debugTokens" type="checkbox" checked /> Inspector Top-3 tokens</label>
</div>
<main id="chat"></main>
<footer>
  <form id="chatForm">
    <textarea id="msgInput" placeholder="Preguntá algo en español o Python (ej: Escribí una función sumar(a, b))..."></textarea>
    <button id="sendBtn" type="submit">Enviar</button>
  </form>
</footer>
<script>
const chatEl = document.getElementById('chat');
const formEl = document.getElementById('chatForm');
const msgEl = document.getElementById('msgInput');
const sendBtn = document.getElementById('sendBtn');
const ckptSel = document.getElementById('ckptSelect');
const quantSel = document.getElementById('quantSelect');
const tempIn = document.getElementById('tempInput');
const tokIn = document.getElementById('tokInput');
const badgeEl = document.getElementById('statusBadge');
let history = [];

tempIn.oninput = () => document.getElementById('tempVal').textContent = Number(tempIn.value).toFixed(2);
tokIn.oninput = () => document.getElementById('tokVal').textContent = tokIn.value;

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function addMsg(role, text, extra) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (role === 'user') {
    div.textContent = text;
  } else {
    let html = '';
    if (extra && extra.thinking && document.getElementById('showThink').checked) {
      html += `<details class="think" open><summary>Pensamiento (&lt;think&gt;)</summary><pre>${esc(extra.thinking)}</pre></details>`;
    }
    html += `<div>${esc(extra.answer || text)}</div>`;
    if (extra && extra.trace && extra.trace.length) {
      let rows = extra.trace.slice(0, 24).map((st, idx) => {
        const bars = (st.top_k || []).map(([t, p]) => {
          const pct = (p * 100).toFixed(1);
          const w = Math.max(4, Math.round(p * 70));
          return `<span class="cand"><span>${esc(JSON.stringify(t))}</span><span class="bar" style="width:${w}px"></span><span>${pct}%</span></span>`;
        }).join('');
        return `<div class="trace-row"><div>#${idx+1} <b>${esc(JSON.stringify(st.token))}</b> (${(st.prob*100).toFixed(1)}%)</div><div class="bar-wrap">${bars}</div></div>`;
      }).join('');
      html += `<details class="trace"><summary>Inspector Top-3 Tokens (${extra.trace.length} pasos)</summary>${rows}</details>`;
    }
    if (extra) {
      html += `<div class="meta"><span>Modelo: ${esc(extra.ckpt)} (${esc(extra.quant)})</span><span>${extra.tokens} tokens</span><span>${Number(extra.tok_s).toFixed(1)} tok/s</span><span>${Number(extra.sec).toFixed(2)}s</span></div>`;
    }
    div.innerHTML = html;
  }
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

async function loadStatus() {
  const r = await fetch('/api/status');
  const data = await r.json();
  ckptSel.innerHTML = '';
  (data.checkpoints || []).forEach(c => {
    const opt = document.createElement('option');
    opt.value = c; opt.textContent = c;
    if (c === data.default_ckpt) opt.selected = true;
    ckptSel.appendChild(opt);
  });
  if (data.default_int8) quantSel.value = 'int8';
  badgeEl.textContent = data.checkpoints && data.checkpoints.length
    ? `${data.default_ckpt} · ${(data.params_m || 0).toFixed(1)}M Offline`
    : 'Sin checkpoints locales';
}

formEl.onsubmit = async (e) => {
  e.preventDefault();
  const msg = msgEl.value.trim();
  if (!msg || sendBtn.disabled) return;
  addMsg('user', msg);
  msgEl.value = '';
  sendBtn.disabled = true;
  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        message: msg,
        history: history.slice(-3),
        ckpt: ckptSel.value || 'auto',
        int8: quantSel.value === 'int8',
        temperature: Number(tempIn.value),
        top_p: 0.9,
        max_new_tokens: Number(tokIn.value),
        force_think: document.getElementById('forceThink').checked,
        debug_tokens: document.getElementById('debugTokens').checked
      })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Error HTTP ' + resp.status);
    addMsg('bot', data.answer || data.raw, data);
    history.push([msg, data.answer || data.raw]);
    badgeEl.textContent = `${data.ckpt} · ${data.quant} · ${Number(data.tok_s).toFixed(1)} tok/s`;
  } catch (err) {
    addMsg('bot', 'Error: ' + err.message, {answer: 'Error: ' + err.message, ckpt: ckptSel.value, quant: quantSel.value, tokens: 0, sec: 0, tok_s: 0});
  } finally {
    sendBtn.disabled = false;
    msgEl.focus();
  }
};

msgEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    formEl.requestSubmit();
  }
});

loadStatus();
</script>
</body>
</html>
"""


def _list_local_checkpoints(model_dir: str) -> List[str]:
    if not os.path.isdir(model_dir):
        return []
    from .chat_cli import AUTO_CKPT_CANDIDATES

    pts = [
        f
        for f in os.listdir(model_dir)
        if f.endswith((".pt", ".safetensors")) and os.path.isfile(os.path.join(model_dir, f))
    ]
    priority = {name: i for i, name in enumerate(AUTO_CKPT_CANDIDATES)}
    return sorted(pts, key=lambda n: (priority.get(n, 999), n))


def _default_backend_factory(model_dir: str, ckpt_name: str, use_int8: bool):
    from .chat_cli import NumPyChatBackend

    return NumPyChatBackend(model_dir=model_dir, ckpt_name=ckpt_name, use_int8=use_int8)


class WebUIAppState:
    """Estado compartido thread-safe y cache de modelo para el servidor web local."""

    def __init__(
        self,
        model_dir: str,
        default_ckpt: str = "auto",
        default_int8: bool = False,
        backend_factory: Optional[Callable[[str, str, bool], Any]] = None,
    ):
        self.model_dir = model_dir
        self.default_ckpt = default_ckpt
        self.default_int8 = default_int8
        self.backend_factory = backend_factory or _default_backend_factory
        self._lock = threading.Lock()
        self._cache_key: Optional[Tuple[str, bool]] = None
        self._backend: Any = None

    def get_status(self) -> Dict[str, Any]:
        ckpts = _list_local_checkpoints(self.model_dir)
        from .chat_cli import resolve_local_ckpt

        resolved = resolve_local_ckpt(self.model_dir, self.default_ckpt)
        default_name = os.path.basename(resolved) if resolved else (ckpts[0] if ckpts else "")
        params_m = 0.0
        loaded_quant = "int8" if self.default_int8 else "fp32"
        with self._lock:
            if self._backend is not None and hasattr(self._backend, "model"):
                if hasattr(self._backend.model, "param_count"):
                    try:
                        params_m = float(self._backend.model.param_count()) / 1e6
                    except Exception:
                        params_m = 0.0
                loaded_quant = getattr(self._backend, "quant", loaded_quant)
        return {
            "model_dir": self.model_dir,
            "checkpoints": ckpts,
            "default_ckpt": default_name,
            "default_int8": self.default_int8,
            "loaded_quant": loaded_quant,
            "params_m": round(params_m, 2),
        }

    def generate_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from .chat_cli import ChatSettings, format_conversation_prompt, resolve_local_ckpt

        if not isinstance(payload, dict):
            raise ValueError("El cuerpo JSON debe ser un objeto.")
        raw_message = payload.get("message", "")
        if not isinstance(raw_message, str):
            raise ValueError("El campo 'message' debe ser texto.")
        message = raw_message.strip()
        if not message:
            raise ValueError("El campo 'message' no puede estar vacío.")

        raw_ckpt = payload.get("ckpt", self.default_ckpt)
        if raw_ckpt is None or raw_ckpt == "":
            raw_ckpt = "auto"
        if not isinstance(raw_ckpt, str):
            raise ValueError("El campo 'ckpt' debe ser texto.")
        ckpt = "auto" if raw_ckpt == "auto" else raw_ckpt
        if ckpt != "auto" and not _is_safe_ckpt_name(ckpt):
            raise ValueError("Checkpoint no permitido: solo nombres .pt o .safetensors dentro de model_dir.")
        resolved_ckpt = resolve_local_ckpt(self.model_dir, ckpt)
        if resolved_ckpt is not None:
            ckpt = os.path.basename(resolved_ckpt)
        elif ckpt != "auto":
            raise ValueError(f"Checkpoint no encontrado en model_dir: {ckpt}")

        use_int8 = _validate_bool(payload, "int8", self.default_int8)
        force_think = _validate_bool(payload, "force_think", False)
        debug_tokens = _validate_bool(payload, "debug_tokens", True)
        temperature = _validate_number(payload, "temperature", 0.5, 0.0, 1.5)
        top_p = _validate_number(payload, "top_p", 0.9, 0.0, 1.0, min_exclusive=True)
        max_new_tokens = _validate_int(payload, "max_new_tokens", 128, 1, 512)
        repetition_penalty = _validate_number(payload, "repetition_penalty", 1.15, 0.5, 2.0)

        settings = ChatSettings(
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            history_turns=3,
            show_thinking=True,
            force_think=force_think,
            debug_tokens=debug_tokens,
        )
        raw_hist = payload.get("history") or []
        if not isinstance(raw_hist, list):
            raise ValueError("El campo 'history' debe ser una lista.")
        if len(raw_hist) > 20:
            raise ValueError("El campo 'history' es demasiado largo.")
        history: List[Tuple[str, str]] = [
            (str(pair[0]), str(pair[1]))
            for pair in raw_hist
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        ]
        prompt = format_conversation_prompt(history, message, settings.history_turns, force_think=force_think)

        with self._lock:
            key = (ckpt, use_int8)
            if self._backend is None or self._cache_key != key:
                self._backend = self.backend_factory(self.model_dir, ckpt, use_int8)
                self._cache_key = key
            raw_text, n_toks, dt = self._backend.reply(prompt, settings)
            trace = list(getattr(self._backend, "last_trace", []))
            ckpt_used = os.path.basename(getattr(self._backend, "ckpt_path", ckpt))
            quant_used = getattr(self._backend, "quant", "int8" if use_int8 else "fp32")

        parse_src = f"<think>\n{raw_text}" if (force_think and "<think" not in raw_text.lower()) else raw_text
        thinking, answer = split_reasoning(parse_src)
        return {
            "raw": raw_text,
            "thinking": thinking,
            "answer": answer or raw_text,
            "tokens": int(n_toks),
            "sec": float(dt),
            "tok_s": float(n_toks) / max(1e-6, float(dt)),
            "trace": trace,
            "ckpt": ckpt_used,
            "quant": quant_used,
        }


def make_handler(app_state: WebUIAppState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _server_port(self) -> int:
            try:
                return int(self.server.server_address[1])
            except Exception:
                return 0

        def _host_is_local(self) -> bool:
            host = self.headers.get("Host", "")
            if not host:
                return False
            try:
                parts = urlsplit("http://" + host)
                port = parts.port or 80
            except ValueError:
                return False
            if (
                parts.username is not None
                or parts.password is not None
                or parts.path not in ("", "/")
                or parts.query
                or parts.fragment
            ):
                return False
            return (parts.hostname or "").lower() in _LOCAL_HOSTNAMES and port == self._server_port()

        def _origin_is_local(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            try:
                parts = urlsplit(origin)
                port = parts.port or 80
            except ValueError:
                return False
            if parts.scheme.lower() != "http":
                return False
            if (
                parts.username is not None
                or parts.password is not None
                or parts.path not in ("", "/")
                or parts.query
                or parts.fragment
            ):
                return False
            return (parts.hostname or "").lower() in _LOCAL_HOSTNAMES and port == self._server_port()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if self.headers.get("Host") and not self._host_is_local():
                self._send_json(403, {"error": "Host no permitido."})
                return
            asset = _PACKAGE_ASSETS.get(path)
            if asset is not None:
                filename, content_type = asset
                try:
                    with open(os.path.join(_PACKAGE_ASSETS_DIR, filename), "rb") as fh:
                        body = fh.read()
                except OSError:
                    self._send_json(404, {"error": "Recurso no encontrado."})
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/":
                body = _DEFAULT_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/status":
                self._send_json(200, app_state.get_status())
                return
            self._send_json(404, {"error": f"Ruta no encontrada: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/chat":
                self._send_json(404, {"error": f"Ruta no encontrada: {path}"})
                return
            if not self._host_is_local():
                self._send_json(403, {"error": "Host no permitido."})
                return
            if not self._origin_is_local():
                self._send_json(403, {"error": "Origin no permitido."})
                return
            content_type = self.headers.get("Content-Type", "")
            if content_type.split(";", 1)[0].strip().lower() != "application/json":
                self._send_json(415, {"error": "Content-Type debe ser application/json."})
                return
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                self._send_json(411, {"error": "Falta el encabezado Content-Length."})
                return
            try:
                length = int(length_header)
            except (TypeError, ValueError):
                self._send_json(400, {"error": "Content-Length inválido."})
                return
            if length < 0:
                self._send_json(400, {"error": "Content-Length inválido."})
                return
            if length > _MAX_BODY_BYTES:
                self.close_connection = True
                self._send_json(
                    413,
                    {"error": f"El cuerpo supera el máximo permitido ({_MAX_BODY_BYTES} bytes)."},
                )
                return
            raw = self.rfile.read(length) if length > 0 else b""
            if len(raw) != length:
                self._send_json(400, {"error": "Cuerpo incompleto."})
                return
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "JSON inválido."})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "El cuerpo JSON debe ser un objeto."})
                return
            try:
                result = app_state.generate_chat(payload)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception:
                self._send_json(500, {"error": "Error interno al procesar la solicitud."})
            else:
                self._send_json(200, result)

    return _Handler


def create_server(
    host: str,
    port: int,
    model_dir: str,
    default_ckpt: str = "auto",
    default_int8: bool = False,
    backend_factory: Optional[Callable[[str, str, bool], Any]] = None,
) -> ThreadingHTTPServer:
    state = WebUIAppState(
        model_dir=model_dir,
        default_ckpt=default_ckpt,
        default_int8=default_int8,
        backend_factory=backend_factory,
    )
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .chat_cli import default_local_dir

    parser = argparse.ArgumentParser(description="Interfaz web local offline para MiLLM-Studio (estilo nanochat).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model_dir", default=default_local_dir())
    parser.add_argument("--ckpt", default="auto")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        default_ckpt=args.ckpt,
        default_int8=args.int8,
    )
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f">>> MiLLM-Studio Web UI activa en {url}", flush=True)
    print(f">>> Carpeta modelo: {args.model_dir} | Ctrl+C para cerrar.", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n>>> Web UI cerrada.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
