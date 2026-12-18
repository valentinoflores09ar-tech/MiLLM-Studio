"""Entorno interactivo de chat por terminal para probar MiLLM-ES en modo Colab o local."""

import argparse
from dataclasses import dataclass
import datetime
import importlib.util
import json
import os
import sys
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .colab_runner import exec_code, find_colab_exe
from .reasoning import _supports_ansi, format_reasoning_display, format_token_trace, split_reasoning


def default_local_dir() -> str:
    """Carpeta local por defecto de checkpoints; configurable con MILLM_MODEL_DIR."""
    env = os.environ.get("MILLM_MODEL_DIR", "").strip()
    if env:
        return env
    return str(Path.home() / ".gemini" / "antigravity" / "scratch" / "mi-llm-pro-53m")


DEFAULT_LOCAL_DIR = default_local_dir()

AUTO_CKPT_CANDIDATES: Tuple[str, ...] = (
    "millm_pro_53m_v2_final_fp16.pt",
    "millm_pro_53m_reason_fp16.pt",
    "millm_pro_53m_final_fp16.pt",
    "millm_pro_53m_merged_fp16.pt",
    "millm_pro_53m_base_fp16.pt",
    "millm_pro_88m_final_fp16.pt",
    "millm_pro_88m_merged_fp16.pt",
    "millm_pro_88m_base_fp16.pt",
    "millm_dpo_fp16.pt",
    "millm_grpo_fp16.pt",
    "millm_sft_fp16.pt",
    "millm_pretrain_fp16.pt",
)


def resolve_local_ckpt(model_dir: str, ckpt_name: str = "auto") -> Optional[str]:
    """Resuelve un checkpoint restringido a un nombre de archivo dentro de model_dir."""
    model_root = os.path.realpath(os.path.abspath(model_dir))

    def _inside_model_dir(path: str) -> bool:
        candidate = os.path.realpath(os.path.abspath(path))
        try:
            return os.path.commonpath([model_root, candidate]) == model_root
        except ValueError:
            return False

    if ckpt_name == "auto":
        for cand in AUTO_CKPT_CANDIDATES:
            p = os.path.join(model_dir, cand)
            if _inside_model_dir(p) and os.path.isfile(p):
                return p
        return None

    name = str(ckpt_name)
    if (
        not name
        or os.path.isabs(name)
        or "/" in name
        or "\\" in name
        or name in (".", "..")
        or ".." in name
        or os.path.basename(name) != name
    ):
        return None
    p = os.path.join(model_dir, name)
    if not _inside_model_dir(p) or not os.path.isfile(p):
        return None
    return p


@dataclass
class ChatSettings:
    temperature: float = 0.45
    top_p: float = 0.9
    max_new_tokens: int = 160
    repetition_penalty: float = 1.15
    history_turns: int = 3
    show_thinking: bool = True
    force_think: bool = False
    debug_tokens: bool = False


def format_conversation_prompt(
    history: List[Tuple[str, str]],
    user_msg: str,
    max_turns: int = 3,
    force_think: bool = False,
) -> str:
    chunks: List[str] = []
    recent = history[-max_turns:] if max_turns > 0 else []
    for u, a in recent:
        _, clean_a = split_reasoning(a)
        ans = clean_a or a.strip()
        chunks.append(f"<|user|>\n{u.strip()}\n<|assistant|>\n{ans}\n<|end|>\n")
    suffix = "<|assistant|>\n<think>\n" if force_think else "<|assistant|>\n"
    chunks.append(f"<|user|>\n{user_msg.strip()}\n{suffix}")
    return "".join(chunks)


def save_transcript(history: List[Tuple[str, str]], out_path: Optional[str] = None) -> str:
    if not out_path:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"chat_millm_{stamp}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        for u, a in history:
            f.write(f"Tú: {u}\nMiLLM-ES: {a}\n\n")
    return os.path.abspath(out_path)


def handle_slash_command(
    raw: str,
    settings: ChatSettings,
    history: List[Tuple[str, str]],
    stats: Dict[str, float],
) -> Tuple[bool, str]:
    parts = raw.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/salir", "/exit", "/quit"):
        return False, "Sesión de chat cerrada."
    if cmd in ("/ayuda", "/help"):
        return True, (
            "Comandos disponibles:\n"
            "  /ayuda          Muestra esta ayuda\n"
            "  /reset          Limpia el historial de conversación\n"
            "  /temp <valor>   Cambia creatividad (0.0 a 1.5, actual: "
            f"{settings.temperature})\n"
            "  /top_p <valor>  Cambia filtro nucleus (0.1 a 1.0, actual: "
            f"{settings.top_p})\n"
            "  /tokens <n>     Máximo de tokens por respuesta (32 a 384, actual: "
            f"{settings.max_new_tokens})\n"
            "  /pensar [op]    Ver o forzar bloque <think> (on|off|forzar|normal)\n"
            "  /debug [on|off] Inspector de confianza y top-3 tokens por paso\n"
            "  /stats          Muestra turnos y velocidad promedio\n"
            "  /guardar [ruta] Guarda la conversación en un .txt\n"
            "  /salir          Sale del chat"
        )
    if cmd == "/reset":
        history.clear()
        return True, "Historial reiniciado."
    if cmd == "/temp":
        try:
            val = float(arg)
            if not 0.0 <= val <= 1.5:
                return True, "Usa un valor entre 0.0 y 1.5."
            settings.temperature = val
            return True, f"Temperatura ajustada a {val:.2f}."
        except ValueError:
            return True, "Uso: /temp 0.7"
    if cmd == "/top_p":
        try:
            val = float(arg)
            if not 0.1 <= val <= 1.0:
                return True, "Usa un valor entre 0.1 y 1.0."
            settings.top_p = val
            return True, f"top_p ajustado a {val:.2f}."
        except ValueError:
            return True, "Uso: /top_p 0.9"
    if cmd == "/tokens":
        try:
            val = int(arg)
            if not 32 <= val <= 384:
                return True, "Usa un entero entre 32 y 384."
            settings.max_new_tokens = val
            return True, f"max_new_tokens ajustado a {val}."
        except ValueError:
            return True, "Uso: /tokens 160"
    if cmd == "/pensar":
        mode_arg = arg.lower()
        if not mode_arg:
            settings.show_thinking = not settings.show_thinking
        elif mode_arg in ("on", "ver", "si", "sí"):
            settings.show_thinking = True
        elif mode_arg in ("off", "ocultar", "no"):
            settings.show_thinking = False
        elif mode_arg == "forzar":
            settings.show_thinking = True
            settings.force_think = True
            return True, "Modo <think> forzado ACTIVADO (prefijo <think> + bloque visible)."
        elif mode_arg == "normal":
            settings.force_think = False
            return True, "Prefijo <think> forzado desactivado."
        else:
            return True, "Uso: /pensar [on|off|forzar|normal]"
        estado = "VISIBLE" if settings.show_thinking else "OCULTO"
        forz = " | forzado: ON" if settings.force_think else ""
        return True, f"Razonamiento <think>: {estado}{forz}."
    if cmd == "/debug":
        dbg_arg = arg.lower()
        if not dbg_arg:
            settings.debug_tokens = not settings.debug_tokens
        elif dbg_arg in ("on", "si", "sí"):
            settings.debug_tokens = True
        elif dbg_arg in ("off", "no"):
            settings.debug_tokens = False
        else:
            return True, "Uso: /debug [on|off]"
        return True, f"Inspector de tokens (/debug): {'ACTIVADO' if settings.debug_tokens else 'DESACTIVADO'}."
    if cmd == "/stats":
        turns = int(stats.get("turns", 0))
        avg_tps = stats.get("total_tokens", 0.0) / max(1e-6, stats.get("total_sec", 0.0))
        return True, f"Turnos: {turns} | Tokens generados: {int(stats.get('total_tokens', 0))} | Promedio: {avg_tps:.1f} tok/s"
    if cmd == "/guardar":
        saved = save_transcript(history, arg or None)
        return True, f"Conversación guardada en: {saved}"
    return True, f"Comando desconocido: {cmd}. Escribí /ayuda para ver opciones."


class TokenStreamDecoder:
    """Decodifica tokens emergentes sin partir caracteres UTF-8 multibyte.

    Mantiene el prefijo de tokens ya generados, decodifica el texto completo y retiene
    cualquier sufijo U+FFFD (secuencia UTF-8 incompleta) hasta que llegue el resto del
    carácter. `flush()` libera el remanente al terminar la generación.
    """

    def __init__(self, decode_fn: Callable[[List[int]], str]):
        self._decode_fn = decode_fn
        self._ids: List[int] = []
        self._emitted = 0

    def feed(self, token_id: int) -> str:
        self._ids.append(int(token_id))
        text = self._decode_fn(list(self._ids))
        stable = text.rstrip("\ufffd")
        if len(stable) > self._emitted:
            chunk = stable[self._emitted :]
            self._emitted = len(stable)
            return chunk
        return ""

    def flush(self) -> str:
        if not self._ids:
            return ""
        text = self._decode_fn(list(self._ids))
        if len(text) > self._emitted:
            chunk = text[self._emitted :]
            self._emitted = len(text)
            return chunk
        return ""


class ThinkingStreamFilter:
    """Filtro de streaming para bloques  thinking/<razonar> partidos entre chunks.

    Muestra la respuesta en vivo ocultando el contenido de pensamiento; si
    show_thinking=True imprime el bloque formateado una sola vez al cerrarse (o al
    finalizar si quedó abierto). No duplica el bloque ni la respuesta.
    """

    _OPEN_TAGS = ("<think>", "<razonar>")
    _CLOSE_TAGS = ("</think>", "</razonar>")

    def __init__(self, show_thinking: bool = True, use_ansi: Optional[bool] = None):
        self.show_thinking = show_thinking
        self.use_ansi = _supports_ansi() if use_ansi is None else bool(use_ansi)
        self._buf = ""
        self._in_think = False
        self._thought_parts: List[str] = []
        self._out_parts: List[str] = []
        self._answer_started = False
        self._any_output = False
        self._last_char = ""
        self._need_newline_before_answer = False
        self._finished = False

    @staticmethod
    def _find_tag(lower: str, tags: Tuple[str, ...]) -> Tuple[int, str]:
        best_idx = -1
        best_tag = ""
        for tag in tags:
            idx = lower.find(tag)
            if idx != -1 and (
                best_idx == -1 or idx < best_idx or (idx == best_idx and len(tag) > len(best_tag))
            ):
                best_idx = idx
                best_tag = tag
        return best_idx, best_tag

    @staticmethod
    def _partial_suffix_len(lower: str, tags: Tuple[str, ...]) -> int:
        hold = 0
        for tag in tags:
            max_len = min(len(lower), len(tag) - 1)
            for length in range(max_len, hold, -1):
                if lower.endswith(tag[:length]):
                    hold = length
                    break
        return hold

    def _append_out(self, text: str) -> None:
        if not text:
            return
        self._out_parts.append(text)
        self._any_output = True
        self._last_char = text[-1]

    def _emit_answer(self, text: str) -> None:
        if not text:
            return
        if not self._answer_started:
            text = text.lstrip()
            if not text:
                return
            self._answer_started = True
        if self._need_newline_before_answer:
            self._append_out("\n")
            self._need_newline_before_answer = False
        self._append_out(text)

    def _close_thought(self) -> None:
        thought = "".join(self._thought_parts).strip()
        self._thought_parts = []
        if self.show_thinking and thought:
            block = format_reasoning_display(thought, "", show_thinking=True, use_ansi=self.use_ansi)
            if block:
                if self._any_output and self._last_char != "\n":
                    self._append_out("\n")
                self._append_out(block)
                self._need_newline_before_answer = True

    def feed(self, chunk: str) -> str:
        if self._finished or not chunk:
            return ""
        self._buf += chunk
        while True:
            lower = self._buf.lower()
            if self._in_think:
                idx, tag = self._find_tag(lower, self._CLOSE_TAGS)
                if idx != -1:
                    self._thought_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(tag) :]
                    self._close_thought()
                    self._in_think = False
                    continue
                hold = self._partial_suffix_len(lower, self._CLOSE_TAGS)
                if hold:
                    self._thought_parts.append(self._buf[:-hold])
                    self._buf = self._buf[-hold:]
                else:
                    self._thought_parts.append(self._buf)
                    self._buf = ""
                break

            idx, tag = self._find_tag(lower, self._OPEN_TAGS)
            if idx != -1:
                if idx > 0:
                    self._emit_answer(self._buf[:idx])
                self._buf = self._buf[idx + len(tag) :]
                self._in_think = True
                self._thought_parts = []
                continue
            hold = self._partial_suffix_len(lower, self._OPEN_TAGS)
            if hold:
                emit = self._buf[:-hold]
                self._buf = self._buf[-hold:]
            else:
                emit = self._buf
                self._buf = ""
            if emit:
                self._emit_answer(emit)
            break
        out = "".join(self._out_parts)
        self._out_parts = []
        return out

    def finish(self) -> str:
        if self._finished:
            return ""
        self._finished = True
        if self._in_think:
            self._thought_parts.append(self._buf)
            self._buf = ""
            self._close_thought()
            self._in_think = False
        elif self._buf:
            self._emit_answer(self._buf)
            self._buf = ""
        out = "".join(self._out_parts)
        self._out_parts = []
        return out


class ColabChatBackend:
    def __init__(self, session: str, remote_dir: str = "/content/mi_llm_pro", ckpt_name: str = "auto"):
        self.session = session
        self.remote_dir = remote_dir
        self.ckpt_name = ckpt_name
        self.last_trace: List[Dict[str, Any]] = []

    def reply(self, prompt: str, settings: ChatSettings) -> Tuple[str, int, float]:
        payload = json.dumps(
            {
                "prompt": prompt,
                "remote_dir": self.remote_dir,
                "ckpt_name": self.ckpt_name,
                "max_new_tokens": settings.max_new_tokens,
                "temperature": settings.temperature,
                "top_p": settings.top_p,
                "repetition_penalty": settings.repetition_penalty,
                "debug_tokens": bool(settings.debug_tokens),
            },
            ensure_ascii=False,
        )
        remote_code = (
            "import inspect, json, os, sys, time, torch\n"
            "from tokenizers import Tokenizer\n"
            f"cfg_in = json.loads({payload!r})\n"
            "rdir = cfg_in['remote_dir']\n"
            "if rdir not in sys.path: sys.path.insert(0, rdir)\n"
            "from model import MiLLM\n"
            "global _MILLM_CHAT_CACHE\n"
            "if '_MILLM_CHAT_CACHE' not in globals(): _MILLM_CHAT_CACHE = {}\n"
            "ckpt = cfg_in['ckpt_name']\n"
            "if ckpt == 'auto':\n"
            "    for cand in ['millm_pro_53m_v2_final_fp16.pt', 'millm_pro_53m_reason_fp16.pt', 'millm_pro_53m_final_fp16.pt', 'millm_pro_53m_merged_fp16.pt', 'millm_pro_53m_base_fp16.pt', 'millm_pro_88m_final_fp16.pt', 'millm_pro_88m_merged_fp16.pt', 'millm_pro_88m_base_fp16.pt', 'millm_grpo_fp16.pt', 'millm_sft_fp16.pt', 'millm_pretrain_fp16.pt']:\n"
            "        p = os.path.join(rdir, 'out', cand)\n"
            "        if os.path.exists(p): ckpt = p; break\n"
            "else:\n"
            "    ckpt = ckpt if os.path.isabs(ckpt) else os.path.join(rdir, 'out', ckpt)\n"
            "if _MILLM_CHAT_CACHE.get('path') != ckpt:\n"
            "    m = MiLLM.from_checkpoint(ckpt, device='cuda')[0] if hasattr(MiLLM, 'from_checkpoint') else None\n"
            "    if m is None:\n"
            "        from dataclasses import fields\n"
            "        from model import MiLLMConfig\n"
            "        d = torch.load(ckpt, map_location='cpu', weights_only=True)\n"
            "        rc = dict(d.get('config', {}))\n"
            "        vf = {f.name for f in fields(MiLLMConfig)}\n"
            "        m = MiLLM(MiLLMConfig(**{k: v for k, v in rc.items() if k in vf}))\n"
            "        m.load_state_dict(d['model'])\n"
            "        m = m.cuda().half()\n"
            "    tok = Tokenizer.from_file(os.path.join(rdir, 'tokenizer.json'))\n"
            "    _MILLM_CHAT_CACHE = {'path': ckpt, 'model': m.eval(), 'tok': tok}\n"
            "m, tok = _MILLM_CHAT_CACHE['model'], _MILLM_CHAT_CACHE['tok']\n"
            "ids = tok.encode(cfg_in['prompt']).ids\n"
            "inp = torch.tensor([ids], dtype=torch.long, device='cuda')\n"
            "trace_raw = []\n"
            "gen_kw = dict(max_new_tokens=cfg_in['max_new_tokens'], temperature=cfg_in['temperature'], top_p=cfg_in['top_p'], repetition_penalty=cfg_in['repetition_penalty'])\n"
            "if cfg_in.get('debug_tokens') and 'trace_top_k' in inspect.signature(m.generate).parameters:\n"
            "    gen_kw['trace_top_k'] = 3\n"
            "    gen_kw['trace_out'] = trace_raw\n"
            "t0 = time.time()\n"
            "with torch.amp.autocast('cuda', dtype=torch.float16):\n"
            "    out = m.generate(inp, **gen_kw)\n"
            "dt = max(1e-6, time.time() - t0)\n"
            "new_ids = out[0][len(ids):].tolist()\n"
            "txt = tok.decode(new_ids, skip_special_tokens=True)\n"
            "trace_fmt = [{'token_id': item['token_id'], 'token': tok.decode([item['token_id']], skip_special_tokens=False), 'prob': item['prob'], 'top_k': [(tok.decode([tid], skip_special_tokens=False), p) for tid, p in item['top_k']]} for item in trace_raw]\n"
            "print('__MILLM_JSON__' + json.dumps({'text': txt, 'tokens': len(new_ids), 'sec': dt, 'trace': trace_fmt}, ensure_ascii=False), flush=True)\n"
        )
        stdout = exec_code(self.session, remote_code, timeout=180)
        for line in reversed(stdout.splitlines()):
            if line.startswith("__MILLM_JSON__"):
                res = json.loads(line[len("__MILLM_JSON__") :])
                self.last_trace = list(res.get("trace", []))
                return res["text"], int(res["tokens"]), float(res["sec"])
        raise RuntimeError(f"Respuesta inesperada de Colab:\n{stdout}")


class NumPyChatBackend:
    """Backend offline en NumPy puro (0 MB de PyTorch) para ejecutar checkpoints .pt en CPU."""

    def __init__(
        self,
        model_dir: str,
        ckpt_name: str = "auto",
        use_int8: bool = False,
        kv_int8: bool = False,
    ):
        try:
            from tokenizers import Tokenizer
            from .numpy_engine import NumPyMiLLM
        except ImportError as exc:
            raise RuntimeError(f"Faltan dependencias mínimas ({exc}). Instala numpy y tokenizers.") from exc

        ckpt = resolve_local_ckpt(model_dir, ckpt_name)
        if not ckpt:
            target = ckpt_name if ckpt_name != "auto" else model_dir
            raise FileNotFoundError(f"No se encontró checkpoint local en {target}")
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"No se encontró tokenizer.json en {model_dir}")

        self.quant = "int8" if use_int8 else "fp32"
        self.kv_int8 = bool(kv_int8)
        self.ckpt_path = ckpt
        self.model, self.cfg = NumPyMiLLM.from_checkpoint(ckpt, quant=self.quant, kv_int8=self.kv_int8)
        self.tok = Tokenizer.from_file(tok_path)
        self.last_trace: List[Dict[str, Any]] = []
        self.backend_label = f"NUMPY {self.quant}" + ("+kv8" if self.kv_int8 else "")

    def reply(self, prompt: str, settings: ChatSettings, stream_cb=None) -> Tuple[str, int, float]:
        ids = self.tok.encode(prompt).ids
        t0 = time.time()
        trace_raw: List[Dict[str, Any]] = []
        decoder: Optional[TokenStreamDecoder] = None
        if stream_cb is not None:
            decoder = TokenStreamDecoder(
                lambda token_ids: self.tok.decode(token_ids, skip_special_tokens=True)
            )

        def on_tok(tid: int):
            if decoder is not None and stream_cb is not None:
                chunk = decoder.feed(tid)
                if chunk:
                    stream_cb(chunk)

        out = self.model.generate(
            ids,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            repetition_penalty=settings.repetition_penalty,
            on_token_id=on_tok,
            trace_top_k=3 if settings.debug_tokens else 0,
            trace_out=trace_raw if settings.debug_tokens else None,
        )
        if decoder is not None and stream_cb is not None:
            tail = decoder.flush()
            if tail:
                stream_cb(tail)
        dt = max(1e-6, time.time() - t0)
        new_ids = out[len(ids) :]
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        if settings.debug_tokens and trace_raw:
            self.last_trace = [
                {
                    "token_id": item["token_id"],
                    "token": self.tok.decode([item["token_id"]], skip_special_tokens=False),
                    "prob": item["prob"],
                    "top_k": [
                        (self.tok.decode([tid], skip_special_tokens=False), prob)
                        for tid, prob in item["top_k"]
                    ],
                }
                for item in trace_raw
            ]
        else:
            self.last_trace = []
        return text, len(new_ids), dt


class LocalChatBackend:
    def __init__(
        self,
        model_dir: str,
        ckpt_name: str = "auto",
        use_int8: bool = False,
        kv_int8: bool = False,
    ):
        self._numpy_fallback: Optional[NumPyChatBackend] = None
        self.ckpt_path = ""
        self.backend_label = "LOCAL TORCH"
        try:
            import torch
            from tokenizers import Tokenizer
            from .model import MiLLM
        except ImportError:
            self._numpy_fallback = NumPyChatBackend(
                model_dir, ckpt_name=ckpt_name, use_int8=use_int8, kv_int8=kv_int8
            )
            self.ckpt_path = self._numpy_fallback.ckpt_path
            self.backend_label = self._numpy_fallback.backend_label
            self.last_trace = []
            return

        self.torch = torch
        ckpt = resolve_local_ckpt(model_dir, ckpt_name)
        if not ckpt:
            raise FileNotFoundError(f"No se encontró checkpoint en {model_dir}")
        self.ckpt_path = ckpt

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.cfg = MiLLM.from_checkpoint(ckpt, device=self.device)
        if self.device == "cpu":
            self.model = self.model.float()
            if use_int8:
                self.model = torch.ao.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
        self.model.eval()
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.last_trace: List[Dict[str, Any]] = []

    def reply(self, prompt: str, settings: ChatSettings, stream_cb=None) -> Tuple[str, int, float]:
        if self._numpy_fallback is not None:
            res = self._numpy_fallback.reply(prompt, settings, stream_cb=stream_cb)
            self.last_trace = self._numpy_fallback.last_trace
            return res

        ids = self.tok.encode(prompt).ids
        inp = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        t0 = time.time()
        trace_raw: List[Dict[str, Any]] = []
        decoder: Optional[TokenStreamDecoder] = None
        if stream_cb is not None:
            decoder = TokenStreamDecoder(
                lambda token_ids: self.tok.decode(token_ids, skip_special_tokens=True)
            )

        def on_tok(tid: int):
            if decoder is not None and stream_cb is not None:
                chunk = decoder.feed(tid)
                if chunk:
                    stream_cb(chunk)

        out = self.model.generate(
            inp,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            repetition_penalty=settings.repetition_penalty,
            on_token_id=on_tok,
            trace_top_k=3 if settings.debug_tokens else 0,
            trace_out=trace_raw if settings.debug_tokens else None,
        )
        if decoder is not None and stream_cb is not None:
            tail = decoder.flush()
            if tail:
                stream_cb(tail)
        dt = max(1e-6, time.time() - t0)
        new_ids = out[0][len(ids) :].tolist()
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        if settings.debug_tokens and trace_raw:
            self.last_trace = [
                {
                    "token_id": item["token_id"],
                    "token": self.tok.decode([item["token_id"]], skip_special_tokens=False),
                    "prob": item["prob"],
                    "top_k": [
                        (self.tok.decode([tid], skip_special_tokens=False), prob)
                        for tid, prob in item["top_k"]
                    ],
                }
                for item in trace_raw
            ]
        else:
            self.last_trace = []
        return text, len(new_ids), dt


def run_chat(args):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    settings = ChatSettings(
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        show_thinking=not getattr(args, "no_think", False),
        force_think=bool(getattr(args, "force_think", False)),
        debug_tokens=bool(getattr(args, "debug", False)),
    )
    history: List[Tuple[str, str]] = []
    stats: Dict[str, float] = {"turns": 0.0, "total_tokens": 0.0, "total_sec": 0.0}

    chosen_mode = args.mode
    if chosen_mode == "auto":
        has_np = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("tokenizers") is not None
        has_local_files = bool(resolve_local_ckpt(args.model_dir, args.ckpt)) and os.path.exists(
            os.path.join(args.model_dir, "tokenizer.json")
        )
        chosen_mode = "numpy" if (has_np and has_local_files) else "colab"

    if chosen_mode == "colab":
        if not find_colab_exe():
            print("Error: no se encontró colab.exe. Verifica la instalación o usa --mode numpy.")
            return 1
        backend = ColabChatBackend(args.session, args.remote_dir, args.ckpt)
        is_local = False
        backend_desc = f"COLAB ({args.session})"
    elif chosen_mode == "numpy":
        backend = NumPyChatBackend(
            args.model_dir,
            args.ckpt,
            use_int8=args.int8,
            kv_int8=bool(getattr(args, "kv_int8", False)),
        )
        is_local = True
        backend_desc = f"{backend.backend_label} | {os.path.basename(backend.ckpt_path)}"
    else:
        backend = LocalChatBackend(
            args.model_dir,
            args.ckpt,
            use_int8=args.int8,
            kv_int8=bool(getattr(args, "kv_int8", False)),
        )
        is_local = True
        backend_desc = f"{backend.backend_label} | {os.path.basename(backend.ckpt_path)}"

    print("=" * 62)
    print("  MiLLM-ES · Entorno interactivo por terminal")
    print(f"  Backend: {backend_desc} | Temp: {settings.temperature} | Top-p: {settings.top_p}")
    print("  Escribí /ayuda, /pensar, /debug o /salir para terminar.")
    print("=" * 62)

    while True:
        try:
            user_msg = input("\nTú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo...")
            break
        if not user_msg:
            continue
        if user_msg.startswith("/"):
            keep, msg = handle_slash_command(user_msg, settings, history, stats)
            print(msg)
            if not keep:
                break
            continue

        prompt = format_conversation_prompt(
            history,
            user_msg,
            settings.history_turns,
            force_think=settings.force_think,
        )
        print("MiLLM-ES> ", end="", flush=True)
        stream_filter: Optional[ThinkingStreamFilter] = None
        try:
            if is_local:
                stream_filter = ThinkingStreamFilter(show_thinking=settings.show_thinking)

                def _on_chunk(chunk: str) -> None:
                    filtered = stream_filter.feed(chunk)
                    if filtered:
                        print(filtered, end="", flush=True)

                reply_txt, n_toks, dt = backend.reply(prompt, settings, stream_cb=_on_chunk)
                tail = stream_filter.finish()
                if tail:
                    print(tail, end="", flush=True)
                print()
            else:
                reply_txt, n_toks, dt = backend.reply(prompt, settings)
        except Exception as exc:
            print(f"\n[Error al generar]: {exc}")
            continue

        raw_for_parse = reply_txt
        if settings.force_think and "<think" not in raw_for_parse.lower():
            raw_for_parse = f"<think>\n{raw_for_parse}"
        thinking, answer = split_reasoning(raw_for_parse)
        if not is_local:
            print(format_reasoning_display(thinking, answer or reply_txt, show_thinking=settings.show_thinking))

        if settings.debug_tokens and getattr(backend, "last_trace", None):
            print(format_token_trace(backend.last_trace))

        history.append((user_msg, answer or reply_txt))
        stats["turns"] += 1
        stats["total_tokens"] += n_toks
        stats["total_sec"] += dt
        print(f"  [{n_toks} tokens · {n_toks / dt:.1f} tok/s]")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chat interactivo por terminal con MiLLM-ES.")
    parser.add_argument("--mode", choices=["auto", "numpy", "local", "colab"], default="auto")
    parser.add_argument("--session", default="millm-pro")
    parser.add_argument("--remote_dir", default="/content/mi_llm_pro")
    parser.add_argument("--model_dir", default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--ckpt", default="auto")
    parser.add_argument("--int8", action="store_true", help="Cuantización dinámica int8 en CPU local")
    parser.add_argument("--kv-int8", action="store_true", help="Cuantiza el KV-cache a int8 en inferencia NumPy")
    parser.add_argument("--temperature", type=float, default=0.45)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--no-think", action="store_true", help="Oculta el bloque <think> al mostrar respuestas")
    parser.add_argument("--force-think", action="store_true", help="Fuerza el prefijo <think> al inicio de la respuesta")
    parser.add_argument("--debug", action="store_true", help="Activa el inspector de probabilidades token por token")
    args = parser.parse_args(argv)
    raise SystemExit(run_chat(args))


if __name__ == "__main__":
    main()
