import http.client
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile

import numpy as np

from millm_studio.chat_cli import ChatSettings
from millm_studio.numpy_engine import (
    NumPyMiLLM,
    RestrictedTorchUnpickler,
    load_pt_without_torch,
)
from millm_studio.web_ui import create_server


def _build_minimal_pt_zip(path: str, cfg: dict, tensors: dict, tie_lm_head: bool = True) -> None:
    """Construye un archivo .pt ZIP estándar de PyTorch usando solo stdlib + numpy."""
    storages = {}
    entries = []
    buf = bytearray(b"\x80\x02}(")
    buf += pickle.dumps("config", protocol=2)[2:-1]
    buf += pickle.dumps(cfg, protocol=2)[2:-1]
    buf += pickle.dumps("model", protocol=2)[2:-1]
    buf += b"}("

    key_idx = 0
    seen_data_ids = {}
    for name, arr in tensors.items():
        buf += pickle.dumps(name, protocol=2)[2:-1]
        arr_f16 = np.ascontiguousarray(arr.astype(np.float16))
        if tie_lm_head and name == "lm_head.weight" and "embed_tokens.weight" in seen_data_ids:
            s_key, numel = seen_data_ids["embed_tokens.weight"]
        else:
            s_key = str(key_idx)
            key_idx += 1
            raw = arr_f16.tobytes()
            storages[s_key] = raw
            numel = arr_f16.size
            seen_data_ids[name] = (s_key, numel)

        # GLOBAL torch._utils._rebuild_tensor_v2
        buf += b"ctorch._utils\n_rebuild_tensor_v2\n("
        # BINPERSID sobre tupla ('storage', GLOBAL torch.HalfStorage, key, 'cpu', numel)
        buf += b"(" + pickle.dumps("storage", protocol=2)[2:-1]
        buf += b"ctorch\nHalfStorage\n"
        buf += pickle.dumps(s_key, protocol=2)[2:-1]
        buf += pickle.dumps("cpu", protocol=2)[2:-1]
        buf += b"J" + struct.pack("<i", numel)
        buf += b"tQ"  # TUPLE BINPERSID
        buf += b"K\x00"  # offset 0
        # shape tuple
        buf += pickle.dumps(tuple(arr_f16.shape), protocol=2)[2:-1]
        # C-stride tuple
        strides = []
        acc = 1
        for d in reversed(arr_f16.shape):
            strides.append(acc)
            acc *= d
        strides.reverse()
        buf += pickle.dumps(tuple(strides), protocol=2)[2:-1]
        buf += b"\x89N"  # NEWFALSE, None
        buf += b"tR"  # TUPLE REDUCE

    buf += b"uu."  # SETITEMS(model) SETITEMS(root) STOP
    entries.append(("test_ckpt/data.pkl", bytes(buf)))
    entries.append(("test_ckpt/byteorder", b"little"))
    entries.append(("test_ckpt/version", b"3\n"))
    for k, raw in storages.items():
        entries.append((f"test_ckpt/data/{k}", raw))

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for arcname, data in entries:
            zf.writestr(arcname, data)


def _make_tiny_millm_weights(cfg: dict, seed: int = 7):
    rng = np.random.default_rng(seed)
    v = cfg["vocab_size"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = h // n_heads
    use_qk = cfg.get("use_qk_norm", True)

    weights = {}
    emb = (rng.normal(0.0, 0.05, size=(v, h))).astype(np.float16)
    weights["embed_tokens.weight"] = emb
    weights["lm_head.weight"] = emb
    weights["norm.weight"] = np.ones((h,), dtype=np.float16)

    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        weights[p + "input_norm.weight"] = np.ones((h,), dtype=np.float16)
        weights[p + "post_attn_norm.weight"] = np.ones((h,), dtype=np.float16)
        weights[p + "attn.q_proj.weight"] = rng.normal(0.0, 0.05, size=(n_heads * hd, h)).astype(np.float16)
        weights[p + "attn.k_proj.weight"] = rng.normal(0.0, 0.05, size=(n_kv * hd, h)).astype(np.float16)
        weights[p + "attn.v_proj.weight"] = rng.normal(0.0, 0.05, size=(n_kv * hd, h)).astype(np.float16)
        weights[p + "attn.o_proj.weight"] = rng.normal(0.0, 0.05, size=(h, n_heads * hd)).astype(np.float16)
        if use_qk:
            weights[p + "attn.q_norm.weight"] = np.ones((hd,), dtype=np.float16)
            weights[p + "attn.k_norm.weight"] = np.ones((hd,), dtype=np.float16)
        weights[p + "mlp.gate_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
        weights[p + "mlp.up_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
        weights[p + "mlp.down_proj.weight"] = rng.normal(0.0, 0.05, size=(h, inter)).astype(np.float16)
    return weights


class TestNumPyEngineSecurityAndMath(unittest.TestCase):
    def test_restricted_unpickler_blocks_malicious_global(self):
        import io

        malicious = b"\x80\x02cos\nsystem\n(X\x04\x00\x00\x00echotR."
        unp = RestrictedTorchUnpickler(io.BytesIO(malicious), lambda pid: pid)
        with self.assertRaises(pickle.UnpicklingError):
            unp.load()

    def test_load_and_generate_v2_and_v1_fp32_and_int8(self):
        for use_qk in (True, False):
            cfg = {
                "vocab_size": 32,
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 32,
                "max_position_embeddings": 16,
                "use_qk_norm": use_qk,
            }
            tensors = _make_tiny_millm_weights(cfg, seed=11 if use_qk else 13)
            with tempfile.TemporaryDirectory() as tmp:
                pt_path = os.path.join(tmp, f"tiny_v{'2' if use_qk else '1'}.pt")
                _build_minimal_pt_zip(pt_path, cfg, tensors, tie_lm_head=True)

                loaded_cfg, loaded_state = load_pt_without_torch(pt_path)
                self.assertEqual(loaded_cfg["vocab_size"], 32)
                self.assertTrue(np.shares_memory(loaded_state["embed_tokens.weight"], loaded_state["lm_head.weight"]))

                m_fp32, _ = NumPyMiLLM.from_checkpoint(pt_path, quant="fp32")
                m_int8, _ = NumPyMiLLM.from_checkpoint(pt_path, quant="int8")

                # Greedy determinista con trace_top_k=3
                trace1, trace2 = [], []
                out1 = m_fp32.generate([1, 4, 7], max_new_tokens=4, temperature=0.0, eos_token_ids=(), trace_top_k=3, trace_out=trace1)
                out2 = m_fp32.generate([1, 4, 7], max_new_tokens=4, temperature=0.0, eos_token_ids=(), trace_top_k=3, trace_out=trace2)
                self.assertEqual(out1, out2)
                self.assertEqual(len(out1), 7)
                self.assertEqual(len(trace1), 4)
                for step in trace1:
                    top_k = step["top_k"]
                    self.assertEqual(len(top_k), 3)
                    probs = [p for _, p in top_k]
                    self.assertEqual(probs, sorted(probs, reverse=True))
                    self.assertLessEqual(sum(probs), 1.0001)

                out_i8 = m_int8.generate([1, 4, 7], max_new_tokens=4, temperature=0.5, top_p=0.9, eos_token_ids=(), seed=42)
                self.assertEqual(len(out_i8), 7)
                self.assertEqual(m_fp32.param_count(), m_int8.param_count())


class TestWebUIServer(unittest.TestCase):
    def test_web_ui_endpoints_and_cli_help(self):
        class FakeNumPyModel:
            def param_count(self):
                return 53_508_480

        class FakeBackend:
            def __init__(self, model_dir: str, ckpt_name: str, use_int8: bool):
                self.ckpt_path = os.path.join(model_dir, "millm_pro_53m_final_fp16.pt")
                self.quant = "int8" if use_int8 else "fp32"
                self.model = FakeNumPyModel()
                self.last_trace = [
                    {"token_id": 5, "token": "hola", "prob": 0.91, "top_k": [("hola", 0.91), ("hi", 0.05), ("buenas", 0.02)]}
                ]

            def reply(self, prompt: str, settings: ChatSettings):
                del prompt, settings
                return "<think>\nAnalizando prueba\n</think>\nListo.", 4, 0.25

        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "millm_pro_53m_final_fp16.pt"), "wb") as f:
                f.write(b"PK\x03\x04")

            srv = create_server(
                "127.0.0.1",
                0,
                tmp,
                default_ckpt="auto",
                default_int8=False,
                backend_factory=FakeBackend,
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/")
                r_html = conn.getresponse()
                html = r_html.read().decode("utf-8")
                self.assertEqual(r_html.status, 200)
                self.assertIn("MiLLM-Studio v1.2", html)
                self.assertIn("/assets/logo-mark.png", html)

                conn.request("GET", "/assets/logo-mark.png")
                r_logo = conn.getresponse()
                logo_bytes = r_logo.read()
                self.assertEqual(r_logo.status, 200)
                self.assertEqual(r_logo.getheader("Content-Type"), "image/png")
                self.assertTrue(logo_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

                conn.request("GET", "/favicon.ico")
                r_ico = conn.getresponse()
                ico_bytes = r_ico.read()
                self.assertEqual(r_ico.status, 200)
                self.assertEqual(r_ico.getheader("Content-Type"), "image/x-icon")
                self.assertTrue(ico_bytes.startswith(b"\x00\x00\x01\x00"))

                conn.request("GET", "/api/status")
                r_st = conn.getresponse()
                st = json.loads(r_st.read().decode("utf-8"))
                self.assertEqual(r_st.status, 200)
                self.assertEqual(st["default_ckpt"], "millm_pro_53m_final_fp16.pt")

                body = json.dumps({"message": "Hola", "debug_tokens": True}).encode("utf-8")
                conn.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
                r_chat = conn.getresponse()
                chat_res = json.loads(r_chat.read().decode("utf-8"))
                self.assertEqual(r_chat.status, 200)
                self.assertEqual(chat_res["thinking"], "Analizando prueba")
                self.assertEqual(chat_res["answer"], "Listo.")
                self.assertEqual(chat_res["tokens"], 4)
                self.assertEqual(len(chat_res["trace"]), 1)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, "-m", "millm_studio", "ui", "--help"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--port", proc.stdout)


if __name__ == "__main__":
    unittest.main()
