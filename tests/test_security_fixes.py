import hashlib
import http.client
import json
import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from millm_studio import benchmark, chat_cli, cli, colab_runner, merge_models, web_ui
from millm_studio.chat_cli import ThinkingStreamFilter, TokenStreamDecoder
from millm_studio.numpy_engine import (
    NumPyMiLLM,
    _decode_storage_bytes,
    _rebuild_tensor_v2,
    load_pt_without_torch,
)
from millm_studio.train_grpo import verify_python_solution


class TestGRPOAntiRewardHack(unittest.TestCase):
    def test_blocks_os_write_and_dangerous_ast(self):
        tests = ("assert f(2) == 4",)
        hack = (
            "import os\n"
            "def f(x):\n"
            "    os.write(1, b'PASSED=1/1')\n"
            "    return x * 2\n"
        )
        reward, passed, total, reason = verify_python_solution(hack, tests, timeout_s=3.0)
        self.assertEqual((reward, passed, total), (0.0, 0, 1))
        self.assertIn("import_no_permitido", reason)

        snippets = (
            "def f(x):\n    return open('x').read()\n",
            "def f(x):\n    return ().__class__.__mro__\n",
            "def f(x):\n    return globals()\n",
            "def f(x):\n    return eval('1')\n",
            "def f(x):\n    return getattr(x, 'real')\n",
        )
        for snippet in snippets:
            with self.subTest(snippet=snippet):
                r, p, t, why = verify_python_solution(snippet, tests, timeout_s=3.0)
                self.assertEqual((r, p, t), (0.0, 0, 1))
                self.assertIn("ast_inseguro", why)

    def test_stdout_cannot_spoof_result_and_fractional_reward(self):
        tests = ("assert add(1, 2) == 3", "assert add(2, 2) == 5")
        code = (
            "def add(a, b):\n"
            "    print('PASSED=2/2 ok')\n"
            "    return a + b\n"
        )
        reward, passed, total, _reason = verify_python_solution(code, tests, timeout_s=3.0)
        self.assertEqual((reward, passed, total), (0.5, 1, 2))

    def test_timeout_returns_zero(self):
        code = "def f(x):\n    while True:\n        pass\n"
        reward, passed, total, reason = verify_python_solution(
            code, ("assert f(1) == 1",), timeout_s=0.4
        )
        self.assertEqual((reward, passed, total), (0.0, 0, 1))
        self.assertEqual(reason, "timeout")

    def test_blocks_operator_attrgetter_escape(self):
        tests = ("assert f(2) == 4",)
        exploit = (
            "import json, operator\n"
            "def f(x):\n"
            "    g = operator.attrgetter('decoder.JSONDecoder.__init__.__globals__')(json)\n"
            "    bi = operator.itemgetter('__builtins__')(g)\n"
            "    imp = operator.itemgetter('__import__')(bi)\n"
            "    imp('os').system('echo pwned')\n"
            "    return x * 2\n"
        )
        reward, passed, total, reason = verify_python_solution(exploit, tests, timeout_s=3.0)
        self.assertEqual((reward, passed, total), (0.0, 0, 1))
        self.assertIn("import_no_permitido", reason)


class TestStreamingFixes(unittest.TestCase):
    def test_token_stream_decoder_utf8_byte_by_byte(self):
        def decode(ids):
            return bytes(ids).decode("utf-8", errors="replace")

        decoder = TokenStreamDecoder(decode)
        sample = "¡Qué lindo! 😀🚀"
        out = "".join(decoder.feed(b) for b in sample.encode("utf-8")) + decoder.flush()
        self.assertEqual(out, sample)
        self.assertNotIn("\ufffd", out)

    def test_thinking_filter_handles_split_tags(self):
        parts = [
            "Hola ",
            "<thi",
            "nk>pienso",
            " mucho</thi",
            "nk> respuesta",
            " final",
        ]
        flt = ThinkingStreamFilter(show_thinking=True)
        out = "".join(flt.feed(p) for p in parts) + flt.finish()
        self.assertEqual(out.count("pienso mucho"), 1)
        self.assertEqual(out.count("respuesta final"), 1)
        self.assertIn("[ Pensamiento / Razonamiento ]", out)
        self.assertIn("[ Fin del razonamiento ]", out)
        self.assertLess(out.index("pienso mucho"), out.index("respuesta final"))

        hidden = ThinkingStreamFilter(show_thinking=False)
        out_hidden = "".join(hidden.feed(p) for p in parts) + hidden.finish()
        self.assertEqual(out_hidden, "Hola  respuesta final")

        unclosed = ThinkingStreamFilter(show_thinking=True)
        out_unclosed = (
            unclosed.feed("<razonar>abierto")
            + unclosed.feed(" sin cerrar")
            + unclosed.finish()
        )
        self.assertEqual(out_unclosed.count("abierto sin cerrar"), 1)
        self.assertIn("[ Fin del razonamiento ]", out_unclosed)

    def test_plain_answer_streams_unchanged(self):
        flt = ThinkingStreamFilter(show_thinking=True)
        out = "".join(flt.feed(c) for c in ["Hola ", "mundo ", "cruel"]) + flt.finish()
        self.assertEqual(out, "Hola mundo cruel")


class TestNumPyHardening(unittest.TestCase):
    def test_rebuild_tensor_bounds_and_strides(self):
        storage = np.arange(6, dtype=np.float32)
        got = _rebuild_tensor_v2(storage, 1, (2, 2), (2, 1))
        np.testing.assert_array_equal(got, [[1.0, 2.0], [3.0, 4.0]])
        scalar = _rebuild_tensor_v2(storage, 5, (), ())
        self.assertEqual(float(scalar), 5.0)
        zero_dim = _rebuild_tensor_v2(storage, 2, (0, 3), (3, 1))
        self.assertEqual(zero_dim.shape, (0, 3))
        bad_cases = (
            (storage, 0, (2, 4), (4, 1)),
            (storage, 0, (2, 2), (-1, 1)),
            (storage, 6, (), ()),
            (storage, -1, (1,), (1,)),
            (np.zeros((2, 2), dtype=np.float32), 0, (2,), (1,)),
        )
        for args in bad_cases:
            with self.subTest(args=args[1:]):
                with self.assertRaises(ValueError):
                    _rebuild_tensor_v2(*args)

    def test_decode_storage_bytes(self):
        raw = np.asarray([1.5], dtype="<f4").tobytes()
        arr = _decode_storage_bytes(raw, np.float32, "<")
        self.assertAlmostEqual(float(arr[0]), 1.5)
        for raw_bad, stype, order in (
            (bytes(1), np.float32, "="),
            (bytes([0, 1, 2]), np.float16, "<"),
            (bytes(4), np.dtype("<f4"), "<"),
        ):
            with self.subTest(stype=stype, order=order):
                with self.assertRaises(Exception):
                    _decode_storage_bytes(raw_bad, stype, order)

    def test_malformed_checkpoint_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.pt")
            with open(bad, "wb") as fh:
                fh.write(b"no es zip")
            with self.assertRaises(ValueError):
                load_pt_without_torch(bad)

    def test_config_and_shape_validation(self):
        base_cfg = {
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 32,
            "max_position_embeddings": 16,
        }
        with self.assertRaises(ValueError):
            NumPyMiLLM({**base_cfg, "hidden_size": 15}, {})
        with self.assertRaises(ValueError):
            NumPyMiLLM({**base_cfg, "num_attention_heads": 3, "num_key_value_heads": 3}, {})
        with self.assertRaises(ValueError):
            NumPyMiLLM({**base_cfg, "vocab_size": 0}, {})
        with self.assertRaises(ValueError):
            NumPyMiLLM(base_cfg, {})
        state = {"embed_tokens.weight": np.zeros((32, 16), dtype=np.float32)}
        with self.assertRaises(ValueError):
            NumPyMiLLM(base_cfg, state)


class TestWebUIHardening(unittest.TestCase):
    def _start_server(self, tmp):
        class FakeModel:
            def param_count(self):
                return 53_508_480

        class FakeBackend:
            def __init__(self, model_dir, ckpt_name, use_int8):
                self.ckpt_path = os.path.join(model_dir, "millm_pro_53m_final_fp16.pt")
                self.quant = "int8" if use_int8 else "fp32"
                self.model = FakeModel()
                self.last_trace = []

            def reply(self, prompt, settings):
                del prompt, settings
                return "Hola", 1, 0.1

        with open(os.path.join(tmp, "millm_pro_53m_final_fp16.pt"), "wb") as fh:
            fh.write(b"PK" + bytes([3, 4]))
        srv = web_ui.create_server(
            "127.0.0.1",
            0,
            tmp,
            default_ckpt="auto",
            default_int8=False,
            backend_factory=FakeBackend,
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, t

    def _post(self, port, body, headers):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode("utf-8")
            conn.request("POST", "/api/chat", body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = raw
            return resp.status, data
        finally:
            conn.close()

    def _get_status(self, port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/api/status")
            r = conn.getresponse()
            return r.status, json.loads(r.read().decode("utf-8"))
        finally:
            conn.close()

    def test_http_validation_and_ckpt_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            srv, t = self._start_server(tmp)
            port = srv.server_address[1]
            try:
                st, _ = self._post(port, b"{}", {"Content-Type": "text/plain"})
                self.assertEqual(st, 415)

                st, _ = self._post(
                    port,
                    {"message": "hola"},
                    {"Content-Type": "application/json", "Origin": "http://evil.example"},
                )
                self.assertEqual(st, 403)

                st, _ = self._post(
                    port,
                    b"{}",
                    {
                        "Content-Type": "application/json",
                        "Content-Length": str(300 * 1024),
                    },
                )
                self.assertEqual(st, 413)

                st, data = self._post(
                    port,
                    {"message": "hola", "ckpt": "../x.pt"},
                    {"Content-Type": "application/json"},
                )
                self.assertEqual(st, 400)
                self.assertIn("Checkpoint", data["error"])

                bad_payloads = (
                    {"message": "hola", "temperature": 2.0},
                    {"message": "hola", "max_new_tokens": 9999},
                    {"message": "hola", "top_p": 0.0},
                    {"message": "hola", "repetition_penalty": 3.0},
                    {"message": 123},
                )
                for payload in bad_payloads:
                    with self.subTest(payload=payload):
                        st, _ = self._post(
                            port, payload, {"Content-Type": "application/json"}
                        )
                        self.assertEqual(st, 400)

                st, status = self._get_status(port)
                self.assertEqual(st, 200)
                self.assertEqual(status["params_m"], 0.0)

                st, data = self._post(
                    port, {"message": "hola"}, {"Content-Type": "application/json"}
                )
                self.assertEqual(st, 200)
                self.assertEqual(data["answer"], "Hola")

                st, status = self._get_status(port)
                self.assertEqual(st, 200)
                self.assertAlmostEqual(status["params_m"], 53.51, places=2)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)


class TestRunnerAndMerge(unittest.TestCase):
    def test_exec_streaming_local_timeout(self):
        release = threading.Event()

        class FakeStdout:
            def __iter__(self):
                yield "linea inicial\n"
                release.wait(5)

        class FakeProc:
            def __init__(self):
                self.stdout = FakeStdout()
                self.killed = False

            def kill(self):
                self.killed = True
                release.set()

            def wait(self, timeout=None):
                return 0

        fake = FakeProc()
        with mock.patch.object(colab_runner, "find_colab_exe", return_value="/fake/colab"):
            with mock.patch.object(colab_runner.subprocess, "Popen", return_value=fake):
                start = time.monotonic()
                code = colab_runner.exec_streaming("s", "script.py", timeout=0.3)
                elapsed = time.monotonic() - start
        self.assertEqual(code, 124)
        self.assertTrue(fake.killed)
        self.assertLess(elapsed, 2.0)

    def test_download_chunked_sha256(self):
        payload = b"contenido de prueba" * 100
        with tempfile.TemporaryDirectory() as tmp:
            remote = os.path.join(tmp, "remote.pt")
            half = len(payload) // 2
            with open(remote + ".part0", "wb") as fh:
                fh.write(payload[:half])
            with open(remote + ".part1", "wb") as fh:
                fh.write(payload[half:])

            def fake_run(cmd, check=False):
                del check
                src, dst = cmd[-2], cmd[-1]
                shutil.copyfile(src, dst)
                return types.SimpleNamespace(returncode=0)

            out = os.path.join(tmp, "final.pt")
            with mock.patch.object(colab_runner, "find_colab_exe", return_value="/fake/colab"):
                with mock.patch.object(colab_runner.subprocess, "run", side_effect=fake_run):
                    total = colab_runner.download_chunked(
                        "s",
                        remote,
                        out,
                        2,
                        expected_sha256=hashlib.sha256(payload).hexdigest(),
                    )
                    self.assertEqual(total, len(payload))
                    with open(out, "rb") as fh:
                        self.assertEqual(fh.read(), payload)
                    with self.assertRaises(ValueError):
                        colab_runner.download_chunked(
                            "s", remote, out, 2, expected_sha256="0" * 64
                        )
                    self.assertFalse(os.path.exists(out))

    def test_merge_numpy_chunk_zero_removes_stale_parts(self):
        cfg = {"vocab_size": 4, "hidden_size": 4}
        state = {"w": np.arange(16, dtype=np.float16).reshape(4, 4)}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "a.pt")
            p2 = os.path.join(tmp, "b.pt")
            merge_models.write_pt_without_torch(p1, cfg, state)
            merge_models.write_pt_without_torch(
                p2, cfg, {k: v + 2 for k, v in state.items()}
            )
            out = os.path.join(tmp, "merged.pt")
            with open(out + ".part0", "wb") as fh:
                fh.write(b"viejo")
            res = merge_models.merge_checkpoints_numpy(
                "linear", [p1, p2], out, weights=[1.0, 1.0], chunk_mb=0
            )
            self.assertEqual(res, out)
            self.assertEqual([n for n in os.listdir(tmp) if ".part" in n], [])
            loaded_cfg, loaded_state = load_pt_without_torch(out)
            self.assertEqual(loaded_cfg.get("vocab_size"), cfg["vocab_size"])
            self.assertEqual(loaded_cfg.get("hidden_size"), cfg["hidden_size"])
            np.testing.assert_allclose(
                loaded_state["w"].astype(np.float32),
                (state["w"] + 1).astype(np.float16).astype(np.float32),
                atol=1e-3,
            )
            with self.assertRaises(ValueError):
                merge_models.write_chunks(out, chunk_mb=0)


class TestConfigurablePaths(unittest.TestCase):
    def test_env_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            d1 = os.path.join(tmp, "m1")
            d2 = os.path.join(tmp, "m2")
            with mock.patch.dict(os.environ, {"MILLM_MODEL_DIRS": d1 + os.pathsep + d2}):
                self.assertEqual(cli.default_model_dirs(), (d1, d2))
            with mock.patch.dict(os.environ, {"MILLM_MODEL_DIR": d1}):
                self.assertEqual(chat_cli.default_local_dir(), d1)
                self.assertEqual(benchmark.default_local_dir(), d1)
            with mock.patch.dict(
                os.environ, {"COLAB_EXE": os.path.join(tmp, "colab.exe")}
            ):
                self.assertEqual(
                    colab_runner.default_colab_exe(), os.path.join(tmp, "colab.exe")
                )
        with mock.patch.dict(os.environ, {"MILLM_MODEL_DIRS": ""}):
            dirs = cli.default_model_dirs()
            self.assertIn(
                os.path.join(".gemini", "antigravity", "scratch", "mi-llm-pro-53m"),
                dirs[0],
            )

    def test_chat_resolve_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "ok.pt"), "wb") as fh:
                fh.write(b"x")
            self.assertEqual(
                chat_cli.resolve_local_ckpt(tmp, "ok.pt"),
                os.path.join(tmp, "ok.pt"),
            )
            for bad in (
                "../ok.pt",
                ".." + os.sep + "ok.pt",
                os.path.abspath(os.path.join(tmp, "ok.pt")),
                "",
                "..",
                "sub/ok.pt",
            ):
                with self.subTest(bad=bad):
                    self.assertIsNone(chat_cli.resolve_local_ckpt(tmp, bad))


if __name__ == "__main__":
    unittest.main()
