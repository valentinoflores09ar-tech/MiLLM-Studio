import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

from millm_studio.chat_cli import ChatSettings, format_conversation_prompt, handle_slash_command
from millm_studio.colab_runner import reassemble_chunks
from millm_studio.train_grpo import extract_python_code, verify_python_solution

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestGRPOVerifier(unittest.TestCase):
    def test_extract_python_code_fenced_and_raw(self):
        fenced = "Aquí tenés:\n```python\ndef sumar(a, b):\n    return a + b\n```\nListo."
        self.assertEqual(extract_python_code(fenced), "def sumar(a, b):\n    return a + b")
        raw = "Claro!\ndef doble(x):\n    return x * 2"
        self.assertEqual(extract_python_code(raw), "def doble(x):\n    return x * 2")

    def test_verify_python_solution_outcomes(self):
        tests = ("assert sumar(2, 3) == 5", "assert sumar(-1, 1) == 0")
        rew, passed, total, reason = verify_python_solution(
            "```python\ndef sumar(a, b):\n    return a + b\n```", tests
        )
        self.assertEqual((rew, passed, total, reason), (1.0, 2, 2, "ok"))

        rew_bad, passed_bad, _, _ = verify_python_solution("def sumar(a, b):\n    return a - b", tests)
        self.assertLess(rew_bad, 1.0)
        self.assertEqual(passed_bad, 0)

        rew_syn, _, _, reason_syn = verify_python_solution("def sumar(a, b:\n return", tests)
        self.assertEqual(rew_syn, 0.0)
        self.assertIn("sintaxis", reason_syn)

        rew_to, _, _, reason_to = verify_python_solution(
            "def sumar(a, b):\n    while True:\n        pass", tests, timeout_s=0.4
        )
        self.assertEqual(rew_to, 0.0)
        self.assertEqual(reason_to, "timeout")


class TestColabRunnerHelpers(unittest.TestCase):
    def test_reassemble_chunks_exact_sha256(self):
        payload = os.urandom(250_000)
        expected_hash = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            p0 = os.path.join(tmp, "f.part0")
            p1 = os.path.join(tmp, "f.part1")
            out = os.path.join(tmp, "out", "joined.bin")
            with open(p0, "wb") as f:
                f.write(payload[:100_000])
            with open(p1, "wb") as f:
                f.write(payload[100_000:])
            written = reassemble_chunks([p0, p1], out, buf_size=4096)
            self.assertEqual(written, len(payload))
            with open(out, "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), expected_hash)


class TestChatCLI(unittest.TestCase):
    def test_prompt_formatting_and_slash_commands(self):
        history = [("Hola", "¡Hola!"), ("¿2+2?", "4")]
        prompt = format_conversation_prompt(history, "Escribí una función", max_turns=1)
        self.assertNotIn("Hola", prompt)
        self.assertIn("<|user|>\n¿2+2?\n<|assistant|>\n4\n<|end|>", prompt)
        self.assertTrue(prompt.endswith("<|user|>\nEscribí una función\n<|assistant|>\n"))

        settings = ChatSettings()
        stats = {"turns": 1.0, "total_tokens": 50.0, "total_sec": 1.0}
        cont, msg = handle_slash_command("/temp 0.3", settings, history, stats)
        self.assertTrue(cont)
        self.assertAlmostEqual(settings.temperature, 0.3)
        self.assertIn("0.30", msg)

        cont_t, _ = handle_slash_command("/tokens 256", settings, history, stats)
        self.assertTrue(cont_t)
        self.assertEqual(settings.max_new_tokens, 256)

        cont_r, _ = handle_slash_command("/reset", settings, history, stats)
        self.assertTrue(cont_r)
        self.assertEqual(history, [])

        cont_q, _ = handle_slash_command("/salir", settings, history, stats)
        self.assertFalse(cont_q)


class TestCLICommands(unittest.TestCase):
    def test_cli_info_and_check(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for subcmd in ("info", "check"):
            proc = subprocess.run(
                [sys.executable, "-m", "millm_studio", subcmd],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_pretrain_no_double_shift_regression(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src_path = os.path.join(root, "millm_studio", "train_pretrain.py")
        with open(src_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("model(x, labels=x)", src)
        self.assertNotIn("seqs[:, 1:]", src)


@unittest.skipUnless(HAS_TORCH, "PyTorch no instalado localmente (corre en Colab)")
class TestPyTorchArchitecture(unittest.TestCase):
    def test_v2_model_and_muon_step(self):
        import torch
        from millm_studio.model import MiLLM, MiLLMConfig
        from millm_studio.muon import HybridMuonAdamW

        cfg = MiLLMConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64, max_position_embeddings=32)
        m = MiLLM(cfg)
        opt = HybridMuonAdamW(m, muon_lr=0.01, adamw_lr=1e-3)
        x = torch.randint(0, 128, (2, 16))
        _, loss, _ = m(x, labels=x)
        loss.backward()
        opt.optimizers[0].step()
        opt.optimizers[1].step()
        out = m.generate(x[:1, :4], max_new_tokens=4, temperature=0.0)
        self.assertEqual(out.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
