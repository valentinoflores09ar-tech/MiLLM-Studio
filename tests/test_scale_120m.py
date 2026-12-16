"""Tests unitarios stdlib para escalado 120M, SFT multi-turno y presupuesto Colab."""

import importlib.util
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from millm_studio.train_sft import encode_multiturn_sft


class _FakeTokenizer:
    """Tokenizador determinístico por caracteres/líneas para probar enmascarado SFT sin deps."""

    def encode(self, text: str):
        return SimpleNamespace(ids=[ord(ch) + 10 for ch in text])

    def decode_ids(self, ids):
        return "".join(chr(i - 10) for i in ids if i != -100)


class TestMultiTurnSFTMasking(unittest.TestCase):
    def test_masks_system_user_and_prefix_across_turns(self):
        tok = _FakeTokenizer()
        messages = [
            {"role": "system", "content": "Sos MiLLM-ES."},
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Buenas, en que ayudo?"},
            {"role": "user", "content": "Explica Python"},
            {"role": "assistant", "content": "Es un lenguaje simple."},
        ]
        pair = encode_multiturn_sft(tok, messages, max_len=1024)
        self.assertIsNotNone(pair)
        ids, labels = pair
        self.assertEqual(len(ids), len(labels))
        self.assertTrue(any(v == -100 for v in labels))
        self.assertTrue(any(v != -100 for v in labels))

        unmasked_text = tok.decode_ids(labels)
        self.assertIn("Buenas, en que ayudo?", unmasked_text)
        self.assertIn("Es un lenguaje simple.", unmasked_text)
        self.assertNotIn("<|system|>", unmasked_text)
        self.assertNotIn("<|user|>", unmasked_text)
        self.assertNotIn("<|assistant|>", unmasked_text)
        self.assertNotIn("Explica Python", unmasked_text)

    def test_truncates_safely_and_returns_none_without_assistant(self):
        tok = _FakeTokenizer()
        messages = [
            {"role": "user", "content": "Mensaje largo de entrada " * 10},
            {"role": "assistant", "content": "Respuesta valida"},
        ]
        short = encode_multiturn_sft(tok, messages, max_len=20)
        self.assertIsNone(short)

        truncated = encode_multiturn_sft(tok, messages, max_len=275)
        self.assertIsNotNone(truncated)
        ids, labels = truncated
        self.assertLessEqual(len(ids), 275)
        self.assertEqual(len(ids), len(labels))
        self.assertTrue(any(v != -100 for v in labels))


class TestScalingCLIAndRecipe120M(unittest.TestCase):
    def test_cli_help_includes_120m_and_grad_checkpoint_flags(self):
        pre = subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", "pretrain", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in (
            "--num_heads",
            "--num_kv_heads",
            "--intermediate_size",
            "--rope_theta",
            "--grad_checkpoint",
        ):
            self.assertIn(flag, pre.stdout)

        sft = subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", "sft", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--grad_checkpoint", sft.stdout)

    def test_recipe_21_dry_run_emits_120m_config(self):
        script = os.path.join(REPO_ROOT, "training_scripts", "21_pretrain_120m_es.py")
        proc = subprocess.run(
            [sys.executable, "-B", script, "--dry_run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        out = proc.stdout + proc.stderr
        for token in (
            "--hidden_size 768",
            "--num_layers 16",
            "--num_heads 12",
            "--num_kv_heads 4",
            "--intermediate_size 2304",
            "--seq_len 1024",
            "--rope_theta 100000.0",
            "--grad_checkpoint",
        ):
            self.assertIn(token, out)

    def test_calc_millm_budget_exact_params(self):
        mod_path = os.path.join(
            REPO_ROOT,
            ".agents",
            "skills",
            "millm-colab-trainer",
            "scripts",
            "calc_millm_budget.py",
        )
        spec = importlib.util.spec_from_file_location("calc_millm_budget", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        r53 = mod.compute_millm_budget(**mod.PRESETS["53m"])
        r120 = mod.compute_millm_budget(**mod.PRESETS["120m"])
        r250 = mod.compute_millm_budget(**mod.PRESETS["250m"])
        self.assertEqual(r53["unique_params"], 53_508_480)
        self.assertEqual(r120["unique_params"], 122_710_784)
        self.assertGreater(r250["unique_params"], 240_000_000)


if __name__ == "__main__":
    unittest.main()
