"""Tests stdlib para el pipeline <=150M de razonamiento y espanol."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from millm_studio.grpo_tasks import EVAL_TASKS
from millm_studio.reasoning import split_reasoning
from millm_studio.train_reasoning import encode_reasoning_sample


class _CharTokenizer:
    """Tokenizador deterministico caracter-a-caracter para probar pesos <think> sin torch."""

    def encode(self, text: str):
        return SimpleNamespace(ids=[ord(ch) + 10 for ch in text])

    def decode(self, ids):
        return "".join(chr(i - 10) for i in ids if i != -100)


class TestTrainReasoningSampleEncoding(unittest.TestCase):
    def test_multiturn_and_singleturn_weights_and_masks(self):
        tok = _CharTokenizer()
        ts = tok.encode("<think>").ids
        te = tok.encode("</think>").ids
        think_w = 2.5

        multi = {
            "messages": [
                {"role": "system", "content": "Sos MiLLM-ES."},
                {"role": "user", "content": "Quien te creo?"},
                {
                    "role": "assistant",
                    "content": "<think>\nPregunta de creador.\n</think>\nMe creo Valentino.",
                },
            ]
        }
        res = encode_reasoning_sample(tok, multi, 1024, ts, te, think_w)
        self.assertIsNotNone(res)
        f_ids, labels, weights = res
        self.assertEqual(len(f_ids), len(labels))
        self.assertEqual(len(f_ids), len(weights))

        think_chars = [ch for ch, w in zip([chr(i - 10) for i in f_ids], weights) if w == think_w]
        think_txt = "".join(think_chars)
        self.assertIn("<think>\nPregunta de creador.\n</think>", think_txt)

        ans_chars = [ch for ch, w in zip([chr(i - 10) for i in f_ids], weights) if w == 1.0]
        ans_txt = "".join(ans_chars)
        self.assertIn("Me creo Valentino.", ans_txt)
        self.assertNotIn("Quien te creo?", ans_txt)

        masked_w = [w for lbl, w in zip(labels, weights) if lbl == -100]
        self.assertTrue(masked_w)
        self.assertTrue(all(w == 0.0 for w in masked_w))

        single = {
            "user": "2+2?",
            "assistant": "<think>\nSumo 2+2=4.\n</think>\nEs 4.",
        }
        s_res = encode_reasoning_sample(tok, single, 512, ts, te, think_w)
        self.assertIsNotNone(s_res)
        s_ids, s_lbl, s_w = s_res
        self.assertEqual(len(s_ids), len(s_lbl))
        self.assertEqual(len(s_ids), len(s_w))
        self.assertTrue(any(w == think_w for w in s_w))
        self.assertTrue(any(w == 1.0 for w in s_w))
        self.assertTrue(all(w == 0.0 for lbl, w in zip(s_lbl, s_w) if lbl == -100))


class TestRecipes22And23(unittest.TestCase):
    def test_recipe_22_dry_run_and_generation_no_eval_leak(self):
        script_22 = os.path.join(REPO_ROOT, "training_scripts", "22_datos_razonamiento_es.py")
        with tempfile.TemporaryDirectory() as tmp:
            dry = subprocess.run(
                [sys.executable, "-B", script_22, "--work_dir", tmp, "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[dry-run]", dry.stdout)
            expected_out = os.path.join(tmp, "data", "sft_razonamiento_es_multiturno.jsonl")
            self.assertFalse(os.path.exists(expected_out))

            real = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    script_22,
                    "--work_dir",
                    tmp,
                    "--creator_name",
                    "ValentinoTest",
                    "--math_count",
                    "650",
                    "--logic_count",
                    "450",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("TOTAL=", real.stdout)
            self.assertTrue(os.path.isfile(expected_out))

            with open(expected_out, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            self.assertGreaterEqual(len(rows), 1000)

            eval_names = {t.name for t in EVAL_TASKS}
            eval_prompts = {t.prompt for t in EVAL_TASKS}
            found_creator = False
            math_checked = 0
            logic_checked = 0
            for row in rows:
                src = row.get("source", "")
                if "messages" in row:
                    joined = " ".join(m.get("content", "") for m in row["messages"])
                    if "ValentinoTest" in joined:
                        found_creator = True
                    for m in row["messages"]:
                        self.assertNotIn(m.get("content", ""), eval_prompts)
                else:
                    user_txt = row["user"]
                    self.assertNotIn(user_txt, eval_prompts)
                    for ename in eval_names:
                        self.assertNotIn(ename, user_txt)
                    th, ans = split_reasoning(row["assistant"])
                    self.assertTrue(th)
                    self.assertTrue(ans)
                    if src == "synthetic-math-es":
                        math_checked += 1
                    elif src == "synthetic-logic-es":
                        logic_checked += 1
            self.assertTrue(found_creator)
            self.assertEqual(math_checked, 650)
            self.assertEqual(logic_checked, 450)

    def test_recipe_23_dry_run_enforces_150m_ceiling(self):
        script_23 = os.path.join(REPO_ROOT, "training_scripts", "23_pipeline_razonamiento_es_150m.py")
        ok = subprocess.run(
            [sys.executable, "-B", script_23, "--dry_run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("148,667,264", ok.stdout)
        for token in ("millm_studio data", "millm_studio pretrain", "millm_studio sft", "millm_studio reason", "--data", "millm_studio export-gguf"):
            self.assertIn(token, ok.stdout)

        bad = subprocess.run(
            [sys.executable, "-B", script_23, "--preset", "150m", "--num_layers", "17", "--dry_run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("150,000,000", bad.stdout + bad.stderr)

    def test_calc_millm_budget_preset_150m(self):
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
        r150 = mod.compute_millm_budget(**mod.PRESETS["150m"])
        self.assertEqual(r150["unique_params"], 148_667_264)
        self.assertLessEqual(r150["unique_params"], 150_000_000)


if __name__ == "__main__":
    unittest.main()
