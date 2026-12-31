"""Tests de la receta 50 (MiLLM-ES v3 500M): conteo exacto de parametros, --dry_run y notebooks."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "training_scripts")
SCRIPT_50 = os.path.join(SCRIPTS_DIR, "50_pipeline_500m_a100_es.py")
BUDGET_SCRIPT = os.path.join(
    REPO_ROOT, ".agents", "skills", "millm-colab-trainer", "scripts", "calc_millm_budget.py"
)
TRAIN_NB = os.path.join(REPO_ROOT, "notebooks", "MiLLM_Studio_Colab.ipynb")
BUILD_NB = os.path.join(REPO_ROOT, "notebooks", "MiLLM_Build_All_Colab.ipynb")


def _load_module(path: str, name: str):
    if SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SCRIPTS_DIR)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_dry(*extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", SCRIPT_50, "--dry_run", *extra],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


class TestRecipe50MiLLM500M(unittest.TestCase):
    def test_exact_500m_parameter_count_matches_model_formula_and_budget(self):
        mod50 = _load_module(SCRIPT_50, "millm_test_r50")
        budget_mod = _load_module(BUDGET_SCRIPT, "millm_test_budget_500m")

        cfg = mod50.CFG
        exact = mod50.compute_exact_params(cfg, use_qk_norm=True)
        self.assertEqual(mod50.PARAMS_500M, 501_093_888)
        self.assertEqual(exact, mod50.PARAMS_500M)
        self.assertGreaterEqual(exact, 495_000_000)
        self.assertLessEqual(exact, 510_000_000)

        preset = budget_mod.PRESETS["500m"]
        budget = budget_mod.compute_millm_budget(**preset)
        self.assertEqual(budget["unique_params"], mod50.PARAMS_500M)
        for key in (
            "vocab_size",
            "hidden_size",
            "num_layers",
            "num_heads",
            "num_kv_heads",
            "intermediate_size",
            "seq_len",
        ):
            self.assertEqual(preset[key], cfg[key], key)
        for key in ("hidden_size", "intermediate_size", "vocab_size"):
            self.assertEqual(int(cfg[key]) % 32, 0, key)

    def test_dry_run_all_stages_clean_and_contains_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_dry("--work_dir", tmp, "--stage", "all", "--compile")
            out = proc.stdout
            self.assertEqual(os.listdir(tmp), [])

        for token in (
            "501,093,888",
            "millm_studio data",
            "22_datos_razonamiento_es.py",
            "33_datos_preferencias_dpo_es.py",
            "millm_studio pretrain",
            "--vocab_size 32000",
            "--hidden_size 1280",
            "--num_layers 26",
            "--num_heads 20",
            "--num_kv_heads 4",
            "--intermediate_size 3584",
            "--seq_len 2048",
            "--rope_theta 100000.0",
            "--init_from",
            "cooldown_metrics.jsonl",
            "millm_studio sft",
            "--epochs 1",
            "millm_studio dpo",
            "dpo_metrics.jsonl",
            "millm_studio reason",
            "millm_es_500m_v3_fp16.pt",
            "millm_studio eval",
            "--golden",
            "millm_studio export-safetensors",
            "millm_studio export-gguf",
            "--quant q8_0",
            "--quant q4_0",
            "--modelfile",
            "--compile",
        ):
            self.assertIn(token, out)
        self.assertNotIn("colab.exe", out)

    def test_dry_run_each_individual_stage_is_isolated(self):
        expected_by_stage = {
            "data": ("millm_studio data", "millm_studio pretrain"),
            "pretrain": ("millm_studio pretrain", "millm_studio sft"),
            "cooldown": ("--init_from", "millm_studio sft"),
            "sft": ("millm_studio sft", "millm_studio dpo"),
            "dpo": ("millm_studio dpo", "millm_studio reason"),
            "reason": ("millm_studio reason", "millm_studio eval"),
            "eval": ("millm_studio eval", "millm_studio export-gguf"),
            "gguf": ("millm_studio export-safetensors", "millm_studio pretrain"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for stage, (must_have, must_not_have) in expected_by_stage.items():
                with self.subTest(stage=stage):
                    out = _run_dry("--work_dir", tmp, "--stage", stage).stdout
                    self.assertIn(must_have, out)
                    self.assertNotIn(must_not_have, out)
            self.assertEqual(os.listdir(tmp), [])

    def test_rejects_invalid_step_bounds(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                SCRIPT_50,
                "--dry_run",
                "--target_steps",
                "500",
                "--total_steps",
                "100",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("total_steps", proc.stdout + proc.stderr)


class TestColabNotebooks500mAndFourProjects(unittest.TestCase):
    def test_training_notebook_has_500m_mode_and_section_8_last(self):
        with open(TRAIN_NB, "rb") as fh:
            raw = fh.read()
        self.assertTrue(raw.endswith(b"\n"))
        nb = json.loads(raw.decode("utf-8"))
        ids = [c.get("id") for c in nb["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[-2], "sec8-datos-propios-factory-md")
        self.assertEqual(ids[-1], "sec8-datos-propios-factory-code")

        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=cell["id"])

        by_id = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
        self.assertIn('["53m", "150m", "250m", "300m", "500m", "chess_50m"]', by_id["sec5-config-code"])
        self.assertIn("/content/mi_llm_500m", by_id["sec5-config-code"])
        self.assertIn("millm_es_500m_v3_fp16.pt", by_id["sec5-config-code"])
        for cid in (
            "sec5-500-1-data-code",
            "sec5-500-2-pretrain-code",
            "sec5-500-3-cooldown-code",
            "sec5-500-4-sft-dpo-code",
            "sec5-500-5-reason-code",
            "sec5-500-6-eval-gguf-code",
        ):
            self.assertIn("50_pipeline_500m_a100_es.py", by_id[cid])
            self.assertLess(ids.index(cid), ids.index("sec5-close-md"))
        self.assertNotIn("colab.exe", raw.decode("utf-8"))

    def test_build_all_colab_notebook_covers_all_four_projects(self):
        with open(BUILD_NB, "rb") as fh:
            raw = fh.read()
        self.assertTrue(raw.endswith(b"\n"))
        nb = json.loads(raw.decode("utf-8"))
        ids = [c.get("id") for c in nb["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=cell["id"])
        full_text = raw.decode("utf-8")
        for marker in ("MiLLM-Web", "BUILD_WEB", "MiLLM-Web-static.zip", "catalog.json"):
            self.assertIn(marker, full_text)
        self.assertNotIn("colab.exe", full_text)


if __name__ == "__main__":
    unittest.main()
