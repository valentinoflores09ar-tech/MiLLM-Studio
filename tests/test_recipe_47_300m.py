"""Tests de la receta 47 (MiLLM-ES v3 300M): conteo exacto de parametros y --dry_run."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.parse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "training_scripts")
SCRIPT_47 = os.path.join(SCRIPTS_DIR, "47_pipeline_300m_a100_es.py")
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
        [sys.executable, "-B", SCRIPT_47, "--dry_run", *extra],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


class TestRecipe47MiLLM300M(unittest.TestCase):
    def test_exact_300m_parameter_count_matches_model_formula_and_budget(self):
        mod47 = _load_module(SCRIPT_47, "millm_test_r47")
        budget_mod = _load_module(BUDGET_SCRIPT, "millm_test_budget_300m")

        cfg = mod47.CFG
        exact = mod47.compute_exact_params(cfg, use_qk_norm=True)
        self.assertEqual(mod47.PARAMS_300M, 303_353_856)
        self.assertEqual(exact, mod47.PARAMS_300M)
        self.assertGreaterEqual(exact, 295_000_000)
        self.assertLessEqual(exact, 310_000_000)

        # Consistencia con calc_millm_budget.py
        preset = budget_mod.PRESETS["300m"]
        budget = budget_mod.compute_millm_budget(**preset)
        self.assertEqual(budget["unique_params"], mod47.PARAMS_300M)
        self.assertEqual(preset["vocab_size"], cfg["vocab_size"])
        self.assertEqual(preset["hidden_size"], cfg["hidden_size"])
        self.assertEqual(preset["num_layers"], cfg["num_layers"])
        self.assertEqual(preset["num_heads"], cfg["num_heads"])
        self.assertEqual(preset["num_kv_heads"], cfg["num_kv_heads"])
        self.assertEqual(preset["intermediate_size"], cfg["intermediate_size"])
        self.assertEqual(preset["seq_len"], cfg["seq_len"])
        # Multiplo de 32 en todas las dimensiones de peso para GGML q8_0/q4_0.
        for key in ("hidden_size", "intermediate_size", "vocab_size"):
            self.assertEqual(int(cfg[key]) % 32, 0, key)

        # Si torch esta disponible en el entorno, validar contra MiLLM(MiLLMConfig) real.
        if importlib.util.find_spec("torch") is not None:
            from millm_studio.model import MiLLM, MiLLMConfig

            mcfg = MiLLMConfig(
                vocab_size=int(cfg["vocab_size"]),
                hidden_size=int(cfg["hidden_size"]),
                num_hidden_layers=int(cfg["num_layers"]),
                num_attention_heads=int(cfg["num_heads"]),
                num_key_value_heads=int(cfg["num_kv_heads"]),
                intermediate_size=int(cfg["intermediate_size"]),
                max_position_embeddings=int(cfg["seq_len"]),
                rope_theta=float(cfg["rope_theta"]),
                use_qk_norm=True,
            )
            model = MiLLM(mcfg)
            seen = set()
            unique_total = 0
            for p in model.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    unique_total += p.numel()
            self.assertEqual(unique_total, mod47.PARAMS_300M)

    def test_dry_run_all_stages_clean_and_contains_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_dry("--work_dir", tmp, "--stage", "all", "--compile")
            out = proc.stdout
            # --dry_run nunca escribe archivos en disco.
            self.assertEqual(os.listdir(tmp), [])

        for token in (
            "303,353,856",
            "millm_studio data",
            "22_datos_razonamiento_es.py",
            "33_datos_preferencias_dpo_es.py",
            "millm_studio pretrain",
            "--vocab_size 32000",
            "--hidden_size 1024",
            "--num_layers 24",
            "--num_heads 16",
            "--num_kv_heads 4",
            "--intermediate_size 2816",
            "--seq_len 2048",
            "--rope_theta 100000.0",
            "--init_from",
            "cooldown_metrics.jsonl",
            "millm_studio sft",
            "--epochs 1",
            "millm_studio dpo",
            "dpo_metrics.jsonl",
            "millm_studio reason",
            "millm_es_300m_v3_fp16.pt",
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
                SCRIPT_47,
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


class TestColabNotebooks300mQRAndBuildAll(unittest.TestCase):
    def test_training_notebook_has_300m_mode_colab_live_qr_and_section_8_last(self):
        with open(TRAIN_NB, "rb") as fh:
            raw = fh.read()
        self.assertTrue(raw.endswith(b"\n"))
        nb = json.loads(raw.decode("utf-8"))
        ids = [c.get("id") for c in nb["cells"]]
        self.assertEqual(len(ids), len(set(ids)))

        # Invariante critica: Seccion 8 sigue siendo las ultimas 2 celdas.
        self.assertEqual(ids[-2], "sec8-datos-propios-factory-md")
        self.assertEqual(ids[-1], "sec8-datos-propios-factory-code")

        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=cell["id"])

        by_id = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
        self.assertIn('["53m", "150m", "250m", "300m", "500m", "chess_50m"]', by_id["sec5-config-code"])
        self.assertIn("/content/mi_llm_300m", by_id["sec5-config-code"])
        self.assertIn("millm_es_300m_v3_fp16.pt", by_id["sec5-config-code"])
        for cid in (
            "sec5-300-1-data-code",
            "sec5-300-2-pretrain-code",
            "sec5-300-3-cooldown-code",
            "sec5-300-4-sft-dpo-code",
            "sec5-300-5-reason-code",
            "sec5-300-6-eval-gguf-code",
        ):
            self.assertIn("47_pipeline_300m_a100_es.py", by_id[cid])
            self.assertLess(ids.index(cid), ids.index("sec5-close-md"))

        # Ejecutar build_millmbox_import_url desde la celda QR y validar contrato @box
        qr_env = {}
        exec(compile(by_id["sec6-colab-live-qr-code"], "sec6-colab-live-qr-code", "exec"), qr_env)
        builder = qr_env["build_millmbox_import_url"]
        sha = "a" * 64
        deep = builder(
            name="MiLLM-ES v3 300M",
            quant="Q8_0",
            https_url="https://demo.trycloudflare.com/millm-es-v3-300m-q8_0.gguf",
            size_bytes=321_000_000,
            sha256_hex=sha,
            template="millm",
        )
        self.assertTrue(deep.startswith("millmbox://import?"))
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(deep).query)
        self.assertEqual(qs["name"], ["MiLLM-ES v3 300M"])
        self.assertEqual(qs["quant"], ["Q8_0"])
        self.assertEqual(qs["url"], ["https://demo.trycloudflare.com/millm-es-v3-300m-q8_0.gguf"])
        self.assertEqual(qs["size"], ["321000000"])
        self.assertEqual(qs["sha256"], [sha])
        self.assertEqual(qs["template"], ["millm"])
        self.assertEqual(qs["source"], ["colab-live"])
        with self.assertRaises(ValueError):
            builder("x", "Q8_0", "http://insecure.example/m.gguf", 10, sha)

    def test_build_all_colab_notebook_valid_json_ast_and_targets(self):
        with open(BUILD_NB, "rb") as fh:
            raw = fh.read()
        self.assertTrue(raw.endswith(b"\n"))
        nb = json.loads(raw.decode("utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        ids = [c.get("id") for c in nb["cells"]]
        self.assertTrue(all(ids))
        self.assertEqual(len(ids), len(set(ids)))

        full_text = raw.decode("utf-8")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=cell["id"])

        for marker in (
            "MiLLM-Studio",
            "MiLLM-browser",
            "MiLLM-Box",
            "cargo fmt --all -- --check",
            "cargo clippy --workspace --all-targets -- -D warnings",
            "libwebkit2gtk-4.1-dev",
            "platforms;android-35",
            "expo prebuild --platform android --clean",
            "./gradlew assembleRelease",
            "SHA256SUMS.txt",
        ):
            self.assertIn(marker, full_text)
        self.assertNotIn("colab.exe", full_text)


if __name__ == "__main__":
    unittest.main()
