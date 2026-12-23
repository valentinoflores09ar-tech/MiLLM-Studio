import glob
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "training_scripts")
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")


def _load_script_module(filename: str, mod_name: str):
    if SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SCRIPTS_DIR)
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(SCRIPTS_DIR, filename))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestExpandedTrainingScripts25To40(unittest.TestCase):
    def test_exact_count_and_numbering_01_to_47(self):
        scripts = sorted(
            os.path.basename(p) for p in glob.glob(os.path.join(SCRIPTS_DIR, "[0-9][0-9]_*.py"))
        )
        self.assertEqual(len(scripts), 47, f"Se esperaban 47 recetas, encontradas: {scripts}")
        prefixes = [name[:2] for name in scripts]
        self.assertEqual(prefixes, [f"{i:02d}" for i in range(1, 48)])

    def test_recipe_26_curriculum_disjoint_heldout_and_dry_run_clean(self):
        script = os.path.join(SCRIPTS_DIR, "26_datos_curriculum_estrecho_es.py")
        with tempfile.TemporaryDirectory() as tmp:
            dry = subprocess.run(
                [sys.executable, "-B", script, "--work_dir", tmp, "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stdout + "\n" + dry.stderr)
            self.assertEqual(os.listdir(tmp), [])

            run = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    script,
                    "--work_dir",
                    tmp,
                    "--stories",
                    "120",
                    "--dialogues",
                    "40",
                    "--logic_examples",
                    "30",
                    "--code_examples",
                    "30",
                    "--val_stories",
                    "25",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

            data_dir = os.path.join(tmp, "data")
            train_txt = os.path.join(data_dir, "curriculum_estrecho_es.txt")
            sft_jsonl = os.path.join(data_dir, "curriculum_estrecho_sft.jsonl")
            val_txt = os.path.join(data_dir, "curriculum_val_heldout.txt")
            for p in (train_txt, sft_jsonl, val_txt):
                self.assertTrue(os.path.isfile(p), f"Falta archivo esperado: {p}")

            with open(train_txt, "r", encoding="utf-8") as fh:
                train_docs = {d.strip() for d in fh.read().split("<|eos|>") if d.strip()}
            with open(val_txt, "r", encoding="utf-8") as fh:
                val_docs = {d.strip() for d in fh.read().split("<|eos|>") if d.strip()}
            self.assertEqual(len(val_docs), 25)
            self.assertTrue(train_docs.isdisjoint(val_docs), "Fuga detectada entre train y held-out")

            with open(sft_jsonl, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(rows), 100)
            for row in rows:
                self.assertTrue(row["user"].strip())
                self.assertTrue(row["assistant"].strip())

    def test_recipe_33_dpo_dataset_generation_and_dry_run(self):
        script = os.path.join(SCRIPTS_DIR, "33_datos_preferencias_dpo_es.py")
        with tempfile.TemporaryDirectory() as tmp:
            dry = subprocess.run(
                [sys.executable, "-B", script, "--work_dir", tmp, "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stdout + "\n" + dry.stderr)
            self.assertEqual(os.listdir(tmp), [])

            run = subprocess.run(
                [sys.executable, "-B", script, "--work_dir", tmp],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)

            out_jsonl = os.path.join(tmp, "data", "dpo_preferencias_es.jsonl")
            self.assertTrue(os.path.isfile(out_jsonl))
            with open(out_jsonl, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertGreaterEqual(len(rows), 120)
            seen_triples = set()
            for row in rows:
                p = row["prompt"].strip()
                c = row["chosen"].strip()
                r = row["rejected"].strip()
                self.assertTrue(p and c and r)
                self.assertNotEqual(c, r)
                seen_triples.add((p, c, r))
            self.assertGreaterEqual(len(seen_triples), 120)

    def test_recipe_40_master_btm_dry_run_presets(self):
        script = os.path.join(SCRIPTS_DIR, "40_pipeline_btm_5_ramas_completo.py")
        p150 = subprocess.run(
            [sys.executable, "-B", script, "--preset", "150m", "--stage", "all", "--dry_run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(p150.returncode, 0, p150.stdout + "\n" + p150.stderr)
        for token in (
            "--hidden_size 896",
            "--num_layers 16",
            "--num_heads 14",
            "--num_kv_heads 2",
            "--intermediate_size 2432",
            "--method ties",
        ):
            self.assertIn(token, p150.stdout)

        p88 = subprocess.run(
            [
                sys.executable,
                "-B",
                script,
                "--preset",
                "88m",
                "--merge_method",
                "dare_ties",
                "--stage",
                "all",
                "--dry_run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(p88.returncode, 0, p88.stdout + "\n" + p88.stderr)
        for token in (
            "--hidden_size 768",
            "--num_layers 12",
            "--num_heads 12",
            "--num_kv_heads 2",
            "--intermediate_size 2048",
            "--method dare_ties",
        ):
            self.assertIn(token, p88.stdout)

    def test_new_recipe_modules_export_expected_presets(self):
        mod28 = _load_script_module("28_pretrain_88m_es.py", "millm_test_r28")
        self.assertEqual(mod28.PARAMS_88M, 85_741_824)
        mod30 = _load_script_module("30_contexto_largo_rope.py", "millm_test_r30")
        self.assertEqual(mod30.PRESETS["150m"]["hidden_size"], 896)

    def test_recipe38_stage_file_inside_is_accepted_by_resolve_local_ckpt(self):
        from millm_studio.chat_cli import resolve_local_ckpt

        mod38 = _load_script_module("38_eval_golden_y_val_bpb.py", "millm_test_r38")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            stage_dir = os.path.join(tmp, "_eval_stage")
            os.makedirs(out_dir, exist_ok=True)
            src_ckpt = os.path.join(out_dir, "millm_test_fp16.pt")
            with open(src_ckpt, "wb") as fh:
                fh.write(b"PKtest")
            dst_ckpt = os.path.join(stage_dir, "millm_test_fp16.pt")
            mod38._stage_file_inside(src_ckpt, dst_ckpt, dry_run=False)
            resolved = resolve_local_ckpt(stage_dir, "millm_test_fp16.pt")
            self.assertEqual(os.path.abspath(resolved or ""), os.path.abspath(dst_ckpt))


if __name__ == "__main__":
    unittest.main()
