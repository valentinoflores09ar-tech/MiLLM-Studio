"""Tests Fase 7 (ronda 2): reanudacion/seed/metrics, dedup y topes de datos,
receta 250M/A100, modo 250m del notebook y gate de evaluacion.

No requieren torch: el parseo de CLI se valida mockeando el `run_*` que
importaria torch, y el gate de la celda 6 del notebook se ejecuta con
`subprocess.run` simulado.
"""

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from millm_studio import (
    benchmark,
    data_pipeline,
    metrics,
    reasoning,
    train_dpo,
    train_grpo,
    train_pretrain,
    train_reasoning,
    train_sft,
)
from millm_studio.grpo_tasks import EVAL_TASKS, TRAIN_TASKS

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(REPO_ROOT, "notebooks", "MiLLM_Studio_Colab.ipynb")
SCRIPT_07 = os.path.join(REPO_ROOT, "training_scripts", "07_sft_chat_es.py")
SCRIPT_23 = os.path.join(REPO_ROOT, "training_scripts", "23_pipeline_razonamiento_es_150m.py")
SCRIPT_25 = os.path.join(REPO_ROOT, "training_scripts", "25_datos_v2_heldout_es.py")
SCRIPT_46 = os.path.join(REPO_ROOT, "training_scripts", "46_pipeline_250m_a100_es.py")


def _load_notebook():
    with open(NB_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _cell(nb, cell_id):
    for cell in nb["cells"]:
        if cell.get("id") == cell_id:
            return cell
    return None


def _run_dry(script, *extra):
    return subprocess.run(
        [sys.executable, "-B", script, "--dry_run", *extra],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


class TestResumeArgparseAndMetrics(unittest.TestCase):
    def _capture_main(self, module, runner_name, argv):
        captured = {}

        def fake_runner(args):
            captured["args"] = args
            return 0

        with mock.patch.object(module, runner_name, side_effect=fake_runner):
            rc = module.main(argv)
        self.assertIn(rc, (None, 0))
        return captured["args"]

    def test_reason_parser_defaults_and_flags(self):
        parser = train_reasoning.build_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.seed, 42)
        self.assertEqual(defaults.save_every, 100)
        self.assertEqual(defaults.repeat_tasks, 3)
        self.assertEqual(defaults.repeat_handcrafted, 2)
        self.assertIsNone(defaults.metrics_out)
        self.assertFalse(defaults.reset_resume)

        custom = parser.parse_args(
            [
                "--seed", "7",
                "--save_every", "25",
                "--metrics_out", "r.jsonl",
                "--repeat_tasks", "1",
                "--repeat_handcrafted", "0",
                "--reset_resume",
            ]
        )
        self.assertEqual(custom.seed, 7)
        self.assertEqual(custom.save_every, 25)
        self.assertEqual(custom.metrics_out, "r.jsonl")
        self.assertEqual(custom.repeat_tasks, 1)
        self.assertEqual(custom.repeat_handcrafted, 0)
        self.assertTrue(custom.reset_resume)

    def test_reason_main_forwards_resume_flags(self):
        args = self._capture_main(
            train_reasoning,
            "run_reasoning",
            ["--steps", "5", "--seed", "11", "--save_every", "0", "--reset_resume", "--metrics_out", "m.jsonl"],
        )
        self.assertEqual(args.steps, 5)
        self.assertEqual(args.seed, 11)
        self.assertEqual(args.save_every, 0)
        self.assertTrue(args.reset_resume)
        self.assertEqual(args.metrics_out, "m.jsonl")

    def test_sft_dpo_grpo_main_parse_resume_and_seed(self):
        sft_args = self._capture_main(
            train_sft,
            "run_sft",
            [
                "--epochs", "1",
                "--seed", "3",
                "--reset_resume",
                "--save_every", "0",
                "--metrics_out", "sft.jsonl",
                "--lora_rank", "8",
            ],
        )
        self.assertEqual(sft_args.epochs, 1)
        self.assertEqual(sft_args.seed, 3)
        self.assertTrue(sft_args.reset_resume)
        self.assertEqual(sft_args.save_every, 0)
        self.assertEqual(sft_args.metrics_out, "sft.jsonl")
        self.assertEqual(sft_args.lora_rank, 8)

        dpo_args = self._capture_main(
            train_dpo,
            "run_dpo",
            ["--steps", "3", "--seed", "5", "--save_every", "2", "--reset_resume", "--metrics_out", "dpo.jsonl"],
        )
        self.assertEqual(dpo_args.steps, 3)
        self.assertEqual(dpo_args.seed, 5)
        self.assertEqual(dpo_args.save_every, 2)
        self.assertTrue(dpo_args.reset_resume)
        self.assertEqual(dpo_args.metrics_out, "dpo.jsonl")

        grpo_args = self._capture_main(
            train_grpo,
            "run_grpo",
            ["--steps", "2", "--seed", "9", "--save_every", "1", "--reset_resume", "--metrics_out", "grpo.jsonl"],
        )
        self.assertEqual(grpo_args.steps, 2)
        self.assertEqual(grpo_args.seed, 9)
        self.assertEqual(grpo_args.save_every, 1)
        self.assertTrue(grpo_args.reset_resume)
        self.assertEqual(grpo_args.metrics_out, "grpo.jsonl")

    def test_pretrain_main_accepts_metrics_out(self):
        args = self._capture_main(
            train_pretrain,
            "run_pretrain",
            ["--work_dir", "/tmp/x", "--metrics_out", "metrics.jsonl", "--eval_every", "10", "--eval_blocks", "8"],
        )
        self.assertEqual(args.metrics_out, "metrics.jsonl")
        self.assertEqual(args.eval_every, 10)
        self.assertEqual(args.eval_blocks, 8)

    def test_resume_checkpoints_are_atomic_and_persist_optimizer_state(self):
        for module in (train_reasoning,):
            src = inspect.getsource(module)
            self.assertIn("checkpoints", src)
            self.assertIn("reason_resume.pt", src)
            self.assertIn("os.replace", src)
            self.assertIn(".tmp", src)
            for key in ('"model"', '"optimizer"', '"scaler"', '"step"'):
                self.assertIn(key, src)
        for module in (train_dpo, train_grpo):
            src = inspect.getsource(module)
            self.assertIn("os.replace", src)
            self.assertIn(".tmp", src)
            self.assertIn('"model"', src)
            self.assertIn('"optimizer"', src)
            self.assertIn('"step"', src)
        self.assertIn("dpo_resume.pt", inspect.getsource(train_dpo))
        self.assertIn("grpo_resume.pt", inspect.getsource(train_grpo))
        self.assertIn("sft_resume.pt", inspect.getsource(train_sft))

    def test_append_metric_jsonl_creates_file_with_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "sub", "reason_metrics.jsonl")
            metrics.append_metric_jsonl(out, {"stage": "reason", "step": 10, "loss": 1.25})
            metrics.append_metric_jsonl(out, {"stage": "reason", "step": 20, "loss": 1.0, "timestamp": "fixed"})
            with open(out, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["step"], 10)
            self.assertEqual(rows[0]["stage"], "reason")
            self.assertIn("timestamp", rows[0])
            self.assertEqual(rows[1]["timestamp"], "fixed")


class TestDataDefaultsAndRepeat(unittest.TestCase):
    def test_data_pipeline_parser_and_build_datasets_defaults(self):
        parser = data_pipeline.build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.es_mb, 60)
        self.assertEqual(args.code_mb, 60)
        self.assertEqual(args.sft_per_source, 30000)
        self.assertEqual(args.oasst_max, 12000)
        self.assertEqual(args.casual_max, 6000)
        self.assertEqual(args.code_sft_max, 60000)
        self.assertTrue(args.dedup)
        self.assertFalse(parser.parse_args(["--no_dedup"]).dedup)

        params = inspect.signature(data_pipeline.build_datasets).parameters
        self.assertTrue(params["dedup"].default)
        self.assertEqual(params["es_mb"].default, 60)
        self.assertEqual(params["code_mb"].default, 60)
        self.assertEqual(params["sft_per_source"].default, 30000)
        self.assertEqual(params["oasst_max"].default, 12000)
        self.assertEqual(params["casual_max"].default, 6000)
        self.assertEqual(params["code_sft_max"].default, 60000)

    def test_build_reasoning_dataset_repeat_knobs(self):
        params = inspect.signature(reasoning.build_reasoning_dataset).parameters
        self.assertEqual(params["repeat_handcrafted"].default, 2)
        self.assertEqual(params["repeat_tasks"].default, 3)

        with tempfile.TemporaryDirectory() as tmp:
            def build(name, **kwargs):
                path = os.path.join(tmp, name)
                reasoning.build_reasoning_dataset(path, **kwargs)
                with open(path, "r", encoding="utf-8") as fh:
                    return [json.loads(line) for line in fh if line.strip()]

            # build_reasoning_dataset siempre incluye >=1 copia de los curados.
            one = build("a.jsonl", repeat_handcrafted=1, repeat_tasks=1)
            two_tasks = build("b.jsonl", repeat_handcrafted=1, repeat_tasks=2)
            two_hand = build("c.jsonl", repeat_handcrafted=2, repeat_tasks=1)

            curated = len(one) - len(TRAIN_TASKS)
            self.assertGreaterEqual(curated, 1)
            self.assertEqual(len(two_tasks) - len(one), len(TRAIN_TASKS))
            self.assertEqual(len(two_hand) - len(one), curated)
            self.assertEqual(len(two_hand), len(TRAIN_TASKS) + 2 * curated)
            # Los prompts de EVAL_TASKS nunca entran al dataset de entrenamiento.
            eval_prompts = {t.prompt for t in EVAL_TASKS}
            for row in two_hand:
                self.assertNotIn(row["user"], eval_prompts)


class TestRecipesAlignment(unittest.TestCase):
    def test_07_defaults_one_epoch(self):
        out = _run_dry(SCRIPT_07).stdout
        self.assertIn("Epocas: 1", out)
        self.assertIn("--epochs 1", out)

    def test_25_defaults_larger_wiki_and_heldout(self):
        out = _run_dry(SCRIPT_25).stdout
        self.assertIn("wiki_mb=320", out)
        self.assertIn("val_mb=4", out)
        self.assertIn("--wiki_mb 320", out)
        self.assertIn("--val_mb 4.0", out)

    def test_23_defaults_one_epoch_and_larger_data(self):
        out = _run_dry(SCRIPT_23).stdout
        self.assertIn("148,667,264", out)
        self.assertIn("--epochs 1", out)
        self.assertIn("--wiki_mb 320", out)
        self.assertIn("--val_mb 4.0", out)
        for token in (
            "millm_studio data",
            "millm_studio pretrain",
            "millm_studio sft",
            "millm_studio reason",
            "millm_studio export-gguf",
        ):
            self.assertIn(token, out)

    def test_46_250m_a100_dry_run(self):
        out = _run_dry(SCRIPT_46).stdout
        self.assertIn("246,982,016", out)
        for token in (
            "millm_studio data",
            "millm_studio pretrain",
            "millm_studio sft",
            "millm_studio reason",
            "millm_studio export-gguf",
            "--vocab_size 32000",
            "--hidden_size 1024",
            "--num_layers 19",
            "--num_heads 16",
            "--num_kv_heads 4",
            "--intermediate_size 2816",
            "--seq_len 2048",
            "--epochs 1",
            "--max_samples 50000",
            "--eval_blocks 32",
            "--metrics_out",
            "sft_metrics.jsonl",
            "reason_metrics.jsonl",
        ):
            self.assertIn(token, out)
        self.assertNotIn("colab.exe", out)

    def test_46_rejects_total_steps_smaller_than_target(self):
        proc = subprocess.run(
            [sys.executable, "-B", SCRIPT_46, "--dry_run", "--target_steps", "100", "--total_steps", "50"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("total_steps", proc.stdout + proc.stderr)

    def test_46_stage_only_runs_its_stage_in_dry_run(self):
        # En dry_run no se exige que existan los checkpoints previos.
        out = _run_dry(SCRIPT_46, "--stage", "sft").stdout
        self.assertIn("millm_studio sft", out)
        self.assertNotIn("millm_studio pretrain", out)
        self.assertNotIn("millm_studio data", out)


class TestNotebook250mAndGate(unittest.TestCase):
    def test_notebook_mode_250m_cells(self):
        nb = _load_notebook()
        cfg = "".join(_cell(nb, "sec5-config-code")["source"])
        self.assertIn('["53m", "150m", "250m", "300m", "500m", "chess_50m"]', cfg)
        self.assertIn("TARGET_STEPS_250M = 5000", cfg)
        self.assertIn('"/content/mi_llm_250m"', cfg)
        self.assertIn('"millm-es-250m-reason"', cfg)
        self.assertIn("millm_es_250m_reason_fp16.pt", cfg)

        md = "".join(_cell(nb, "sec5-mode250-md")["source"])
        self.assertIn("250m", md)
        self.assertIn("A100", md)
        self.assertIn("46_pipeline_250m_a100_es.py", md)

        stages = ["data", "pretrain", "sft", "reason", "gguf"]
        ids = ["sec5-250-data-code", "sec5-250-2-pretrain-code", "sec5-250-3-sft-code", "sec5-250-4-reason-code", "sec5-250-5-gguf-code"]
        cell_ids = [c.get("id") for c in nb["cells"]]
        positions = [cell_ids.index(cid) for cid in ids]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[-1], cell_ids.index("sec5-close-md"))
        for cid, stage in zip(ids, stages):
            cell = _cell(nb, cid)
            self.assertEqual(cell["cell_type"], "code")
            src = "".join(cell["source"])
            compile(src, cid, "exec")
            self.assertIn('if MODO == "250m":', src)
            self.assertIn("46_pipeline_250m_a100_es.py", src)
            self.assertIn(f'"--stage", "{stage}"', src)
            self.assertIn("str(TARGET_STEPS_250M)", src)
            self.assertIn("run_stage(", src)

        helpers = "".join(_cell(nb, "sec5-backup-helpers-code")["source"])
        for rel in (
            "checkpoints/reason_resume.pt",
            "checkpoints/dpo_resume.pt",
            "checkpoints/grpo_resume.pt",
            "out/*_metrics.jsonl",
        ):
            self.assertIn(rel, helpers)

        # La seccion 8 sigue siendo el final del notebook.
        self.assertEqual(nb["cells"][-2]["id"], "sec8-datos-propios-factory-md")
        self.assertEqual(nb["cells"][-1]["id"], "sec8-datos-propios-factory-code")

    def _run_eval_cell(self, rubric_rate, code_rate, skip_gate=False):
        nb = _load_notebook()
        src = "".join(_cell(nb, "sec6-eval-export-parity-code")["source"])
        if skip_gate:
            self.assertEqual(src.count("SKIP_EVAL_GATE = False"), 1)
            src = src.replace("SKIP_EVAL_GATE = False", "SKIP_EVAL_GATE = True", 1)
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            work = os.path.join(tmp, "mi_llm")
            os.makedirs(os.path.join(work, "out"))
            with open(os.path.join(work, "tokenizer.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
            ckpt = os.path.join(work, "out", "millm_test_fp16.pt")
            with open(ckpt, "wb") as fh:
                fh.write(b"ckpt")

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "eval" in cmd:
                    out_json = cmd[cmd.index("--out_json") + 1]
                    with open(out_json, "w", encoding="utf-8") as fh:
                        json.dump(
                            {"results": [{"rubric_pass_rate": rubric_rate, "code_pass_rate": code_rate}]},
                            fh,
                        )
                return mock.Mock(returncode=0)

            env = {
                "ACTIVE_WORK_DIR": work,
                "RUN_NAME": "test-run",
                "FINAL_CKPT": ckpt,
                "DRIVE_READY": False,
            }
            with mock.patch.object(subprocess, "run", side_effect=fake_run):
                exec(compile(src, "sec6-eval-export-parity-code", "exec"), env)
        return calls

    def test_notebook_gate_constants_present(self):
        nb = _load_notebook()
        src = "".join(_cell(nb, "sec6-eval-export-parity-code")["source"])
        for snippet in (
            "MIN_RUBRIC_PASS_RATE",
            "MIN_CODE_PASS_RATE",
            "SKIP_EVAL_GATE",
            "EVAL_GATE_OK",
            '"--golden"',
            '"--val_seq_len"',
        ):
            self.assertIn(snippet, src)

    def test_notebook_gate_blocks_low_quality(self):
        with self.assertRaisesRegex(RuntimeError, "Gate de evaluacion fallido"):
            self._run_eval_cell(0.2, 0.0)

    def test_notebook_gate_blocks_low_code_rate(self):
        with self.assertRaisesRegex(RuntimeError, "Gate de evaluacion fallido"):
            self._run_eval_cell(0.9, 0.1)

    def test_notebook_gate_allows_export_when_ok(self):
        calls = self._run_eval_cell(0.8, 0.4)
        self.assertEqual(len(calls), 4)
        self.assertIn("eval", calls[0])
        self.assertIn("export-safetensors", calls[1])
        self.assertIn("export-gguf", calls[2])
        self.assertTrue(calls[3][1].endswith("verify_gguf_parity.py"))
        self.assertEqual(calls[1][calls[1].index("--dtype") + 1], "f16")
        self.assertEqual(calls[2][calls[2].index("--quant") + 1], "q8_0")

    def test_notebook_gate_can_be_skipped_explicitly(self):
        calls = self._run_eval_cell(0.0, 0.0, skip_gate=True)
        self.assertEqual(len(calls), 4)

    def test_benchmark_reports_rubric_and_code_rates(self):
        items = benchmark.load_golden_prompts()
        self.assertEqual(len(items), 36)
        categories = {item["category"] for item in items}
        self.assertEqual(
            categories,
            {
                "identidad_y_chat",
                "codigo_python",
                "razonamiento_y_logica",
                "conocimiento_es",
                "seguridad_y_criterio",
            },
        )


if __name__ == "__main__":
    unittest.main()
