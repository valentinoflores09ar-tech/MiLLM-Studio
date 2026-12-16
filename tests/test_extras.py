import ast
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from millm_studio import benchmark, tui_dashboard
from millm_studio.benchmark import (
    DEFAULT_EVAL_PROMPTS,
    distinct_ngram_ratio,
    format_comparison_markdown,
    main as benchmark_main,
    repetition_penalty_health,
    run_benchmark,
)
from millm_studio.tui_dashboard import (
    SPARK_CHARS,
    main as tui_main,
    parse_training_line,
    render_dashboard,
    render_sparkline,
)


STDLIB_ONLY_MODULES = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else set()


def _top_level_imported_roots(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                roots.add(f".{node.module or ''}")
            elif node.module:
                roots.add(node.module.split(".")[0])
    return roots


class TestStdlibTopLevelImports(unittest.TestCase):
    def test_top_level_imports_are_stdlib_only(self):
        for mod in (benchmark, tui_dashboard):
            with self.subTest(module=mod.__name__):
                roots = _top_level_imported_roots(mod.__file__)
                self.assertNotIn("torch", roots)
                for root in roots:
                    self.assertFalse(root.startswith("."), f"Relative top-level import found: {root}")
                    if STDLIB_ONLY_MODULES:
                        self.assertIn(root, STDLIB_ONLY_MODULES, f"Non-stdlib import: {root}")


class TestBenchmarkMetricsAndMarkdown(unittest.TestCase):
    def test_distinct_ngram_ratio_and_health_repetitive(self):
        rep = "hola hola hola hola hola"
        d2 = distinct_ngram_ratio(rep, n=2)
        self.assertLess(d2, 0.3)
        health = repetition_penalty_health(rep)
        self.assertEqual(health["word_count"], 5)
        self.assertLess(health["distinct_2"], 0.3)
        self.assertEqual(health["max_consecutive_repeat"], 5)

    def test_distinct_ngram_ratio_and_health_varied_spanish(self):
        varied = (
            "Python permite escribir funciones claras para resolver problemas cotidianos "
            "mediante estructuras simples, legibles y fáciles de mantener."
        )
        d2 = distinct_ngram_ratio(varied, n=2)
        self.assertGreater(d2, 0.8)
        health = repetition_penalty_health(varied)
        self.assertGreater(health["distinct_2"], 0.8)
        self.assertEqual(health["max_consecutive_repeat"], 1)
        self.assertGreater(health["word_count"], 10)

    def test_distinct_ngram_edge_cases(self):
        self.assertEqual(distinct_ngram_ratio("", n=2), 0.0)
        self.assertEqual(distinct_ngram_ratio("   \n\t ", n=2), 0.0)
        self.assertEqual(distinct_ngram_ratio("hola", n=2), 1.0)
        self.assertEqual(distinct_ngram_ratio("hola mundo", n=3), 1.0)
        self.assertEqual(
            repetition_penalty_health(""),
            {"word_count": 0, "distinct_2": 0.0, "max_consecutive_repeat": 0},
        )
        with self.assertRaises(ValueError):
            distinct_ngram_ratio("hola", n=0)

    def test_default_eval_prompts(self):
        self.assertEqual(len(DEFAULT_EVAL_PROMPTS), 8)
        self.assertIn("Hola, ¿quién sos?", DEFAULT_EVAL_PROMPTS)
        self.assertIn("Explicá qué es una variable en Python.", DEFAULT_EVAL_PROMPTS)
        self.assertIn("Escribí una función sumar(a, b) en Python.", DEFAULT_EVAL_PROMPTS)
        for p in DEFAULT_EVAL_PROMPTS:
            self.assertIsInstance(p, str)
            self.assertTrue(p.strip())

    def test_format_comparison_markdown_and_escaped_pipes(self):
        rows = [
            {
                "name": "sft|v2",
                "avg_tok_s": 42.34,
                "distinct_2": 0.9125,
                "max_repeat": 1,
                "sample": "def f(a, b):\n    return a | b",
            },
            {
                "name": "pretrain_v1",
                "avg_tok_s": 38.0,
                "distinct_2": 0.45,
                "max_repeat": 4,
                "sample": "hola hola hola",
            },
        ]
        md = format_comparison_markdown(rows)
        lines = md.splitlines()
        self.assertGreaterEqual(len(lines), 4)
        self.assertIn("---", lines[1])
        self.assertIn("sft\\|v2", md)
        self.assertIn("return a \\| b", md)
        self.assertNotIn("\n    return", md)
        self.assertIn("42.3", md)
        self.assertIn("0.912", md)
        self.assertIn("pretrain_v1", md)

        empty_md = format_comparison_markdown([])
        self.assertIn("| Checkpoint |", empty_md)

    def test_run_benchmark_lazy_colab_mock_and_cli(self):
        class FakeColabBackend:
            def __init__(self, session: str, remote_dir: str = "/content/mi_llm", ckpt_name: str = "auto"):
                self.ckpt_name = ckpt_name

            def reply(self, prompt: str, settings):
                if "pretrain" in self.ckpt_name:
                    return "hola hola hola hola hola", 10, 0.5
                return "Soy MiLLM-ES | listo para ayudar con Python.", 12, 0.25

        with tempfile.TemporaryDirectory() as tmp:
            out_md = os.path.join(tmp, "reports", "bench.md")
            with patch("millm_studio.chat_cli.ColabChatBackend", FakeColabBackend):
                results = run_benchmark(
                    model_dir=tmp,
                    ckpts=["millm_pretrain_fp16.pt", "millm_sft_fp16.pt"],
                    mode="colab",
                    out_md=out_md,
                    prompts=["Hola, ¿quién sos?", "Explicá qué es una variable en Python."],
                )
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["name"], "millm_pretrain_fp16.pt")
            self.assertEqual(results[0]["max_repeat"], 5)
            self.assertLess(results[0]["distinct_2"], 0.3)
            self.assertEqual(results[1]["name"], "millm_sft_fp16.pt")
            self.assertGreater(results[1]["distinct_2"], 0.8)
            self.assertTrue(os.path.isfile(out_md))
            with open(out_md, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Soy MiLLM-ES \\| listo para ayudar con Python.", content)

            buf = io.StringIO()
            with patch("millm_studio.chat_cli.ColabChatBackend", FakeColabBackend), redirect_stdout(buf):
                rc = benchmark_main(
                    [
                        "--mode",
                        "colab",
                        "--ckpts",
                        "millm_sft_fp16.pt",
                        "--prompts",
                        "Hola, ¿quién sos?",
                        "--extra-kernel-arg",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("millm_sft_fp16.pt", buf.getvalue())


class TestTUIDashboard(unittest.TestCase):
    def test_parse_training_line_v2_and_v1_and_noise(self):
        v2_line = (
            "Step [300/2500] (total 5000) | loss: 5.6045 | lr_scale: 1.000 | "
            "tok/s: 23387 | seen: 9.83M tok | ETA_block: 50.8min"
        )
        parsed_v2 = parse_training_line(v2_line)
        self.assertEqual(
            parsed_v2,
            {
                "step": 300,
                "target": 2500,
                "total": 5000,
                "loss": 5.6045,
                "tok_s": 23387.0,
                "seen_m": 9.83,
                "eta_min": 50.8,
            },
        )

        v1_line = (
            "Step [1200/2500] (total 5000) | loss: 3.4120 | lr: 0.000600 | "
            "tok/s: 21450 | seen: 39.32M tok | ETA_block: 21.5min"
        )
        parsed_v1 = parse_training_line(v1_line)
        self.assertEqual(
            parsed_v1,
            {
                "step": 1200,
                "target": 2500,
                "total": 5000,
                "loss": 3.412,
                "tok_s": 21450.0,
                "seen_m": 39.32,
                "eta_min": 21.5,
            },
        )

        v1_compact = "Step [500/2500] | loss: 4.2500 | lr: 0.000450 | tok/s: 19800 | ETA: 35.0min"
        parsed_compact = parse_training_line(v1_compact)
        self.assertEqual(
            parsed_compact,
            {
                "step": 500,
                "target": 2500,
                "total": 2500,
                "loss": 4.25,
                "tok_s": 19800.0,
                "seen_m": 0.0,
                "eta_min": 35.0,
            },
        )

        for noise in (
            "",
            "   ",
            ">>> Reanudado desde paso 300",
            "Descargando dataset de entrenamiento...",
            "GRPO Step [5/100] | mean_reward: 0.850 | max_reward: 1.000",
            "Step [10/100] | loss: nan | tok/s: 1000",
            "Step [abc/def] | loss: 1.0 | lr: 0.1",
        ):
            with self.subTest(noise=noise):
                self.assertIsNone(parse_training_line(noise))

    def test_render_sparkline(self):
        self.assertEqual(render_sparkline([]), "")
        self.assertEqual(render_sparkline([1.0, 2.0], width=0), "")

        flat = render_sparkline([3.5, 3.5, 3.5], width=10)
        self.assertEqual(len(flat), 3)
        self.assertTrue(all(ord(c) < 128 for c in flat))

        ramp = render_sparkline([1.0, 5.0, 10.0], width=40)
        self.assertEqual(len(ramp), 3)
        self.assertEqual(ramp[0], SPARK_CHARS[0])
        self.assertEqual(ramp[-1], SPARK_CHARS[-1])
        self.assertTrue(all(c in SPARK_CHARS for c in ramp))

        downsampled = render_sparkline([float(x) for x in range(120)], width=25)
        self.assertEqual(len(downsampled), 25)
        self.assertTrue(all(ord(c) < 128 and c in SPARK_CHARS for c in downsampled))

    def test_render_dashboard_empty_and_populated(self):
        empty_ui = render_dashboard([], title="MiLLM-ES Test")
        self.assertIn("MiLLM-ES Test", empty_ui)
        self.assertIn("Esperando registros...", empty_ui)

        records = [
            {
                "step": 300,
                "target": 2500,
                "total": 5000,
                "loss": 5.6045,
                "tok_s": 23387.0,
                "seen_m": 9.83,
                "eta_min": 50.8,
            },
            {
                "step": 1250,
                "target": 2500,
                "total": 5000,
                "loss": 3.1250,
                "tok_s": 24100.0,
                "seen_m": 40.96,
                "eta_min": 24.5,
            },
            {
                "step": 1500,
                "target": 2500,
                "total": 5000,
                "loss": 3.4500,
                "tok_s": 24000.0,
                "seen_m": 49.15,
                "eta_min": 19.2,
            },
        ]
        ui = render_dashboard(records, title="MiLLM-ES v2")
        self.assertIn("MiLLM-ES v2", ui)
        self.assertIn("60.0%", ui)
        self.assertIn("[", ui)
        self.assertIn("#", ui)
        self.assertIn("1500/2500", ui)
        self.assertIn("total 5000", ui)
        self.assertIn("3.4500", ui)
        self.assertIn("3.1250", ui)
        self.assertIn("24000 tok/s", ui)
        self.assertIn("49.15M", ui)
        self.assertIn("19.2", ui)
        expected_spark = render_sparkline([5.6045, 3.1250, 3.4500], width=40)
        self.assertIn(expected_spark, ui)

    def test_tui_cli_with_log_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "train.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(">>> Iniciando entrenamiento\n")
                f.write(
                    "Step [300/2500] (total 5000) | loss: 5.6045 | lr_scale: 1.000 | "
                    "tok/s: 23387 | seen: 9.83M tok | ETA_block: 50.8min\n"
                )
                f.write(
                    "Step [600/2500] (total 5000) | loss: 4.8000 | lr: 0.000500 | "
                    "tok/s: 24010 | seen: 19.66M tok | ETA_block: 42.0min\n"
                )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = tui_main(["--log", log_path, "--title", "Monitor Prueba", "-f", "kernel.json"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Monitor Prueba", out)
            self.assertIn("600/2500", out)
            self.assertIn("4.8000", out)


if __name__ == "__main__":
    unittest.main()
