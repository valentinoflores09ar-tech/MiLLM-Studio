import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from millm_studio.chat_cli import (
    ChatSettings,
    ThinkingStreamFilter,
    format_conversation_prompt,
    handle_slash_command,
)
from millm_studio.grpo_tasks import EVAL_TASKS
from millm_studio.reasoning import (
    _supports_ansi,
    build_reasoning_dataset,
    format_reasoning_display,
    format_token_trace,
    reasoning_format_reward,
    split_reasoning,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestReasoningParserAndFormatting(unittest.TestCase):
    def test_split_reasoning_closed_multiple_unclosed_and_razonar(self):
        th1, ans1 = split_reasoning("<think>\nPaso 1\n</think>\nRespuesta final.")
        self.assertEqual(th1, "Paso 1")
        self.assertEqual(ans1, "Respuesta final.")

        th2, ans2 = split_reasoning("<think>A</think> hola <razonar>B</razonar> mundo")
        self.assertEqual(th2, "A\n\nB")
        self.assertEqual(ans2, "hola  mundo")

        th3, ans3 = split_reasoning("Inicio <think>razonamiento inconcluso...")
        self.assertEqual(th3, "razonamiento inconcluso...")
        self.assertEqual(ans3, "Inicio")

        th4, ans4 = split_reasoning("Solo texto sin etiquetas.")
        self.assertEqual(th4, "")
        self.assertEqual(ans4, "Solo texto sin etiquetas.")

    def test_format_reasoning_display_visible_hidden_and_ansi(self):
        shown_plain = format_reasoning_display("Paso 1", "Listo", show_thinking=True, use_ansi=False)
        self.assertIn("[ Pensamiento / Razonamiento ]", shown_plain)
        self.assertIn("  | Paso 1", shown_plain)
        self.assertTrue(shown_plain.endswith("Listo"))
        self.assertNotIn("\033[", shown_plain)

        shown_ansi = format_reasoning_display("Paso 1", "Listo", show_thinking=True, use_ansi=True)
        self.assertIn("\033[2;36m", shown_ansi)
        self.assertIn("\033[0m", shown_ansi)

        hidden = format_reasoning_display("Secreto", "Solo respuesta", show_thinking=False, use_ansi=True)
        self.assertEqual(hidden, "Solo respuesta")

    def test_supports_ansi_no_color_windows_vt_and_posix(self):
        fake_tty = types.SimpleNamespace(isatty=lambda: True)
        fake_notty = types.SimpleNamespace(isatty=lambda: False)

        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False), mock.patch.object(sys, "stdout", fake_tty):
            self.assertFalse(_supports_ansi())

        env_clean = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "WT_SESSION", "TERM_PROGRAM", "TERM")}
        with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch.object(sys, "stdout", fake_notty):
            self.assertFalse(_supports_ansi())

        # POSIX: tty + TERM != dumb
        with mock.patch.dict(os.environ, {**env_clean, "TERM": "xterm-256color"}, clear=True), \
             mock.patch.object(os, "name", "posix"), \
             mock.patch.object(sys, "stdout", fake_tty):
            self.assertTrue(_supports_ansi())

        with mock.patch.dict(os.environ, {**env_clean, "TERM": "dumb"}, clear=True), \
             mock.patch.object(os, "name", "posix"), \
             mock.patch.object(sys, "stdout", fake_tty):
            self.assertFalse(_supports_ansi())

        # Windows: modo VT ya activo -> True
        set_calls = []

        class FakeKernel32AlreadyVT:
            def GetStdHandle(self, _h):
                return 123

            def GetConsoleMode(self, _h, mode_ptr):
                mode_ptr._obj.value = 0x0007
                return 1

            def SetConsoleMode(self, _h, mode_val):
                set_calls.append(mode_val)
                return 1

        with mock.patch.dict(os.environ, env_clean, clear=True), \
             mock.patch.object(os, "name", "nt"), \
             mock.patch.object(sys, "stdout", fake_tty), \
             mock.patch.object(ctypes, "windll", types.SimpleNamespace(kernel32=FakeKernel32AlreadyVT()), create=True):
            self.assertTrue(_supports_ansi())
            self.assertEqual(set_calls, [])

        # Windows: habilita 0x0004 via SetConsoleMode -> True
        class FakeKernel32EnableVT:
            def GetStdHandle(self, _h):
                return 123

            def GetConsoleMode(self, _h, mode_ptr):
                mode_ptr._obj.value = 0x0001
                return 1

            def SetConsoleMode(self, _h, mode_val):
                set_calls.append(mode_val)
                return 1

        with mock.patch.dict(os.environ, env_clean, clear=True), \
             mock.patch.object(os, "name", "nt"), \
             mock.patch.object(sys, "stdout", fake_tty), \
             mock.patch.object(ctypes, "windll", types.SimpleNamespace(kernel32=FakeKernel32EnableVT()), create=True):
            self.assertTrue(_supports_ansi())
            self.assertEqual(set_calls, [0x0005])

        # Windows: consola clasica sin VT ni WT_SESSION/TERM_PROGRAM -> False
        class FakeKernel32Fail:
            def GetStdHandle(self, _h):
                return 123

            def GetConsoleMode(self, _h, _mode_ptr):
                return 0

            def SetConsoleMode(self, _h, _mode_val):
                return 0

        with mock.patch.dict(os.environ, env_clean, clear=True), \
             mock.patch.object(os, "name", "nt"), \
             mock.patch.object(sys, "stdout", fake_tty), \
             mock.patch.object(ctypes, "windll", types.SimpleNamespace(kernel32=FakeKernel32Fail()), create=True):
            self.assertFalse(_supports_ansi())

        # Windows: falla VT pero WT_SESSION presente + tty -> True
        with mock.patch.dict(os.environ, {**env_clean, "WT_SESSION": "wt-1"}, clear=True), \
             mock.patch.object(os, "name", "nt"), \
             mock.patch.object(sys, "stdout", fake_tty), \
             mock.patch.object(ctypes, "windll", types.SimpleNamespace(kernel32=FakeKernel32Fail()), create=True):
            self.assertTrue(_supports_ansi())

    def test_thinking_stream_filter_use_ansi_explicit_and_auto(self):
        flt_plain = ThinkingStreamFilter(show_thinking=True, use_ansi=False)
        out_plain = flt_plain.feed("<think>Paso 1</think>Respuesta") + flt_plain.finish()
        self.assertIn("[ Pensamiento / Razonamiento ]", out_plain)
        self.assertNotIn("\033[", out_plain)

        flt_plain_unclosed = ThinkingStreamFilter(show_thinking=True, use_ansi=False)
        out_plain_unclosed = flt_plain_unclosed.feed("<think>Inconcluso") + flt_plain_unclosed.finish()
        self.assertIn("[ Fin del razonamiento ]", out_plain_unclosed)
        self.assertNotIn("\033[", out_plain_unclosed)

        flt_ansi = ThinkingStreamFilter(show_thinking=True, use_ansi=True)
        out_ansi = flt_ansi.feed("<think>Paso 1</think>Respuesta") + flt_ansi.finish()
        self.assertIn("\033[2;36m", out_ansi)
        self.assertIn("\033[0m", out_ansi)

        with mock.patch("millm_studio.reasoning._supports_ansi", return_value=False):
            auto_plain = format_reasoning_display("Paso", "Resp", show_thinking=True, use_ansi=None)
            self.assertNotIn("\033[", auto_plain)
        with mock.patch("millm_studio.chat_cli._supports_ansi", return_value=False):
            flt_auto = ThinkingStreamFilter(show_thinking=True)
            self.assertFalse(flt_auto.use_ansi)
            self.assertNotIn("\033[", flt_auto.feed("<think>Paso</think>Ok") + flt_auto.finish())

    def test_format_token_trace_and_truncation(self):
        trace = [
            {"token": "def", "prob": 0.92, "top_k": [("def", 0.92), ("class", 0.05), ("import", 0.01)]},
            {"token": "\n", "prob": 0.75, "top_k": [("\n", 0.75), (" ", 0.20), (":", 0.05)]},
            {"token": "return", "prob": 0.80, "top_k": [("return", 0.80), ("print", 0.10), ("pass", 0.10)]},
        ]
        rendered = format_token_trace(trace, max_steps=2)
        self.assertIn("#01 elegido='def' [ 92.0%]", rendered)
        self.assertIn("top-3:", rendered)
        self.assertIn("1 pasos adicionales omitidos; total 3 tokens", rendered)

    def test_reasoning_format_reward(self):
        self.assertEqual(reasoning_format_reward("<think>analisis</think>\nrespuesta"), 0.15)
        self.assertEqual(reasoning_format_reward("<think>sin cierre"), 0.05)
        self.assertEqual(reasoning_format_reward("<think>   </think>\nrespuesta"), 0.0)
        self.assertEqual(reasoning_format_reward("respuesta normal"), 0.0)

    def test_build_reasoning_dataset_no_eval_leakage(self):
        eval_names = {t.name for t in EVAL_TASKS}
        eval_prompts = {t.prompt for t in EVAL_TASKS}
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "nested", "sft_reasoning.jsonl")
            count = build_reasoning_dataset(out_path, repeat_handcrafted=2)
            self.assertGreater(count, 100)
            self.assertTrue(os.path.isfile(out_path))
            with open(out_path, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(len(rows), count)
            for row in rows:
                self.assertNotIn(row["user"], eval_prompts)
                for ename in eval_names:
                    self.assertNotIn(ename, row["user"])
                th, ans = split_reasoning(row["assistant"])
                self.assertTrue(th)
                self.assertTrue(ans)


class TestReasoningChatAndCLI(unittest.TestCase):
    def test_chat_prompt_and_slash_commands_pensar_debug(self):
        history = [("¿2+2?", "<think>\n2+2 son 4.\n</think>\nEs 4.")]
        prompt_normal = format_conversation_prompt(history, "Ahora 3+3", max_turns=1, force_think=False)
        self.assertNotIn("<think>", prompt_normal)
        self.assertIn("<|assistant|>\nEs 4.\n<|end|>", prompt_normal)
        self.assertTrue(prompt_normal.endswith("<|user|>\nAhora 3+3\n<|assistant|>\n"))

        prompt_forced = format_conversation_prompt(history, "Ahora 3+3", max_turns=1, force_think=True)
        self.assertTrue(prompt_forced.endswith("<|user|>\nAhora 3+3\n<|assistant|>\n<think>\n"))

        settings = ChatSettings()
        stats = {"turns": 0.0, "total_tokens": 0.0, "total_sec": 0.0}
        cont, msg_off = handle_slash_command("/pensar off", settings, history, stats)
        self.assertTrue(cont)
        self.assertFalse(settings.show_thinking)
        self.assertIn("OCULTO", msg_off)

        cont, msg_force = handle_slash_command("/pensar forzar", settings, history, stats)
        self.assertTrue(cont)
        self.assertTrue(settings.show_thinking)
        self.assertTrue(settings.force_think)
        self.assertIn("forzado", msg_force.lower())

        cont, _ = handle_slash_command("/pensar normal", settings, history, stats)
        self.assertTrue(cont)
        self.assertFalse(settings.force_think)

        cont, msg_dbg = handle_slash_command("/debug on", settings, history, stats)
        self.assertTrue(cont)
        self.assertTrue(settings.debug_tokens)
        self.assertIn("ACTIVADO", msg_dbg)

        cont, msg_help = handle_slash_command("/ayuda", settings, history, stats)
        self.assertTrue(cont)
        self.assertIn("/pensar", msg_help)
        self.assertIn("/debug", msg_help)

    def test_cli_reason_help_exits_cleanly(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, "-m", "millm_studio", "reason", "--help"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--think_weight", proc.stdout)


@unittest.skipUnless(HAS_TORCH, "PyTorch no instalado localmente (corre en Colab)")
class TestModelTraceHook(unittest.TestCase):
    def test_generate_trace_out_records_top_k(self):
        import torch
        from millm_studio.model import MiLLM, MiLLMConfig

        cfg = MiLLMConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            max_position_embeddings=16,
        )
        m = MiLLM(cfg).eval()
        trace = []
        inp = torch.tensor([[1, 5, 9]], dtype=torch.long)
        out = m.generate(inp, max_new_tokens=3, temperature=0.8, top_p=0.9, trace_top_k=3, trace_out=trace)
        self.assertGreaterEqual(out.shape[1], 4)
        self.assertEqual(len(trace), out.shape[1] - inp.shape[1])
        self.assertEqual(len(trace[0]["top_k"]), 3)


if __name__ == "__main__":
    unittest.main()
