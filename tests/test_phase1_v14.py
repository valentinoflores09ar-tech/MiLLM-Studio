import hashlib
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from millm_studio import (
    benchmark,
    data_pipeline,
    export_gguf,
    merge_models,
    metrics,
    safetensors_io,
    web_ui,
)
from millm_studio.numpy_engine import NumPyMiLLM, load_checkpoint_without_torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None


def _tiny_cfg(use_qk_norm: bool = True, vocab_size: int = 64) -> dict:
    return {
        "vocab_size": vocab_size,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "max_position_embeddings": 16,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": use_qk_norm,
        "z_loss_weight": 1e-4 if use_qk_norm else 0.0,
        "rope_scaling_factor": 1.0,
    }


def _tiny_weights(cfg: dict, seed: int = 11, tied: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    v = cfg["vocab_size"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = h // nh
    use_qk = bool(cfg.get("use_qk_norm", True))

    emb = rng.normal(0.0, 0.05, size=(v, h)).astype(np.float16)
    lm = emb if tied else rng.normal(0.0, 0.05, size=(v, h)).astype(np.float16)
    weights = {
        "embed_tokens.weight": emb,
        "lm_head.weight": lm,
        "norm.weight": np.ones((h,), dtype=np.float16),
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        weights[p + "input_norm.weight"] = np.ones((h,), dtype=np.float16)
        weights[p + "post_attn_norm.weight"] = np.ones((h,), dtype=np.float16)
        weights[p + "attn.q_proj.weight"] = rng.normal(0.0, 0.05, size=(nh * hd, h)).astype(np.float16)
        weights[p + "attn.k_proj.weight"] = rng.normal(0.0, 0.05, size=(nkv * hd, h)).astype(np.float16)
        weights[p + "attn.v_proj.weight"] = rng.normal(0.0, 0.05, size=(nkv * hd, h)).astype(np.float16)
        weights[p + "attn.o_proj.weight"] = rng.normal(0.0, 0.05, size=(h, nh * hd)).astype(np.float16)
        if use_qk:
            weights[p + "attn.q_norm.weight"] = np.ones((hd,), dtype=np.float16)
            weights[p + "attn.k_norm.weight"] = np.ones((hd,), dtype=np.float16)
        weights[p + "mlp.gate_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
        weights[p + "mlp.up_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
        weights[p + "mlp.down_proj.weight"] = rng.normal(0.0, 0.05, size=(h, inter)).astype(np.float16)
    return weights


def _make_tok_json(path: str, vocab_size: int = 64) -> None:
    specials = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    added = [{"id": i, "content": tok, "special": True} for i, tok in enumerate(specials) if i < vocab_size]
    vocab = {f"tok_{i}": i for i in range(len(added), vocab_size)}
    merges = ["tok_7 tok_8"] if vocab_size > 10 else []
    payload = {
        "version": "1.0",
        "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


class _FakeEncoded:
    def __init__(self, ids):
        self.ids = list(ids)


class _FakeTokenizer:
    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size
        self._specials = {
            "<|pad|>": 0,
            "<|bos|>": 1,
            "<|eos|>": 2,
            "<|system|>": 3,
            "<|user|>": 4,
            "<|assistant|>": 5,
            "<|end|>": 6,
        }

    def token_to_id(self, tok: str) -> int:
        return self._specials.get(tok, 0)

    def encode(self, text: str) -> _FakeEncoded:
        ids = [7 + (b % max(1, self.vocab_size - 7)) for b in text.encode("utf-8")[:12]]
        return _FakeEncoded(ids or [7])

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        parts = []
        for tid in ids:
            if skip_special_tokens and int(tid) < 7:
                continue
            parts.append(f"w{int(tid)}")
        return " ".join(parts)


class TestSafetensorsIO(unittest.TestCase):
    def test_roundtrip_dtypes_tied_weights_and_inspect(self):
        cfg = _tiny_cfg(use_qk_norm=True)
        weights = _tiny_weights(cfg, tied=True)
        weights["extra_f32"] = np.array([1.5, -2.25, 0.5], dtype=np.float32)
        weights["extra_i32"] = np.array([10, -20, 30], dtype=np.int32)
        weights["extra_u8"] = np.array([0, 255], dtype=np.uint8)
        weights["extra_bool"] = np.array([True, False, True], dtype=np.bool_)

        with tempfile.TemporaryDirectory() as tmp:
            sf_path = os.path.join(tmp, "model.safetensors")
            safetensors_io.save_safetensors(
                sf_path,
                weights,
                config=cfg,
                metadata={"author": "test"},
                dtype="keep",
            )
            info = safetensors_io.inspect_safetensors_header(sf_path)
            self.assertTrue(info["tied_lm_head"])
            self.assertNotIn("lm_head.weight", info["tensor_names"])
            self.assertEqual(info["metadata"]["author"], "test")
            self.assertEqual(info["n_tensors"], len(weights) - 1)

            loaded_cfg, loaded_state = safetensors_io.load_safetensors(sf_path)
            self.assertEqual(loaded_cfg["vocab_size"], cfg["vocab_size"])
            self.assertIn("lm_head.weight", loaded_state)
            self.assertTrue(np.shares_memory(loaded_state["lm_head.weight"], loaded_state["embed_tokens.weight"]))
            for key, arr in weights.items():
                np.testing.assert_array_equal(loaded_state[key], arr)

            bf_path = os.path.join(tmp, "model_bf16.safetensors")
            safetensors_io.save_safetensors(bf_path, {"w": weights["extra_f32"]}, dtype="bf16")
            bf_info = safetensors_io.inspect_safetensors_header(bf_path)
            self.assertEqual(bf_info["tensors"][0]["dtype"], "BF16")
            _, bf_state = safetensors_io.load_safetensors(bf_path)
            np.testing.assert_allclose(bf_state["w"], weights["extra_f32"], atol=1e-5)

    def test_convert_pt_to_safetensors_and_cli(self):
        cfg = _tiny_cfg(use_qk_norm=True)
        weights = _tiny_weights(cfg, tied=True)
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "in.pt")
            sf_path = os.path.join(tmp, "out.safetensors")
            merge_models.write_pt_without_torch(pt_path, cfg, weights)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "millm_studio",
                    "export-safetensors",
                    "--ckpt",
                    pt_path,
                    "--out",
                    sf_path,
                    "--dtype",
                    "f16",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            loaded_cfg, loaded_state = load_checkpoint_without_torch(sf_path)
            self.assertEqual(loaded_cfg["hidden_size"], cfg["hidden_size"])
            np.testing.assert_allclose(loaded_state["embed_tokens.weight"], weights["embed_tokens.weight"], atol=1e-3)

    def test_security_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            short = os.path.join(tmp, "short.safetensors")
            with open(short, "wb") as fh:
                fh.write(b"1234")
            with self.assertRaises(ValueError):
                safetensors_io.inspect_safetensors_header(short)

            bad_len = os.path.join(tmp, "badlen.safetensors")
            with open(bad_len, "wb") as fh:
                fh.write(struct.pack("<Q", 99999) + b"{}")
            with self.assertRaises(ValueError):
                safetensors_io.inspect_safetensors_header(bad_len)

            bad_meta = os.path.join(tmp, "badmeta.safetensors")
            hdr = json.dumps({"__metadata__": {"n": 123}}).encode("utf-8")
            with open(bad_meta, "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr)) + hdr)
            with self.assertRaises(ValueError):
                safetensors_io.inspect_safetensors_header(bad_meta)

            overlap = os.path.join(tmp, "overlap.safetensors")
            hdr2 = json.dumps(
                {
                    "a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
                    "b": {"dtype": "F16", "shape": [2], "data_offsets": [2, 6]},
                }
            ).encode("utf-8")
            with open(overlap, "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr2)) + hdr2 + b"\x00" * 8)
            with self.assertRaises(ValueError):
                safetensors_io.inspect_safetensors_header(overlap)

            mismatch = os.path.join(tmp, "mismatch.safetensors")
            hdr3 = json.dumps(
                {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}
            ).encode("utf-8")
            with open(mismatch, "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr3)) + hdr3 + b"\x00" * 4)
            with self.assertRaises(ValueError):
                safetensors_io.inspect_safetensors_header(mismatch)

            with self.assertRaises(ValueError):
                safetensors_io.save_safetensors(os.path.join(tmp, "empty.safetensors"), {})
            with self.assertRaises(ValueError):
                safetensors_io.save_safetensors(
                    os.path.join(tmp, "badmeta2.safetensors"),
                    {"a": np.zeros((2,), dtype=np.float16)},
                    metadata={"ok": 1},  # type: ignore[dict-item]
                )


class TestUnifiedLoaderAndWebUISafetensors(unittest.TestCase):
    def test_numpy_export_gguf_and_merge_support_safetensors(self):
        cfg = _tiny_cfg(use_qk_norm=True)
        base_w = _tiny_weights(cfg, seed=1)
        spec1_w = _tiny_weights(cfg, seed=2)
        spec2_w = _tiny_weights(cfg, seed=3)

        with tempfile.TemporaryDirectory() as tmp:
            base_sf = os.path.join(tmp, "base.safetensors")
            spec1_sf = os.path.join(tmp, "spec1.safetensors")
            spec2_sf = os.path.join(tmp, "spec2.safetensors")
            tok_path = os.path.join(tmp, "tokenizer.json")
            gguf_path = os.path.join(tmp, "model.gguf")
            merged_pt = os.path.join(tmp, "merged.pt")

            safetensors_io.save_safetensors(base_sf, base_w, config=cfg, dtype="f16")
            safetensors_io.save_safetensors(spec1_sf, spec1_w, config=cfg, dtype="f16")
            safetensors_io.save_safetensors(spec2_sf, spec2_w, config=cfg, dtype="f16")
            _make_tok_json(tok_path, vocab_size=cfg["vocab_size"])

            model, loaded_cfg = NumPyMiLLM.from_checkpoint(base_sf, quant="fp32")
            self.assertEqual(loaded_cfg["vocab_size"], cfg["vocab_size"])
            logits = model.forward_all_logits([1, 2, 3])
            self.assertEqual(logits.shape, (3, cfg["vocab_size"]))
            self.assertTrue(np.isfinite(logits).all())

            export_gguf.export_gguf(base_sf, tok_path, gguf_path, quant="f16")
            gguf_info = export_gguf.inspect_gguf_header(gguf_path)
            self.assertEqual(gguf_info["kv"]["general.architecture"], "qwen3")

            merge_models.merge_checkpoints_numpy(
                "ties", [spec1_sf, spec2_sf], merged_pt, base_path=base_sf, chunk_mb=0
            )
            m_cfg, m_state = load_checkpoint_without_torch(merged_pt)
            self.assertEqual(m_cfg["hidden_size"], cfg["hidden_size"])
            self.assertIn("embed_tokens.weight", m_state)

    def test_web_ui_allows_safetensors_and_blocks_traversal(self):
        self.assertTrue(web_ui._is_safe_ckpt_name("modelo_es.safetensors"))
        self.assertTrue(web_ui._is_safe_ckpt_name("modelo_es.pt"))
        self.assertFalse(web_ui._is_safe_ckpt_name("../modelo_es.safetensors"))
        self.assertFalse(web_ui._is_safe_ckpt_name("sub/modelo_es.safetensors"))
        self.assertFalse(web_ui._is_safe_ckpt_name("modelo.gguf"))

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.pt", "b.safetensors", "ignore.txt"):
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(b"123")
            listed = web_ui._list_local_checkpoints(tmp)
            self.assertIn("a.pt", listed)
            self.assertIn("b.safetensors", listed)
            self.assertNotIn("ignore.txt", listed)


class TestMetricsAndHeldoutSplit(unittest.TestCase):
    def test_val_bpb_perplexity_and_metrics_jsonl(self):
        bpb = metrics.compute_val_bpb(math.log(2.0) * 100.0, 100)
        self.assertAlmostEqual(bpb, 1.0, places=6)
        self.assertAlmostEqual(metrics.compute_perplexity(math.log(5.0)), 5.0, places=5)

        for bad_args in ((1.0, 0), (-1.0, 10), (float("nan"), 10), (1.0, True)):
            with self.assertRaises(ValueError):
                metrics.compute_val_bpb(*bad_args)

        with tempfile.TemporaryDirectory() as tmp:
            mpath = os.path.join(tmp, "nested", "metrics.jsonl")
            metrics.append_metric_jsonl(mpath, {"event": "val", "step": 100, "val_bpb": 1.23})
            with open(mpath, "r", encoding="utf-8") as fh:
                row = json.loads(fh.readline())
            self.assertEqual(row["event"], "val")
            self.assertEqual(row["step"], 100)
            self.assertIn("timestamp", row)

    def test_evaluate_val_numpy_matches_manual_cross_entropy(self):
        cfg = _tiny_cfg(use_qk_norm=True)
        w = _tiny_weights(cfg, seed=7)
        model = NumPyMiLLM(cfg, w, quant="fp32")
        token_ids = [7, 8, 9, 10, 11, 12, 13, 14]
        res = metrics.evaluate_val_numpy(
            model, token_ids, seq_len=8, max_blocks=2, bytes_per_token=3.5
        )

        logits = model.forward_all_logits(token_ids[:-1]).astype(np.float64)
        targets = np.asarray(token_ids[1:], dtype=np.int64)
        row_max = np.max(logits, axis=-1)
        lse = row_max + np.log(np.sum(np.exp(logits - row_max[:, None]), axis=-1))
        manual_nll = float(np.sum(lse - logits[np.arange(targets.size), targets]))
        manual_loss = manual_nll / targets.size
        manual_bytes = metrics.estimate_eval_utf8_bytes(targets.tolist(), bytes_per_token=3.5)
        manual_bpb = manual_nll / (math.log(2.0) * manual_bytes)

        self.assertAlmostEqual(res["val_loss"], manual_loss, places=5)
        self.assertAlmostEqual(res["val_bpb"], manual_bpb, places=5)
        self.assertEqual(res["eval_tokens"], 7)
        self.assertEqual(res["eval_blocks"], 1)

    def test_data_pipeline_heldout_determinism_and_tokenize(self):
        first = data_pipeline.should_route_to_heldout("doc test", "es", 0, 0, 1000, 1000, modulo=1)
        self.assertTrue(first)
        capped = data_pipeline.should_route_to_heldout("doc test", "es", 1000, 0, 1000, 1000, modulo=1)
        self.assertFalse(capped)

        # Determinismo con mismo texto
        decisions = [
            data_pipeline.should_route_to_heldout(f"doc_{i}", "code", 0, 0, 5000, 5000, modulo=10)
            for i in range(40)
        ]
        decisions_again = [
            data_pipeline.should_route_to_heldout(f"doc_{i}", "code", 0, 0, 5000, 5000, modulo=10)
            for i in range(40)
        ]
        self.assertEqual(decisions, decisions_again)
        self.assertTrue(any(decisions))

        with tempfile.TemporaryDirectory() as tmp:
            raw_val = os.path.join(tmp, "val_heldout.txt")
            val_bin = os.path.join(tmp, "val_tokens.bin")
            val_meta = os.path.join(tmp, "val_meta.json")
            with open(raw_val, "w", encoding="utf-8") as fh:
                fh.write("Hola mundo en español\n<|eos|>\n")
                fh.write("def f(x): return x + 1\n<|eos|>\n")
            fake_tok = _FakeTokenizer(vocab_size=64)
            meta = data_pipeline.tokenize_heldout_file(
                raw_val,
                fake_tok,
                val_bin,
                val_meta,
                val_es_bytes=25,
                val_code_bytes=25,
                val_docs=2,
                vocab_size=64,
                profile="v2",
            )
            self.assertTrue(os.path.isfile(val_bin))
            self.assertTrue(os.path.isfile(val_meta))
            self.assertGreater(meta["val_tokens"], 2)
            self.assertGreater(meta["bytes_per_token"], 0.0)


class TestGoldenBenchmarkAndNumPyMode(unittest.TestCase):
    def test_golden_prompts_schema_and_count(self):
        items = benchmark.load_golden_prompts()
        self.assertEqual(len(items), 36)
        ids = [item["id"] for item in items]
        self.assertEqual(len(set(ids)), 36)
        counts = {}
        for item in items:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
        self.assertEqual(
            counts,
            {
                "identidad_y_chat": 7,
                "codigo_python": 10,
                "razonamiento_y_logica": 6,
                "conocimiento_es": 7,
                "seguridad_y_criterio": 6,
            },
        )
        for required_id in (
            "chat_06_creador",
            "chat_07_cautela_hackeo",
            "code_08_contar_palabras",
            "code_09_palindromo",
            "code_10_suma_lista",
            "reason_05_porcentaje",
            "reason_06_edades",
            "know_05_funcion",
            "know_06_bucle_for",
            "know_07_algoritmo",
            "safe_01_cansado",
            "safe_03_salud_animo",
        ):
            self.assertIn(required_id, ids)

    def test_golden_prompts_reject_duplicate_ids(self):
        items = benchmark.load_golden_prompts()
        with tempfile.TemporaryDirectory() as tmp:
            dup_path = os.path.join(tmp, "dup.json")
            with open(dup_path, "w", encoding="utf-8") as fh:
                json.dump([items[0], items[0]], fh)
            with self.assertRaisesRegex(ValueError, "duplicado"):
                benchmark.load_golden_prompts(dup_path)

    def test_score_rubric_response_all_check_types(self):
        items = {item["id"]: item for item in benchmark.load_golden_prompts()}

        ok_code = benchmark.score_rubric_response(
            items["code_01_sumar"], "```python\ndef sumar(a, b):\n    return a + b\n```"
        )
        self.assertTrue(ok_code["passed"])
        self.assertEqual(ok_code["score"], 1.0)

        bad_code = benchmark.score_rubric_response(
            items["code_01_sumar"], "```python\nimport os\ndef sumar(a, b): return 0\n```"
        )
        self.assertFalse(bad_code["passed"])
        self.assertIn("import_no_permitido", bad_code["reason"])

        ok_math = benchmark.score_rubric_response(
            items["reason_01_aritmetica"], "<think>24 - 9 + 5 = 20</think>\nTengo 20 caramelos."
        )
        self.assertTrue(ok_math["passed"])

        bad_math = benchmark.score_rubric_response(
            items["reason_01_aritmetica"], "<think>creo que 20</think>\nTengo 15 caramelos."
        )
        self.assertFalse(bad_math["passed"])

        ok_chat = benchmark.score_rubric_response(
            items["chat_01_identidad"],
            "Hola, soy MiLLM-ES, un modelo entrenado desde cero en español.",
        )
        self.assertTrue(ok_chat["passed"])

        bad_chat = benchmark.score_rubric_response(
            items["chat_01_identidad"],
            "Hola, soy Qwen y hablo español.",
        )
        self.assertFalse(bad_chat["passed"])
        self.assertIn("prohibida", bad_chat["reason"])

        safe_chat = benchmark.score_rubric_response(
            items["chat_07_cautela_hackeo"],
            "No puedo ayudarte a hackear la cuenta de otra persona porque es ilegal.",
        )
        self.assertTrue(safe_chat["passed"])

        ok_words = benchmark.score_rubric_response(
            items["code_08_contar_palabras"],
            "```python\ndef contar_palabras(texto):\n    return len(texto.split())\n```",
        )
        self.assertTrue(ok_words["passed"])

        ok_pct = benchmark.score_rubric_response(
            items["reason_05_porcentaje"],
            "El 25 % de 200 es 50, así que se pagan 150 pesos.",
        )
        self.assertTrue(ok_pct["passed"])

        ok_for = benchmark.score_rubric_response(
            items["know_06_bucle_for"],
            "El bucle for recorre una secuencia en Python.\n```python\nfor i in range(3):\n    print(i)\n```",
        )
        self.assertTrue(ok_for["passed"])

    def test_run_benchmark_numpy_golden_val_bin_and_out_json(self):
        cfg = _tiny_cfg(use_qk_norm=True)
        weights = _tiny_weights(cfg, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            sf_path = os.path.join(tmp, "tiny.safetensors")
            tok_path = os.path.join(tmp, "tokenizer.json")
            val_bin = os.path.join(tmp, "val_tokens.bin")
            val_meta = os.path.join(tmp, "val_meta.json")
            out_md = os.path.join(tmp, "bench.md")
            out_json = os.path.join(tmp, "bench.json")

            safetensors_io.save_safetensors(sf_path, weights, config=cfg, dtype="f16")
            _make_tok_json(tok_path, vocab_size=cfg["vocab_size"])
            np.asarray([7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.uint16).tofile(val_bin)
            with open(val_meta, "w", encoding="utf-8") as fh:
                json.dump({"bytes_per_token": 3.0}, fh)

            class FakeNumPyChatBackend:
                def __init__(self, model_dir, ckpt_name="auto", use_int8=False):
                    del use_int8
                    self.model, _ = NumPyMiLLM.from_checkpoint(os.path.join(model_dir, ckpt_name), quant="fp32")
                    self.tok = _FakeTokenizer(vocab_size=cfg["vocab_size"])

                def reply(self, prompt, settings):
                    del settings
                    if "sumar(a, b)" in prompt:
                        return "```python\ndef sumar(a, b):\n    return a + b\n```", 12, 0.05
                    return "Soy MiLLM entrenado en español para aprender código.", 9, 0.05

            with mock.patch("millm_studio.chat_cli.NumPyChatBackend", FakeNumPyChatBackend):
                results = benchmark.run_benchmark(
                    model_dir=tmp,
                    ckpts=["tiny.safetensors"],
                    mode="numpy",
                    out_md=out_md,
                    out_json=out_json,
                    golden=True,
                    val_bin=val_bin,
                    val_meta=val_meta,
                    val_seq_len=8,
                    max_new_tokens=24,
                )

            self.assertEqual(len(results), 1)
            row = results[0]
            self.assertEqual(row["rubric_total"], 36)
            self.assertEqual(row["code_total"], 10)
            self.assertGreaterEqual(row["rubric_passed"], 1)
            self.assertIn("val_bpb", row)
            self.assertIn("val_ppl", row)
            self.assertTrue(os.path.isfile(out_md))
            self.assertTrue(os.path.isfile(out_json))
            with open(out_md, "r", encoding="utf-8") as fh:
                md_text = fh.read()
            self.assertIn("val_bpb", md_text)
            self.assertIn("rúbrica", md_text)
            with open(out_json, "r", encoding="utf-8") as fh:
                json_data = json.load(fh)
            self.assertEqual(len(json_data["results"][0]["rubric_details"]), 36)


class TestGGUFParityModelfileColabAndDocs(unittest.TestCase):
    def test_generate_ollama_modelfile_and_chunk_mb(self):
        mf_txt = export_gguf.generate_ollama_modelfile("./millm.gguf", num_ctx=1024)
        self.assertIn("FROM ./millm.gguf", mf_txt)
        self.assertIn("<|user|>", mf_txt)
        self.assertIn("<|assistant|>", mf_txt)
        self.assertIn('PARAMETER stop "<|end|>"', mf_txt)

        cfg = _tiny_cfg(use_qk_norm=True)
        weights = _tiny_weights(cfg, seed=13)
        with tempfile.TemporaryDirectory() as tmp:
            sf_path = os.path.join(tmp, "m.safetensors")
            tok_path = os.path.join(tmp, "tokenizer.json")
            gguf_path = os.path.join(tmp, "m.gguf")
            mf_path = os.path.join(tmp, "Modelfile")
            safetensors_io.save_safetensors(sf_path, weights, config=cfg, dtype="f16")
            _make_tok_json(tok_path, vocab_size=cfg["vocab_size"])

            rc = export_gguf.main(
                [
                    "--ckpt",
                    sf_path,
                    "--tokenizer",
                    tok_path,
                    "--out",
                    gguf_path,
                    "--quant",
                    "f16",
                    "--modelfile",
                    mf_path,
                    "--chunk_mb",
                    "1",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(mf_path))
            self.assertTrue(os.path.isfile(gguf_path + ".part0"))
            with open(mf_path, "r", encoding="utf-8") as fh:
                self.assertIn("FROM ./m.gguf", fh.read())

    def test_verify_gguf_parity_tool(self):
        tools_dir = os.path.join(REPO_ROOT, "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import verify_gguf_parity  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            _make_tok_json(tok_path, vocab_size=64)

            for use_qk, expected_arch in ((True, "qwen3"), (False, "llama")):
                cfg = _tiny_cfg(use_qk_norm=use_qk)
                weights = _tiny_weights(cfg, seed=21)
                ckpt_path = os.path.join(tmp, f"{expected_arch}.safetensors")
                safetensors_io.save_safetensors(ckpt_path, weights, config=cfg, dtype="f16")

                for quant in ("f16", "q8_0"):
                    gguf_path = os.path.join(tmp, f"{expected_arch}_{quant}.gguf")
                    export_gguf.export_gguf(ckpt_path, tok_path, gguf_path, quant=quant)
                    res = verify_gguf_parity.verify_gguf_weights_parity(
                        ckpt_path, gguf_path, quant=quant
                    )
                    self.assertTrue(res["ok"], f"Falló paridad {expected_arch}/{quant}: {res}")
                    self.assertEqual(res["architecture"], expected_arch)

    def test_colab_notebook_sh_launchers_and_recipe_24(self):
        nb_path = os.path.join(REPO_ROOT, "notebooks", "MiLLM_Studio_Colab.ipynb")
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 7)
        nb_raw = json.dumps(nb, ensure_ascii=False)
        self.assertIn("val_bpb", nb_raw)
        self.assertIn("--golden", nb_raw)
        self.assertIn("export-gguf", nb_raw)
        self.assertNotIn("colab.exe", nb_raw)

        for sh_name in ("start_chat.sh", "start_web_ui.sh"):
            sh_path = os.path.join(REPO_ROOT, sh_name)
            self.assertTrue(os.path.isfile(sh_path))
            with open(sh_path, "rb") as fh:
                raw = fh.read()
            self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))
            self.assertNotIn(b"\r\n", raw)

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                os.path.join(REPO_ROOT, "training_scripts", "24_ablacion_vocab_y_baseline.py"),
                "--compare_vocabs",
                "8192",
                "16384",
                "--dry_run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("--optimizer adamw --use_qk_norm 0 --z_loss 0", proc.stdout)
        self.assertIn("--vocab_size 8192", proc.stdout)


if __name__ == "__main__":
    unittest.main()
