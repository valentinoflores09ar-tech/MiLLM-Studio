import hashlib
import importlib.util
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

import numpy as np

from millm_studio import __version__, chat_cli, colab_runner, data_pipeline, export_gguf, lora, merge_models, train_dpo
from millm_studio.numpy_engine import NumPyMiLLM, _precompute_rope, load_pt_without_torch

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_pt_zip(path: str, cfg: dict, tensors: dict) -> None:
    """Construye un .pt ZIP válido sin PyTorch para pruebas offline."""
    merge_models.write_pt_without_torch(path, cfg, tensors)


def _make_gguf_test_weights(cfg: dict, seed: int = 19):
    rng = np.random.default_rng(seed)
    v = cfg["vocab_size"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = h // n_heads
    use_qk = cfg.get("use_qk_norm", True)

    emb = rng.normal(0.0, 0.05, size=(v, h)).astype(np.float16)
    weights = {
        "embed_tokens.weight": emb,
        "lm_head.weight": emb,
        "norm.weight": np.ones((h,), dtype=np.float16),
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        weights[p + "input_norm.weight"] = np.ones((h,), dtype=np.float16)
        weights[p + "post_attn_norm.weight"] = np.ones((h,), dtype=np.float16)
        weights[p + "attn.q_proj.weight"] = rng.normal(0.0, 0.05, size=(n_heads * hd, h)).astype(np.float16)
        weights[p + "attn.k_proj.weight"] = rng.normal(0.0, 0.05, size=(n_kv * hd, h)).astype(np.float16)
        weights[p + "attn.v_proj.weight"] = rng.normal(0.0, 0.05, size=(n_kv * hd, h)).astype(np.float16)
        weights[p + "attn.o_proj.weight"] = rng.normal(0.0, 0.05, size=(h, n_heads * hd)).astype(np.float16)
        if use_qk:
            weights[p + "attn.q_norm.weight"] = np.ones((hd,), dtype=np.float16)
            weights[p + "attn.k_norm.weight"] = np.ones((hd,), dtype=np.float16)
        weights[p + "mlp.gate_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
        weights[p + "mlp.up_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
        weights[p + "mlp.down_proj.weight"] = rng.normal(0.0, 0.05, size=(h, inter)).astype(np.float16)
    return weights


def _make_test_tokenizer_json(path: str, vocab_size: int) -> None:
    specials = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    added = [{"id": i, "content": tok, "special": True} for i, tok in enumerate(specials) if i < vocab_size]
    vocab = {}
    for idx in range(len(added), vocab_size):
        vocab[f"tok_{idx}"] = idx
    merges = ["tok_7 tok_8", ["tok_8", "tok_9"]] if vocab_size >= 10 else []
    payload = {
        "version": "1.0",
        "added_tokens": added,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


class TestLazyImportsV13(unittest.TestCase):
    def test_new_modules_keep_heavy_imports_lazy(self):
        if not HAS_TORCH:
            self.assertNotIn("torch", sys.modules)
        self.assertNotIn("datasets", sys.modules)
        self.assertTrue(callable(lora.inject_lora))
        self.assertTrue(callable(lora.merge_lora_weights))
        self.assertTrue(callable(lora.extract_lora_state_dict))
        self.assertTrue(callable(lora.save_lora_adapter))
        self.assertTrue(callable(lora.load_lora_adapter))
        self.assertTrue(callable(lora.LoRALinear))
        self.assertTrue(callable(export_gguf.export_gguf))
        self.assertTrue(callable(export_gguf.inspect_gguf_header))
        self.assertTrue(callable(train_dpo.run_dpo))
        if not HAS_TORCH:
            self.assertNotIn("torch", sys.modules)
            with self.assertRaises(ModuleNotFoundError):
                lora.LoRALinear(None)


class TestTiesAndDareTiesMerge(unittest.TestCase):
    def test_ties_merge_arrays_trim_elect_and_weighted_mean(self):
        base = [1.0, 2.0, 3.0, 4.0]
        # Deltas:
        # s1: [+1.0, -0.1, +0.4, 0.0] -> top 50% (k=2) keeps idx 0 (+1.0), idx 2 (+0.4)
        # s2: [-0.5, +0.2, +0.8, 0.0] -> top 50% (k=2) keeps idx 2 (+0.8), idx 0 (-0.5)
        # Coord 0: 1.0*(+1.0) vs 3.0*(-0.5) -> elect -, only s2 agrees -> 1.0 - 0.5 = 0.5
        # Coord 1: both trimmed -> 2.0
        # Coord 2: +0.4 and +0.8 -> elect +, weighted avg with scales [1.0, 3.0] = (0.4 + 2.4)/4 = 0.7 -> 3.7
        # Coord 3: both 0 -> 4.0
        s1 = [2.0, 1.9, 3.4, 4.0]
        s2 = [0.5, 2.2, 3.8, 4.0]
        merged = merge_models.ties_merge_arrays(base, [s1, s2], scales=[1.0, 3.0], density=0.5)
        for got, exp in zip(merged, [0.5, 2.0, 3.7, 4.0]):
            self.assertAlmostEqual(got, exp, places=6)

        # Desempate de signo va a '+'
        tie_merged = merge_models.ties_merge_arrays(
            [0.0, 0.0], [[1.0, 0.0], [-1.0, 0.0]], scales=[1.0, 1.0], density=1.0
        )
        self.assertAlmostEqual(tie_merged[0], 1.0, places=6)

    def test_ties_weighted_sign_election_and_numpy_streaming_parity(self):
        # Especialista con scale=0.0 no debe influir en la eleccion de signo ni en la media
        base = [0.0, 0.0]
        specs = [[5.0, 1.0], [-2.0, 1.0]]
        scales = [0.0, 1.0]
        got_py = merge_models.ties_merge_arrays(base, specs, scales=scales, density=1.0)
        self.assertEqual(got_py, [-2.0, 1.0])

        got_np = merge_models._merge_tensor_ties_numpy(
            np.asarray(base, dtype=np.float32),
            [np.asarray(s, dtype=np.float32) for s in specs],
            scales,
            density=1.0,
            np_mod=np,
        )
        np.testing.assert_allclose(got_np, got_py, atol=1e-6)

        # Paridad exacta en vectores multi-elemento con density < 1.0
        b4 = [1.0, 2.0, 3.0, 4.0]
        s1 = [2.0, 1.9, 3.4, 4.0]
        s2 = [0.5, 2.2, 3.8, 4.0]
        py_4 = merge_models.ties_merge_arrays(b4, [s1, s2], scales=[1.0, 3.0], density=0.5)
        np_4 = merge_models._merge_tensor_ties_numpy(
            np.asarray(b4, dtype=np.float32),
            [np.asarray(s1, dtype=np.float32), np.asarray(s2, dtype=np.float32)],
            [1.0, 3.0],
            density=0.5,
            np_mod=np,
        )
        np.testing.assert_allclose(np_4, py_4, atol=1e-6)

        # Piso 1e-12 en denominador para paridad con clamp_min(1e-12) de PyTorch
        tiny = merge_models._merge_tensor_ties_numpy(
            np.asarray([0.0], dtype=np.float32),
            [np.asarray([1.0], dtype=np.float32)],
            [1e-15],
            density=1.0,
            np_mod=np,
        )
        self.assertTrue(np.isfinite(tiny).all())
        np.testing.assert_allclose(tiny, [1e-3], rtol=1e-4, atol=1e-6)

        # DARE streaming en 2 pasadas con drop_rate > 0 es determinista entre ejecuciones
        b_dare = np.zeros((3, 5), dtype=np.float32)
        specs_dare = [
            np.full((3, 5), 1.5, dtype=np.float32),
            np.full((3, 5), -0.5, dtype=np.float32),
        ]
        d1 = merge_models._merge_tensor_ties_numpy(
            b_dare, specs_dare, [1.0, 2.0], density=0.6, np_mod=np, drop_rate=0.4, seed=99, tensor_idx=3
        )
        d2 = merge_models._merge_tensor_ties_numpy(
            b_dare, specs_dare, [1.0, 2.0], density=0.6, np_mod=np, drop_rate=0.4, seed=99, tensor_idx=3
        )
        np.testing.assert_array_equal(d1, d2)
        d3 = merge_models._merge_tensor_ties_numpy(
            b_dare, specs_dare, [1.0, 2.0], density=0.6, np_mod=np, drop_rate=0.4, seed=99, tensor_idx=4
        )
        self.assertFalse(np.array_equal(d1, d3))

    def test_dare_ties_arrays_deterministic_and_drop_zero_matches_ties(self):
        base = [0.0, 0.0, 0.0, 0.0]
        s1 = [1.0, 2.0, -0.5, 0.3]
        s2 = [0.5, -1.0, -0.4, 0.6]
        no_drop = merge_models.dare_ties_merge_arrays(
            base, [s1, s2], scales=[1.0, 1.0], density=0.5, drop_rate=0.0, seed=42
        )
        ties = merge_models.ties_merge_arrays(base, [s1, s2], scales=[1.0, 1.0], density=0.5)
        self.assertEqual(no_drop, ties)

        r1 = merge_models.dare_ties_merge_arrays(
            base, [s1, s2], scales=[1.0, 1.0], density=0.5, drop_rate=0.3, seed=123
        )
        r2 = merge_models.dare_ties_merge_arrays(
            base, [s1, s2], scales=[1.0, 1.0], density=0.5, drop_rate=0.3, seed=123
        )
        self.assertEqual(r1, r2)

    def test_ties_validation_errors(self):
        for bad_d in (0.0, -0.1, 1.5, float("nan"), True):
            with self.assertRaises(ValueError):
                merge_models.ties_merge_arrays([1.0], [[2.0]], density=bad_d)
        for bad_dr in (-0.1, 1.0, 1.2, float("inf"), True):
            with self.assertRaises(ValueError):
                merge_models.dare_ties_merge_arrays([1.0], [[2.0]], density=0.5, drop_rate=bad_dr)
        with self.assertRaises(ValueError):
            merge_models.ties_merge_arrays([1.0], [[2.0]], scales=[-0.5], density=0.5)
        with self.assertRaises(ValueError):
            merge_models.main(["--method", "ties", "--ckpts", "a.pt", "--out", "out.pt"])
        with self.assertRaises(ValueError):
            merge_models.main(["--method", "dare_ties", "--ckpts", "a.pt", "--out", "out.pt"])

    def test_merge_checkpoints_numpy_ties_and_dare_ties(self):
        cfg = {"vocab_size": 4, "hidden_size": 4}
        base_state = {"w": np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float16)}
        s1_state = {"w": np.array([[2.0, 1.9, 3.4, 4.0]], dtype=np.float16)}
        s2_state = {"w": np.array([[0.5, 2.2, 3.8, 4.0]], dtype=np.float16)}
        with tempfile.TemporaryDirectory() as tmp:
            p_base = os.path.join(tmp, "base.pt")
            p_s1 = os.path.join(tmp, "s1.pt")
            p_s2 = os.path.join(tmp, "s2.pt")
            _make_pt_zip(p_base, cfg, base_state)
            _make_pt_zip(p_s1, cfg, s1_state)
            _make_pt_zip(p_s2, cfg, s2_state)

            out_ties = os.path.join(tmp, "ties.pt")
            merge_models.merge_checkpoints_numpy(
                "ties",
                [p_s1, p_s2],
                out_ties,
                base_path=p_base,
                scales=[1.0, 3.0],
                density=0.5,
                chunk_mb=0,
            )
            _, st_ties = load_pt_without_torch(out_ties)
            np.testing.assert_allclose(st_ties["w"].astype(np.float32), [[0.5, 2.0, 3.7, 4.0]], atol=2e-2)

            out_dare = os.path.join(tmp, "dare_ties.pt")
            merge_models.merge_checkpoints_numpy(
                "dare_ties",
                [p_s1, p_s2],
                out_dare,
                base_path=p_base,
                scales=[1.0, 1.0],
                density=0.5,
                drop_rate=0.3,
                seed=42,
                chunk_mb=0,
            )
            _, st_dare = load_pt_without_torch(out_dare)
            self.assertEqual(st_dare["w"].shape, (1, 4))

            out_dare_2 = os.path.join(tmp, "dare_ties_2.pt")
            merge_models.merge_checkpoints_numpy(
                "dare_ties",
                [p_s1, p_s2],
                out_dare_2,
                base_path=p_base,
                scales=[1.0, 1.0],
                density=0.5,
                drop_rate=0.3,
                seed=42,
                chunk_mb=0,
            )
            _, st_dare_2 = load_pt_without_torch(out_dare_2)
            np.testing.assert_array_equal(st_dare["w"], st_dare_2["w"])

            # Proteccion si load_pt_without_torch retorna un dict compartido al usar pop(key)
            shared_state = {
                "w": np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float16),
                "step": np.array([7], dtype=np.int64),
            }
            out_shared = os.path.join(tmp, "shared.pt")
            with mock.patch(
                "millm_studio.numpy_engine.load_pt_without_torch",
                side_effect=[(cfg, shared_state), (cfg, shared_state), (cfg, shared_state)],
            ):
                merge_models.merge_checkpoints_numpy(
                    "ties",
                    [p_s1, p_s2],
                    out_shared,
                    base_path=p_base,
                    scales=[1.0, 1.0],
                    density=1.0,
                    chunk_mb=0,
                )
            _, st_shared = load_pt_without_torch(out_shared)
            np.testing.assert_allclose(st_shared["w"].astype(np.float32), [[1.0, 2.0, 3.0, 4.0]], atol=1e-3)
            self.assertEqual(int(st_shared["step"][0]), 7)

    def test_write_pt_without_torch_streaming_tied_weights_and_failure_cleanup(self):
        cfg = {"vocab_size": 8, "hidden_size": 4}
        emb = np.arange(32, dtype=np.float32).reshape(8, 4) * 0.1
        layer = np.ones((4, 4), dtype=np.float16)
        state = {
            "embed_tokens.weight": emb,
            "layers.0.weight": layer,
            "lm_head.weight": emb.copy(),
            "step": np.array([12], dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "streamed.pt")
            merge_models.write_pt_without_torch(pt_path, cfg, state, merge_info={"method": "ties"})

            with zipfile.ZipFile(pt_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("streamed/data.pkl", names)
                self.assertIn("streamed/byteorder", names)
                self.assertIn("streamed/version", names)
                data_entries = sorted(n for n in names if n.startswith("streamed/data/"))
                # embed_tokens.weight y lm_head.weight comparten storage -> 3 entradas de datos
                self.assertEqual(len(data_entries), 3)

            loaded_cfg, loaded_state = load_pt_without_torch(pt_path)
            self.assertEqual(loaded_cfg["vocab_size"], 8)
            np.testing.assert_array_equal(loaded_state["embed_tokens.weight"], loaded_state["lm_head.weight"])
            np.testing.assert_allclose(
                loaded_state["embed_tokens.weight"].astype(np.float32),
                emb.astype(np.float16).astype(np.float32),
                atol=1e-4,
            )
            np.testing.assert_array_equal(loaded_state["layers.0.weight"], layer)
            self.assertEqual(int(loaded_state["step"][0]), 12)

            bad_path = os.path.join(tmp, "fail_stream.pt")
            with mock.patch.object(zipfile.ZipFile, "writestr", side_effect=RuntimeError("disk full")):
                with self.assertRaises(RuntimeError):
                    merge_models.write_pt_without_torch(bad_path, cfg, state)
            self.assertFalse(os.path.exists(bad_path))
            self.assertFalse(os.path.exists(bad_path + ".tmp"))


class TestGGUFExporter(unittest.TestCase):
    def test_export_gguf_q8_0_and_f16_v1_v2_and_inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            _make_test_tokenizer_json(tok_path, vocab_size=32)

            cfg_v2 = {
                "vocab_size": 32,
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "max_position_embeddings": 16,
                "use_qk_norm": True,
                "rope_scaling_factor": 2.0,
            }
            pt_v2 = os.path.join(tmp, "model_v2.pt")
            _make_pt_zip(pt_v2, cfg_v2, _make_gguf_test_weights(cfg_v2, seed=7))

            gguf_q8 = os.path.join(tmp, "v2_q8.gguf")
            export_gguf.export_gguf(pt_v2, tok_path, gguf_q8, quant="q8_0")
            info_q8 = export_gguf.inspect_gguf_header(gguf_q8)

            self.assertEqual(info_q8["magic"], "GGUF")
            self.assertEqual(info_q8["version"], 3)
            self.assertEqual(info_q8["alignment"], 32)
            self.assertEqual(info_q8["data_offset"] % 32, 0)
            self.assertEqual(info_q8["kv"]["general.architecture"], "qwen3")
            self.assertEqual(info_q8["kv"]["qwen3.rope.scaling.type"], "linear")
            self.assertAlmostEqual(info_q8["kv"]["qwen3.rope.scaling.factor"], 2.0, places=5)
            self.assertEqual(len(info_q8["kv"]["tokenizer.ggml.tokens"]), 32)
            self.assertEqual(info_q8["kv"]["tokenizer.ggml.merges"], ["tok_7 tok_8", "tok_8 tok_9"])
            self.assertEqual(info_q8["kv"]["tokenizer.ggml.eot_token_id"], 6)
            self.assertIn("blk.0.attn_q_norm.weight", info_q8["tensor_names"])
            self.assertIn("blk.0.attn_k_norm.weight", info_q8["tensor_names"])
            tmap_q8 = {t["name"]: t for t in info_q8["tensors"]}
            self.assertEqual(tmap_q8["blk.0.attn_q.weight"]["type_name"], "Q8_0")
            self.assertEqual(tmap_q8["blk.0.attn_norm.weight"]["type_name"], "F32")
            self.assertEqual(tmap_q8["blk.0.attn_q.weight"]["offset"] % 32, 0)

            gguf_f16 = os.path.join(tmp, "v2_f16.gguf")
            export_gguf.export_gguf(pt_v2, tok_path, gguf_f16, quant="f16")
            info_f16 = export_gguf.inspect_gguf_header(gguf_f16)
            tmap_f16 = {t["name"]: t for t in info_f16["tensors"]}
            self.assertEqual(tmap_f16["blk.0.attn_q.weight"]["type_name"], "F16")
            self.assertEqual(tmap_f16["blk.0.attn_norm.weight"]["type_name"], "F32")

            cfg_v1 = {**cfg_v2, "use_qk_norm": False, "rope_scaling_factor": 1.0}
            pt_v1 = os.path.join(tmp, "model_v1.pt")
            _make_pt_zip(pt_v1, cfg_v1, _make_gguf_test_weights(cfg_v1, seed=9))
            gguf_v1 = os.path.join(tmp, "v1_f16.gguf")
            export_gguf.export_gguf(pt_v1, tok_path, gguf_v1, quant="f16")
            info_v1 = export_gguf.inspect_gguf_header(gguf_v1)
            self.assertEqual(info_v1["kv"]["general.architecture"], "llama")
            self.assertNotIn("blk.0.attn_q_norm.weight", info_v1["tensor_names"])
            self.assertNotIn("llama.rope.scaling.factor", info_v1["kv"])

            bad_gguf = os.path.join(tmp, "bad.gguf")
            with open(bad_gguf, "wb") as fh:
                fh.write(b"NOPE1234")
            with self.assertRaises(ValueError):
                export_gguf.inspect_gguf_header(bad_gguf)

            # Sin <|end|> en tokenizer.json no se emite tokenizer.ggml.eot_token_id
            no_eot_tok = os.path.join(tmp, "tok_no_eot.json")
            with open(tok_path, "r", encoding="utf-8") as fh:
                tok_payload = json.load(fh)
            tok_payload["added_tokens"] = [
                entry for entry in tok_payload["added_tokens"] if entry.get("content") != "<|end|>"
            ]
            with open(no_eot_tok, "w", encoding="utf-8") as fh:
                json.dump(tok_payload, fh, ensure_ascii=False)
            gguf_no_eot = os.path.join(tmp, "no_eot.gguf")
            export_gguf.export_gguf(pt_v2, no_eot_tok, gguf_no_eot, quant="f16")
            info_no_eot = export_gguf.inspect_gguf_header(gguf_no_eot)
            self.assertNotIn("tokenizer.ggml.eot_token_id", info_no_eot["kv"])

            # Fallo durante escritura limpia tmp_path sin dejar residuo
            fail_gguf = os.path.join(tmp, "fail_write.gguf")
            with mock.patch.object(export_gguf, "_encode_tensor_bytes", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    export_gguf.export_gguf(pt_v2, tok_path, fail_gguf, quant="f16")
            self.assertFalse(os.path.exists(fail_gguf))
            self.assertFalse(os.path.exists(fail_gguf + ".tmp"))

    def test_export_gguf_q4_0_file_type_blocks_and_dequant(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            _make_test_tokenizer_json(tok_path, vocab_size=32)
            cfg = {
                "vocab_size": 32,
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "max_position_embeddings": 16,
                "use_qk_norm": True,
                "rope_scaling_factor": 1.0,
            }
            weights = _make_gguf_test_weights(cfg, seed=7)
            pt_path = os.path.join(tmp, "model.pt")
            _make_pt_zip(pt_path, cfg, weights)
            gguf_path = os.path.join(tmp, "model_q4_0.gguf")
            export_gguf.export_gguf(pt_path, tok_path, gguf_path, quant="q4_0")
            info = export_gguf.inspect_gguf_header(gguf_path)

            self.assertEqual(info["kv"]["general.file_type"], 2)
            tmap = {t["name"]: t for t in info["tensors"]}
            q_tensor = tmap["blk.0.attn_q.weight"]
            self.assertEqual(q_tensor["ggml_type"], export_gguf.GGML_TYPE_Q4_0)
            self.assertEqual(q_tensor["type_name"], "Q4_0")
            self.assertEqual(tmap["token_embd.weight"]["type_name"], "Q4_0")
            self.assertEqual(tmap["blk.0.ffn_down.weight"]["type_name"], "Q4_0")
            self.assertEqual(tmap["blk.0.attn_norm.weight"]["type_name"], "F32")
            self.assertEqual(tmap["blk.0.attn_q_norm.weight"]["type_name"], "F32")
            for name, tensor in tmap.items():
                if tensor["n_dims"] == 2:
                    self.assertEqual(tensor["type_name"], "Q4_0", name)

            self.assertEqual(q_tensor["dims"], (32, 32))
            expected_nbytes = (32 * 32 // 32) * 18
            self.assertEqual(expected_nbytes, 576)
            k_tensor = tmap["blk.0.attn_k.weight"]
            k_nbytes = (16 * 32 // 32) * 18
            with open(gguf_path, "rb") as fh:
                fh.seek(info["data_offset"] + q_tensor["offset"])
                blob = fh.read(expected_nbytes)
                fh.seek(info["data_offset"] + k_tensor["offset"])
                k_blob = fh.read(k_nbytes)
            self.assertEqual(len(blob), expected_nbytes)
            self.assertEqual(len(k_blob), k_nbytes)

            blocks = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 18)
            self.assertEqual(blocks.shape, (32, 18))
            decoded_blocks = []
            for block in blocks:
                d = float(np.frombuffer(block[:2].tobytes(), dtype="<f2")[0])
                qs = np.frombuffer(block[2:].tobytes(), dtype=np.uint8)
                low = (qs & 0x0F).astype(np.int32) - 8
                high = ((qs >> 4) & 0x0F).astype(np.int32) - 8
                decoded_blocks.append(np.concatenate([low, high]).astype(np.float32) * d)
            decoded = np.stack(decoded_blocks).reshape(32, 32)
            original = weights["layers.0.attn.q_proj.weight"].astype(np.float32)
            diff = np.abs(decoded - original)
            self.assertLess(float(diff.max()), 0.05)
            self.assertLess(float(diff.mean()), 0.01)
            self.assertGreater(float(diff.max()), 1e-5)

            row0 = original[0]
            expected_d = float(np.float16(np.float32(np.max(np.abs(row0))) / np.float32(7.0)))
            got_d = float(np.frombuffer(blocks[0, :2].tobytes(), dtype="<f2")[0])
            self.assertAlmostEqual(got_d, expected_d, places=5)

            with self.assertRaises(ValueError):
                export_gguf.export_gguf(
                    pt_path, tok_path, os.path.join(tmp, "bad_q4_1.gguf"), quant="q4_1"
                )
            self.assertFalse(os.path.exists(os.path.join(tmp, "bad_q4_1.gguf")))

    def test_export_gguf_q4_0_fallback_f16_for_last_dim_not_multiple_of_32(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            _make_test_tokenizer_json(tok_path, vocab_size=48)
            cfg = {
                "vocab_size": 48,
                "hidden_size": 48,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "max_position_embeddings": 16,
                "use_qk_norm": True,
                "rope_scaling_factor": 1.0,
            }
            weights = _make_gguf_test_weights(cfg, seed=13)
            pt_path = os.path.join(tmp, "model_48.pt")
            _make_pt_zip(pt_path, cfg, weights)
            gguf_path = os.path.join(tmp, "model_48_q4_0.gguf")
            export_gguf.export_gguf(pt_path, tok_path, gguf_path, quant="q4_0")
            info = export_gguf.inspect_gguf_header(gguf_path)

            self.assertEqual(info["kv"]["general.file_type"], 2)
            tmap = {t["name"]: t for t in info["tensors"]}
            self.assertEqual(tmap["token_embd.weight"]["type_name"], "F16")
            self.assertEqual(tmap["blk.0.attn_q.weight"]["type_name"], "F16")
            self.assertEqual(tmap["blk.0.attn_k.weight"]["type_name"], "F16")
            self.assertEqual(tmap["blk.0.ffn_gate.weight"]["type_name"], "F16")
            self.assertEqual(tmap["blk.0.ffn_down.weight"]["type_name"], "Q4_0")
            self.assertEqual(tmap["blk.0.ffn_down.weight"]["ggml_type"], 2)
            self.assertEqual(tmap["blk.0.attn_q_norm.weight"]["type_name"], "F32")

            q_tensor = tmap["blk.0.attn_q.weight"]
            self.assertEqual(q_tensor["dims"], (48, 48))
            q_nbytes = 48 * 48 * 2
            with open(gguf_path, "rb") as fh:
                fh.seek(info["data_offset"] + q_tensor["offset"])
                raw = fh.read(q_nbytes)
            self.assertEqual(len(raw), q_nbytes)
            f16_values = np.frombuffer(raw, dtype="<f2").reshape(48, 48)
            expected = weights["layers.0.attn.q_proj.weight"].astype(np.float16)
            np.testing.assert_array_equal(f16_values, expected)

            down = tmap["blk.0.ffn_down.weight"]
            down_nbytes = (48 * 64 // 32) * 18
            self.assertEqual(down_nbytes, 1728)
            self.assertGreaterEqual(os.path.getsize(gguf_path), info["data_offset"] + down["offset"] + down_nbytes)

    def test_q4_0_encoder_block_layout_and_validation(self):
        self.assertEqual(export_gguf.GGML_TYPE_Q4_0, 2)
        self.assertEqual(export_gguf.GGML_TYPE_NAMES[2], "Q4_0")
        self.assertIn("q4_0", export_gguf.SUPPORTED_QUANTS)
        self.assertEqual(export_gguf._FILE_TYPE_BY_QUANT["q4_0"], 2)
        self.assertEqual(export_gguf._ggml_tensor_nbytes(32, export_gguf.GGML_TYPE_Q4_0), 18)
        self.assertEqual(export_gguf._ggml_tensor_nbytes(64, export_gguf.GGML_TYPE_Q4_0), 36)
        with self.assertRaises(ValueError):
            export_gguf._ggml_tensor_nbytes(33, export_gguf.GGML_TYPE_Q4_0)
        self.assertEqual(
            export_gguf._resolve_ggml_type(np.zeros((32, 32), np.float32), "q4_0"),
            export_gguf.GGML_TYPE_Q4_0,
        )
        self.assertEqual(
            export_gguf._resolve_ggml_type(np.zeros((4, 33), np.float32), "q4_0"),
            export_gguf.GGML_TYPE_F16,
        )
        self.assertEqual(
            export_gguf._resolve_ggml_type(np.zeros((32,), np.float32), "q4_0"),
            export_gguf.GGML_TYPE_F32,
        )
        with self.assertRaises(ValueError):
            export_gguf._resolve_ggml_type(np.zeros((32, 32), np.float32), "q4_1")

        half_low = [7, -7, 0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 0]
        half_high = [7, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 0, 7, -7]
        arr = np.array([half_low + half_high], dtype=np.float32)
        blob = export_gguf._encode_tensor_bytes(arr, export_gguf.GGML_TYPE_Q4_0, np)
        self.assertEqual(len(blob), 18)
        self.assertEqual(blob[:2], struct.pack("<e", 1.0))
        qs = blob[2:]
        expected_qs = bytes(
            (half_low[j] + 8) | ((half_high[j] + 8) << 4) for j in range(16)
        )
        self.assertEqual(qs, expected_qs)
        # Nibble bajo = elementos 0..15; nibble alto = elementos 16..31.
        self.assertEqual(qs[0], 0xFF)
        self.assertEqual(qs[1], 0x91)
        self.assertEqual(qs[2], 0x78)
        low = [(byte & 0x0F) - 8 for byte in qs]
        high = [((byte >> 4) & 0x0F) - 8 for byte in qs]
        self.assertEqual(low, half_low)
        self.assertEqual(high, half_high)

        zero_blob = export_gguf._encode_tensor_bytes(
            np.zeros((2, 32), np.float32), export_gguf.GGML_TYPE_Q4_0, np
        )
        self.assertEqual(len(zero_blob), 36)
        one_zero_block = struct.pack("<e", 0.0) + b"\x88" * 16
        self.assertEqual(zero_blob, one_zero_block + one_zero_block)
        with self.assertRaises(ValueError):
            export_gguf._encode_tensor_bytes(arr, 99, np)


class TestRopeScalingAndNumPyEngine(unittest.TestCase):
    def test_rope_scaling_factor_math_and_validation(self):
        c1, s1 = _precompute_rope(8, 16, 10000.0, scaling_factor=1.0)
        c2, s2 = _precompute_rope(8, 32, 10000.0, scaling_factor=2.0)
        np.testing.assert_allclose(c2[4], c1[2], atol=1e-6)
        np.testing.assert_allclose(s2[4], s1[2], atol=1e-6)

        cfg = {
            "vocab_size": 32,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "max_position_embeddings": 16,
            "use_qk_norm": True,
        }
        weights = _make_gguf_test_weights(cfg, seed=11)
        m_default = NumPyMiLLM(cfg, weights)
        self.assertEqual(m_default.rope_scaling_factor, 1.0)
        m_scaled = NumPyMiLLM({**cfg, "rope_scaling_factor": 2.5}, weights)
        self.assertEqual(m_scaled.rope_scaling_factor, 2.5)
        out = m_scaled.generate([1, 2, 3], max_new_tokens=3, temperature=0.0, eos_token_ids=())
        self.assertEqual(len(out), 6)

        for bad_scale in (0.5, 0.0, -1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                NumPyMiLLM({**cfg, "rope_scaling_factor": bad_scale}, weights)


class TestDataPipelineV2AndDPO(unittest.TestCase):
    def test_v2_extractors_and_dpo_starter_set(self):
        msgs = [
            {"role": "system", "content": "Sos útil"},
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "¡Hola!"},
            {"from": "human", "value": "¿2+2?"},
            {"from": "gpt", "value": "4"},
        ]
        pairs = data_pipeline.extract_chat_pairs_from_messages(msgs)
        self.assertEqual(pairs, [("Hola", "¡Hola!"), ("¿2+2?", "4")])

        oasst_rows = [
            {"message_id": "p1", "parent_id": None, "role": "prompter", "lang": "es", "text": "¿Qué es Python?", "deleted": False, "review_result": True},
            {"message_id": "a2", "parent_id": "p1", "role": "assistant", "lang": "es", "text": "Respuesta peor", "rank": 1, "deleted": False, "review_result": True},
            {"message_id": "a1", "parent_id": "p1", "role": "assistant", "lang": "es", "text": "Un lenguaje claro.", "rank": 0, "deleted": False, "review_result": True},
            {"message_id": "p_en", "parent_id": None, "role": "prompter", "lang": "en", "text": "Hi", "deleted": False, "review_result": True},
            {"message_id": "a_en", "parent_id": "p_en", "role": "assistant", "lang": "en", "text": "Hello", "rank": 0, "deleted": False, "review_result": True},
        ]
        es_pairs = data_pipeline.extract_oasst_es_pairs(oasst_rows)
        self.assertEqual(es_pairs, [("¿Qué es Python?", "Un lenguaje claro.")])
        self.assertGreaterEqual(len(data_pipeline.DEFAULT_CASUAL_ANCHORS_ES), 5)

        starter = train_dpo.load_dpo_pairs()
        self.assertGreaterEqual(len(starter), 8)
        for row in starter:
            self.assertTrue(row["prompt"] and row["chosen"] and row["rejected"])


class TestColabRunnerUploadAndTimeouts(unittest.TestCase):
    def test_upload_chunked_retries_timeout_and_sha256(self):
        payload = os.urandom(150_000)
        expected_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            local_file = os.path.join(tmp, "weights.bin")
            with open(local_file, "wb") as fh:
                fh.write(payload)

            attempts = {"count": 0}
            seen_timeouts = []

            def fake_run(cmd, check=False, timeout=None):
                del cmd, check
                seen_timeouts.append(timeout)
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise subprocess.TimeoutExpired(cmd="colab", timeout=timeout or 1)
                return types.SimpleNamespace(returncode=0)

            with mock.patch.object(colab_runner, "find_colab_exe", return_value="/fake/colab"), \
                 mock.patch.object(colab_runner.time, "sleep", return_value=None), \
                 mock.patch.object(colab_runner.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(
                     colab_runner,
                     "exec_code",
                     return_value=f"UPLOAD_OK bytes={len(payload)} sha256={expected_sha}\n",
                 ) as mock_exec:
                total = colab_runner.upload_chunked(
                    "millm-pro",
                    local_file,
                    "content/mi_llm/weights.bin",
                    chunk_mb=0.1,
                    retries=3,
                    timeout=75,
                )

            self.assertEqual(total, len(payload))
            self.assertEqual(attempts["count"], 3)  # 2 parts: 1 failure + 2 successes
            self.assertTrue(all(t == 75.0 for t in seen_timeouts))
            self.assertEqual(mock_exec.call_count, 1)

            # Fails when retries are exhausted
            with mock.patch.object(colab_runner, "find_colab_exe", return_value="/fake/colab"), \
                 mock.patch.object(colab_runner.time, "sleep", return_value=None), \
                 mock.patch.object(
                     colab_runner.subprocess,
                     "run",
                     side_effect=subprocess.TimeoutExpired(cmd="colab", timeout=5),
                 ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    colab_runner.upload_chunked(
                        "millm-pro", local_file, "content/x.bin", chunk_mb=1, retries=2, timeout=5
                    )

            # Exec_code passes explicit timeout
            with mock.patch.object(colab_runner, "find_colab_exe", return_value="/fake/colab"), \
                 mock.patch.object(
                     colab_runner.subprocess,
                     "run",
                     return_value=types.SimpleNamespace(stdout="ok"),
                 ) as mock_sub:
                out = colab_runner.exec_code("s", "print('ok')", timeout=33)
            self.assertEqual(out, "ok")
            self.assertEqual(mock_sub.call_args.kwargs.get("timeout"), 33.0)


class TestCLISubcommandsAndPackaging(unittest.TestCase):
    def _run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    def test_cli_helps_and_version(self):
        self.assertEqual(__version__, "1.4.0")
        info = self._run_cli("info")
        self.assertEqual(info.returncode, 0, info.stderr)
        self.assertIn("1.4.0", info.stdout)

        dpo_h = self._run_cli("dpo", "--help")
        self.assertEqual(dpo_h.returncode, 0, dpo_h.stderr)
        for flag in ("--work_dir", "--base_ckpt", "--data", "--steps", "--lr", "--beta", "--dtype"):
            self.assertIn(flag, dpo_h.stdout)

        gguf_h = self._run_cli("export-gguf", "--help")
        self.assertEqual(gguf_h.returncode, 0, gguf_h.stderr)
        for flag in ("--ckpt", "--tokenizer", "--out", "--quant"):
            self.assertIn(flag, gguf_h.stdout)

        merge_h = self._run_cli("merge", "--help")
        self.assertEqual(merge_h.returncode, 0, merge_h.stderr)
        for flag in ("ties", "dare_ties", "--density", "--drop_rate", "--seed", "--scales"):
            self.assertIn(flag, merge_h.stdout)
        self.assertIn("voto de signo", merge_h.stdout)

        cands = chat_cli.AUTO_CKPT_CANDIDATES
        self.assertIn("millm_dpo_fp16.pt", cands)
        self.assertEqual(cands.index("millm_dpo_fp16.pt") + 1, cands.index("millm_grpo_fp16.pt"))
        self.assertLess(cands.index("millm_pro_53m_base_fp16.pt"), cands.index("millm_dpo_fp16.pt"))

        data_h = self._run_cli("data", "--help")
        self.assertEqual(data_h.returncode, 0, data_h.stderr)
        self.assertIn("--profile", data_h.stdout)

        pre_h = self._run_cli("pretrain", "--help")
        self.assertEqual(pre_h.returncode, 0, pre_h.stderr)
        for flag in ("--init_from", "--dtype", "--compile"):
            self.assertIn(flag, pre_h.stdout)

        sft_h = self._run_cli("sft", "--help")
        self.assertEqual(sft_h.returncode, 0, sft_h.stderr)
        for flag in ("--lora_rank", "--lora_alpha", "--dtype", "--compile"):
            self.assertIn(flag, sft_h.stdout)

    def test_gitignore_pyproject_and_ci_yaml(self):
        gitignore_path = os.path.join(REPO_ROOT, ".gitignore")
        pyproject_path = os.path.join(REPO_ROOT, "pyproject.toml")
        ci_path = os.path.join(REPO_ROOT, ".github", "workflows", "ci.yml")
        readme_path = os.path.join(REPO_ROOT, "README.md")

        for p in (gitignore_path, pyproject_path, ci_path, readme_path):
            self.assertTrue(os.path.isfile(p), f"Falta archivo esperado: {p}")

        with open(readme_path, "r", encoding="utf-8") as fh:
            rm_txt = fh.read()
        self.assertIn("Hoja de Ruta Completa", rm_txt)

        with open(gitignore_path, "r", encoding="utf-8") as fh:
            gi = fh.read()
        for pat in (
            "*.pt",
            "*.pth",
            "*.bin",
            "*.gguf",
            "*.safetensors",
            "*.part*",
            "__pycache__/",
            ".venv/",
            "*.log",
            "checkpoints/",
            "out/",
            "modelos_locales/",
            "v2_branches/",
        ):
            self.assertIn(pat, gi)

        with open(pyproject_path, "rb") as fh:
            raw_pyp = fh.read()
        if sys.version_info >= (3, 11):
            import tomllib

            parsed = tomllib.loads(raw_pyp.decode("utf-8"))
            self.assertEqual(parsed["project"]["name"], "millm-studio")
            self.assertEqual(parsed["project"]["version"], "1.4.0")
            self.assertTrue(any("numpy" in dep for dep in parsed["project"]["dependencies"]))
        else:
            txt_pyp = raw_pyp.decode("utf-8")
            self.assertIn('version = "1.4.0"', txt_pyp)

        with open(ci_path, "r", encoding="utf-8") as fh:
            ci = fh.read()
        self.assertIn("ubuntu-latest", ci)
        self.assertIn("unittest", ci)
        self.assertIn("validate_training_scripts.py", ci)


if __name__ == "__main__":
    unittest.main()
