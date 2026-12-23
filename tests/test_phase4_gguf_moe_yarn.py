"""Tests Fase 4 (v3.0): export GGUF de SparseMoE (qwen3moe) y YaRN RoPE sin PyTorch."""

import json
import math
import os
import tempfile
import unittest

import numpy as np

from millm_studio import export_gguf, merge_models


def _make_cfg(
    *,
    num_experts: int = 0,
    num_experts_per_tok: int = 2,
    use_qk_norm: bool = True,
    max_pos: int = 64,
    scaling_factor: float = 1.0,
    scaling_type: str = "linear",
    original_max=None,
) -> dict:
    cfg = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "max_position_embeddings": max_pos,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": use_qk_norm,
        "z_loss_weight": 1e-4,
        "rope_scaling_factor": scaling_factor,
        "rope_scaling_type": scaling_type,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_aux_loss_weight": 0.01,
    }
    if original_max is not None:
        cfg["original_max_position_embeddings"] = original_max
    return cfg


def _make_weights(cfg: dict, seed: int = 17) -> dict:
    rng = np.random.default_rng(seed)
    v = int(cfg["vocab_size"])
    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = h // nh
    use_qk = bool(cfg.get("use_qk_norm", True))
    num_experts = int(cfg.get("num_experts", 0) or 0)

    emb = rng.normal(0.0, 0.05, size=(v, h)).astype(np.float16)
    weights = {
        "embed_tokens.weight": emb,
        "lm_head.weight": emb,
        "norm.weight": np.ones((h,), dtype=np.float16),
    }
    for i in range(int(cfg["num_hidden_layers"])):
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
        if num_experts > 0:
            weights[p + "mlp.gate.weight"] = rng.normal(0.0, 0.1, size=(num_experts, h)).astype(np.float16)
            for e in range(num_experts):
                ep = f"{p}mlp.experts.{e}."
                weights[ep + "gate_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
                weights[ep + "up_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
                weights[ep + "down_proj.weight"] = rng.normal(0.0, 0.05, size=(h, inter)).astype(np.float16)
        else:
            weights[p + "mlp.gate_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
            weights[p + "mlp.up_proj.weight"] = rng.normal(0.0, 0.05, size=(inter, h)).astype(np.float16)
            weights[p + "mlp.down_proj.weight"] = rng.normal(0.0, 0.05, size=(h, inter)).astype(np.float16)
    return weights


def _write_tokenizer(path: str, vocab_size: int = 32) -> None:
    specials = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    added = [
        {
            "id": i,
            "content": s,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, s in enumerate(specials)
        if i < vocab_size
    ]
    vocab = {s: i for i, s in enumerate(specials) if i < vocab_size}
    for idx in range(len(specials), vocab_size):
        vocab[chr(ord("a") + (idx - len(specials)))] = idx
    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def _read_f16_tensor(path: str, info: dict, name: str) -> np.ndarray:
    tensor = next(t for t in info["tensors"] if t["name"] == name)
    assert tensor["ggml_type"] == export_gguf.GGML_TYPE_F16, tensor
    shape = tuple(int(d) for d in reversed(tensor["dims"]))
    nbytes = int(np.prod(shape)) * 2
    with open(path, "rb") as fh:
        fh.seek(int(info["data_offset"]) + int(tensor["offset"]))
        raw = fh.read(nbytes)
    assert len(raw) == nbytes
    return np.frombuffer(raw, dtype="<f2").reshape(shape)


class TestPhase4GGUFMoEYarn(unittest.TestCase):
    def _export(self, tmp: str, cfg: dict, quant: str = "f16"):
        tok_path = os.path.join(tmp, "tokenizer.json")
        if not os.path.exists(tok_path):
            _write_tokenizer(tok_path)
        weights = _make_weights(cfg, seed=23)
        pt_path = os.path.join(tmp, f"model_{len(os.listdir(tmp))}.pt")
        merge_models.write_pt_without_torch(pt_path, cfg, weights)
        gguf_path = pt_path[:-3] + ".gguf"
        export_gguf.export_gguf(pt_path, tok_path, gguf_path, quant=quant)
        return gguf_path, export_gguf.inspect_gguf_header(gguf_path), weights

    def test_dense_yarn_metadata_original_context_and_linear_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                max_pos=64,
                scaling_factor=4.0,
                scaling_type="yarn",
                original_max=16,
            )
            gguf_yarn, info_yarn, _ = self._export(tmp, cfg)
            kv = info_yarn["kv"]
            self.assertEqual(kv["general.architecture"], "qwen3")
            self.assertEqual(kv["qwen3.rope.scaling.type"], "yarn")
            self.assertAlmostEqual(kv["qwen3.rope.scaling.factor"], 4.0, places=5)
            self.assertEqual(kv["qwen3.rope.scaling.original_context_length"], 16)
            self.assertAlmostEqual(kv["qwen3.rope.scaling.yarn_ext_factor"], 1.0, places=6)
            self.assertAlmostEqual(kv["qwen3.rope.scaling.yarn_beta_fast"], 32.0, places=6)
            self.assertAlmostEqual(kv["qwen3.rope.scaling.yarn_beta_slow"], 1.0, places=6)
            expected_mscale = 0.1 * math.log(4.0) + 1.0
            self.assertAlmostEqual(kv["qwen3.rope.scaling.yarn_attn_factor"], expected_mscale, places=5)
            self.assertNotIn("qwen3.expert_count", kv)
            self.assertNotIn("blk.0.ffn_gate_exps.weight", info_yarn["tensor_names"])
            self.assertIn("blk.0.attn_q_norm.weight", info_yarn["tensor_names"])

            cfg_fallback = _make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="yarn")
            _, info_fb, _ = self._export(tmp, cfg_fallback)
            self.assertEqual(info_fb["kv"]["qwen3.rope.scaling.type"], "yarn")
            self.assertEqual(info_fb["kv"]["qwen3.rope.scaling.original_context_length"], 16)

            cfg_linear = _make_cfg(max_pos=64, scaling_factor=2.0, scaling_type="linear")
            _, info_lin, _ = self._export(tmp, cfg_linear)
            self.assertEqual(info_lin["kv"]["qwen3.rope.scaling.type"], "linear")
            self.assertEqual(info_lin["kv"]["qwen3.rope.scaling.original_context_length"], 32)
            self.assertNotIn("qwen3.rope.scaling.yarn_ext_factor", info_lin["kv"])

            cfg_plain = _make_cfg(max_pos=64, scaling_factor=1.0, scaling_type="linear")
            _, info_plain, _ = self._export(tmp, cfg_plain)
            self.assertNotIn("qwen3.rope.scaling.type", info_plain["kv"])
            self.assertNotIn("qwen3.rope.scaling.original_context_length", info_plain["kv"])

            # Denso v1 (sin QK-Norm) sigue exportándose como llama.
            cfg_v1 = {**cfg_plain, "use_qk_norm": False}
            _, info_v1, _ = self._export(tmp, cfg_v1)
            self.assertEqual(info_v1["kv"]["general.architecture"], "llama")
            self.assertNotIn("blk.0.attn_q_norm.weight", info_v1["tensor_names"])

            # El .gguf debe contener todos los tensores declarados.
            max_end = max(
                int(t["offset"])
                + export_gguf._ggml_tensor_nbytes(int(np.prod(t["dims"])), int(t["ggml_type"]))
                for t in info_yarn["tensors"]
            )
            self.assertGreaterEqual(os.path.getsize(gguf_yarn) - info_yarn["data_offset"], max_end)

    def test_moe_qwen3moe_keys_dims_and_stacked_expert_weights(self):
        cfg = _make_cfg(
            num_experts=4,
            num_experts_per_tok=2,
            max_pos=64,
            scaling_factor=4.0,
            scaling_type="yarn",
            original_max=16,
        )
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path, info, weights = self._export(tmp, cfg, quant="f16")
            kv = info["kv"]
            names = set(info["tensor_names"])
            tmap = {t["name"]: t for t in info["tensors"]}

            self.assertEqual(kv["general.architecture"], "qwen3moe")
            self.assertEqual(kv["qwen3moe.expert_count"], 4)
            self.assertEqual(kv["qwen3moe.expert_used_count"], 2)
            self.assertEqual(kv["qwen3moe.expert_feed_forward_length"], 32)
            self.assertEqual(kv["qwen3moe.rope.scaling.type"], "yarn")
            self.assertEqual(kv["qwen3moe.rope.scaling.original_context_length"], 16)
            self.assertAlmostEqual(kv["qwen3moe.rope.scaling.yarn_attn_factor"], 0.1 * math.log(4.0) + 1.0, places=5)
            self.assertNotIn("qwen3.expert_count", kv)
            self.assertNotIn("qwen3moe.rope.scaling.yarn_log_multiplier", kv)

            # Dimensiones GGUF invertidas: router [n_expert, hidden] -> (hidden, n_expert).
            self.assertEqual(tmap["blk.0.ffn_gate_inp.weight"]["dims"], (16, 4))
            self.assertEqual(tmap["blk.0.ffn_gate_exps.weight"]["dims"], (16, 32, 4))
            self.assertEqual(tmap["blk.0.ffn_up_exps.weight"]["dims"], (16, 32, 4))
            self.assertEqual(tmap["blk.0.ffn_down_exps.weight"]["dims"], (32, 16, 4))
            self.assertEqual(tmap["blk.0.attn_q_norm.weight"]["dims"], (4,))
            self.assertEqual(tmap["blk.0.ffn_norm.weight"]["type_name"], "F32")

            for i in range(2):
                self.assertIn(f"blk.{i}.ffn_gate_inp.weight", names)
                self.assertIn(f"blk.{i}.ffn_gate_exps.weight", names)
                self.assertIn(f"blk.{i}.ffn_up_exps.weight", names)
                self.assertIn(f"blk.{i}.ffn_down_exps.weight", names)
                self.assertNotIn(f"blk.{i}.ffn_gate.weight", names)
                self.assertNotIn(f"blk.{i}.ffn_up.weight", names)
                self.assertNotIn(f"blk.{i}.ffn_down.weight", names)

                p = f"layers.{i}."
                np.testing.assert_array_equal(
                    _read_f16_tensor(gguf_path, info, f"blk.{i}.ffn_gate_inp.weight"),
                    weights[p + "mlp.gate.weight"],
                )
                expected_gate = np.stack(
                    [weights[f"{p}mlp.experts.{e}.gate_proj.weight"] for e in range(4)], axis=0
                )
                expected_up = np.stack(
                    [weights[f"{p}mlp.experts.{e}.up_proj.weight"] for e in range(4)], axis=0
                )
                expected_down = np.stack(
                    [weights[f"{p}mlp.experts.{e}.down_proj.weight"] for e in range(4)], axis=0
                )
                np.testing.assert_array_equal(
                    _read_f16_tensor(gguf_path, info, f"blk.{i}.ffn_gate_exps.weight"), expected_gate
                )
                np.testing.assert_array_equal(
                    _read_f16_tensor(gguf_path, info, f"blk.{i}.ffn_up_exps.weight"), expected_up
                )
                np.testing.assert_array_equal(
                    _read_f16_tensor(gguf_path, info, f"blk.{i}.ffn_down_exps.weight"), expected_down
                )

            max_end = max(
                int(t["offset"])
                + export_gguf._ggml_tensor_nbytes(int(np.prod(t["dims"])), int(t["ggml_type"]))
                for t in info["tensors"]
            )
            self.assertGreaterEqual(os.path.getsize(gguf_path) - info["data_offset"], max_end)

    def test_moe_quant_q8_0_and_q4_0_types_and_file_type(self):
        cfg = _make_cfg(num_experts=4, num_experts_per_tok=1, max_pos=32)
        with tempfile.TemporaryDirectory() as tmp:
            _, info_q8, _ = self._export(tmp, cfg, quant="q8_0")
            tmap_q8 = {t["name"]: t for t in info_q8["tensors"]}
            self.assertEqual(info_q8["kv"]["general.file_type"], 7)
            self.assertEqual(info_q8["kv"]["general.architecture"], "qwen3moe")
            self.assertEqual(tmap_q8["blk.0.ffn_down_exps.weight"]["type_name"], "Q8_0")
            # gate/up exps tienen última dim hidden=16 (no múltiplo de 32) -> fallback F16.
            self.assertEqual(tmap_q8["blk.0.ffn_gate_exps.weight"]["type_name"], "F16")
            self.assertEqual(tmap_q8["blk.0.ffn_up_exps.weight"]["type_name"], "F16")

            _, info_q4, _ = self._export(tmp, cfg, quant="q4_0")
            tmap_q4 = {t["name"]: t for t in info_q4["tensors"]}
            self.assertEqual(info_q4["kv"]["general.file_type"], 2)
            self.assertEqual(tmap_q4["blk.0.ffn_down_exps.weight"]["type_name"], "Q4_0")
            self.assertEqual(tmap_q4["blk.0.ffn_gate_exps.weight"]["type_name"], "F16")
            down = tmap_q4["blk.0.ffn_down_exps.weight"]
            self.assertEqual(
                export_gguf._ggml_tensor_nbytes(int(np.prod(down["dims"])), down["ggml_type"]),
                (4 * 16 * 32 // 32) * 18,
            )

    def test_moe_without_qk_norm_raises_clear_error(self):
        cfg = _make_cfg(num_experts=4, num_experts_per_tok=2, use_qk_norm=False)
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            _write_tokenizer(tok_path)
            pt_path = os.path.join(tmp, "moe_no_qk.pt")
            merge_models.write_pt_without_torch(pt_path, cfg, _make_weights(cfg, seed=5))
            gguf_path = os.path.join(tmp, "moe_no_qk.gguf")
            with self.assertRaises(ValueError) as ctx:
                export_gguf.export_gguf(pt_path, tok_path, gguf_path, quant="f16")
            msg = str(ctx.exception)
            self.assertIn("use_qk_norm", msg)
            self.assertIn("MoE", msg)
            self.assertFalse(os.path.exists(gguf_path))

    def test_export_validation_for_rope_and_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = os.path.join(tmp, "tokenizer.json")
            _write_tokenizer(tok_path)
            cases = [
                (_make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="yarn", original_max=0), "original_max_position_embeddings"),
                (_make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="yarn", original_max=-8), "original_max_position_embeddings"),
                (_make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="yarn", original_max=True), "original_max_position_embeddings"),
                (_make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="yarn", original_max="16"), "original_max_position_embeddings"),
                (_make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="ntk"), "rope_scaling_type"),
                (_make_cfg(num_experts=4, num_experts_per_tok=5, max_pos=32), "num_experts_per_tok"),
            ]
            for idx, (cfg, needle) in enumerate(cases):
                pt_path = os.path.join(tmp, f"case_{idx}.pt")
                merge_models.write_pt_without_torch(pt_path, cfg, _make_weights(cfg, seed=30 + idx))
                out_path = os.path.join(tmp, f"case_{idx}.gguf")
                with self.assertRaises(ValueError) as ctx:
                    export_gguf.export_gguf(pt_path, tok_path, out_path, quant="f16")
                self.assertIn(needle, str(ctx.exception))
                self.assertFalse(os.path.exists(out_path))

            cfg_bad_factor = _make_cfg(max_pos=64, scaling_factor=0.5, scaling_type="yarn")
            pt_bad = os.path.join(tmp, "bad_factor.pt")
            merge_models.write_pt_without_torch(pt_bad, cfg_bad_factor, _make_weights(cfg_bad_factor, seed=40))
            with self.assertRaises(ValueError):
                export_gguf.export_gguf(pt_bad, tok_path, os.path.join(tmp, "bad_factor.gguf"), quant="f16")


if __name__ == "__main__":
    unittest.main()
