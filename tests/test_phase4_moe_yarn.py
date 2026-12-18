"""Tests unitarios para Fase 4 (v3.0): SparseMoE, YaRN RoPE, KV-cache int8 y recetas 41-42."""

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from millm_studio import merge_models, safetensors_io
from millm_studio.chat_cli import NumPyChatBackend
from millm_studio.numpy_engine import NumPyMiLLM, _QuantKVCache, _precompute_rope

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_dense_cfg(
    vocab_size: int = 32,
    max_pos: int = 32,
    scaling_factor: float = 1.0,
    scaling_type: str = "linear",
) -> dict:
    return {
        "vocab_size": vocab_size,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "max_position_embeddings": max_pos,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": True,
        "z_loss_weight": 1e-4,
        "rope_scaling_factor": scaling_factor,
        "rope_scaling_type": scaling_type,
    }


def _make_moe_cfg(
    vocab_size: int = 32,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    max_pos: int = 32,
    scaling_factor: float = 1.0,
    scaling_type: str = "linear",
) -> dict:
    cfg = _make_dense_cfg(
        vocab_size=vocab_size,
        max_pos=max_pos,
        scaling_factor=scaling_factor,
        scaling_type=scaling_type,
    )
    cfg.update(
        {
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_aux_loss_weight": 0.01,
        }
    )
    return cfg


def _make_weights(cfg: dict, seed: int = 17) -> dict:
    rng = np.random.default_rng(seed)
    v = cfg["vocab_size"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = h // nh
    use_qk = bool(cfg.get("use_qk_norm", True))
    num_experts = int(cfg.get("num_experts", 0))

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


def _write_minimal_tokenizer(path: str, vocab_size: int = 32) -> None:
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


class TestPhase4NumPyYarnKvInt8AndMoE(unittest.TestCase):
    def test_yarn_rope_math_mscale_and_validation(self):
        c_lin, s_lin = _precompute_rope(16, 64, 10000.0, scaling_factor=4.0, scaling_type="linear")
        c_yarn, s_yarn = _precompute_rope(16, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn")

        self.assertEqual(c_yarn.shape, (64, 16))
        self.assertEqual(s_yarn.shape, (64, 16))
        expected_mscale = 0.1 * math.log(4.0) + 1.0
        # En t=0 los angulos son 0 => cos=mscale, sin=0
        np.testing.assert_allclose(c_yarn[0], expected_mscale, atol=1e-6)
        np.testing.assert_allclose(s_yarn[0], 0.0, atol=1e-6)
        # Norma de pares (cos, sin) == mscale en YaRN cuando factor > 1
        norms = np.sqrt(c_yarn[:, 0] ** 2 + s_yarn[:, 0] ** 2)
        np.testing.assert_allclose(norms, expected_mscale, atol=1e-5)
        self.assertFalse(np.allclose(c_lin, c_yarn))

        # Con scaling_factor=1.0, linear y yarn coinciden exactamente
        c_y1, s_y1 = _precompute_rope(16, 32, 10000.0, scaling_factor=1.0, scaling_type="yarn")
        c_l1, s_l1 = _precompute_rope(16, 32, 10000.0, scaling_factor=1.0, scaling_type="linear")
        np.testing.assert_allclose(c_y1, c_l1, atol=1e-7)
        np.testing.assert_allclose(s_y1, s_l1, atol=1e-7)

        for bad_type in ("ntk", "", "YARN"):
            with self.assertRaises(ValueError):
                _precompute_rope(8, 16, 10000.0, scaling_factor=2.0, scaling_type=bad_type)
        with self.assertRaises(ValueError):
            _precompute_rope(8, 16, 10000.0, scaling_factor=2.0, scaling_type="yarn", original_max_position_embeddings=0)

    def test_quant_kv_cache_memory_and_zero_vector_safety(self):
        cache = _QuantKVCache(n_kv_heads=2, max_len=128, head_dim=32)
        # int8 (1 B) + float16 scale (2 B/32) < 35% de float32 (4 B)
        fp32_bytes = 2 * 128 * 32 * 4
        self.assertLess(cache.nbytes, fp32_bytes * 0.35)
        self.assertEqual(cache.q8.dtype, np.int8)
        self.assertEqual(cache.scales.dtype, np.float16)

        zeros = np.zeros((2, 3, 32), dtype=np.float32)
        cache.write(0, 3, zeros)
        deq_zero = cache.read(3)
        self.assertTrue(np.isfinite(deq_zero).all())
        np.testing.assert_array_equal(deq_zero, zeros)

        rng = np.random.default_rng(9)
        vals = rng.normal(0.0, 2.5, size=(2, 4, 32)).astype(np.float32)
        cache.write(3, 7, vals)
        deq_vals = cache.read(7)[:, 3:7, :]
        self.assertTrue(np.isfinite(deq_vals).all())
        np.testing.assert_allclose(deq_vals, vals, atol=0.08)

    def test_numpy_engine_kv_int8_and_yarn_coherence(self):
        cfg = _make_dense_cfg(vocab_size=32, max_pos=64, scaling_factor=4.0, scaling_type="yarn")
        weights = _make_weights(cfg, seed=21)
        m_fp = NumPyMiLLM(cfg, weights, quant="fp32", kv_int8=False)
        m_kv8 = NumPyMiLLM(cfg, weights, quant="fp32", kv_int8=True)

        self.assertLess(m_kv8.kv_cache_bytes(), m_fp.kv_cache_bytes() * 0.45)

        logits_fp = m_fp.forward_all_logits([1, 4, 7, 9, 12])
        logits_kv8 = m_kv8.forward_all_logits([1, 4, 7, 9, 12])
        self.assertEqual(logits_fp.shape, logits_kv8.shape)
        self.assertTrue(np.isfinite(logits_kv8).all())
        np.testing.assert_allclose(logits_kv8, logits_fp, atol=2e-2)

        gen_fp = m_fp.generate([1, 4, 7], max_new_tokens=5, temperature=0.0, eos_token_ids=())
        gen_kv8 = m_kv8.generate([1, 4, 7], max_new_tokens=5, temperature=0.0, eos_token_ids=())
        self.assertEqual(len(gen_fp), 8)
        self.assertEqual(len(gen_kv8), 8)

    def test_numpy_engine_sparse_moe_pt_and_safetensors(self):
        cfg = _make_moe_cfg(vocab_size=32, num_experts=4, num_experts_per_tok=2, max_pos=32)
        weights = _make_weights(cfg, seed=33)

        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "moe.pt")
            sf_path = os.path.join(tmp, "moe.safetensors")
            merge_models.write_pt_without_torch(pt_path, cfg, weights)
            safetensors_io.save_safetensors(sf_path, weights, config=cfg, dtype="f16")

            m_pt, _ = NumPyMiLLM.from_checkpoint(pt_path, quant="fp32", kv_int8=True)
            m_sf, _ = NumPyMiLLM.from_checkpoint(sf_path, quant="fp32", kv_int8=False)

            self.assertEqual(m_pt.num_experts, 4)
            self.assertEqual(m_pt.num_experts_per_tok, 2)
            self.assertEqual(m_pt.param_count(), m_sf.param_count())

            logits_pt = m_pt.forward_all_logits([1, 3, 5, 7])
            logits_sf = m_sf.forward_all_logits([1, 3, 5, 7])
            self.assertEqual(logits_pt.shape, (4, 32))
            self.assertTrue(np.isfinite(logits_pt).all())
            np.testing.assert_allclose(logits_pt, logits_sf, atol=2e-2)

            out1 = m_sf.generate([1, 3, 5], max_new_tokens=4, temperature=0.0, eos_token_ids=())
            out2 = m_sf.generate([1, 3, 5], max_new_tokens=4, temperature=0.0, eos_token_ids=())
            self.assertEqual(out1, out2)
            self.assertEqual(len(out1), 7)

            with self.assertRaises(ValueError):
                NumPyMiLLM({**cfg, "num_experts": 2, "num_experts_per_tok": 3}, weights)

            if HAS_TOKENIZERS:
                _write_minimal_tokenizer(os.path.join(tmp, "tokenizer.json"), vocab_size=32)
                backend = NumPyChatBackend(tmp, ckpt_name="moe.safetensors", use_int8=False, kv_int8=True)
                self.assertIn("kv8", backend.backend_label)
                from millm_studio.chat_cli import ChatSettings

                txt, n_toks, _sec = backend.reply("abc", ChatSettings(max_new_tokens=4, temperature=0.0))
                self.assertIsInstance(txt, str)
                self.assertGreaterEqual(n_toks, 1)


class TestPhase4CLIAndRecipes41To42(unittest.TestCase):
    def test_cli_helps_include_phase4_flags(self):
        pre = subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", "pretrain", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        for flag in ("--num_experts", "--num_experts_per_tok", "--moe_aux_loss_weight", "--rope_scaling_type"):
            self.assertIn(flag, pre.stdout)

        chat = subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", "chat", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        self.assertIn("--kv-int8", chat.stdout)

    def test_recipes_41_and_42_dry_run_and_flags(self):
        r41 = os.path.join(REPO_ROOT, "training_scripts", "41_pretrain_moe_compacto_es.py")
        r42 = os.path.join(REPO_ROOT, "training_scripts", "42_contexto_largo_yarn_16k.py")
        with tempfile.TemporaryDirectory() as tmp:
            p41 = subprocess.run(
                [sys.executable, "-B", r41, "--work_dir", tmp, "--preset", "400m", "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p41.returncode, 0, p41.stdout + "\n" + p41.stderr)
            self.assertIn("--num_experts 8", p41.stdout)
            self.assertIn("--num_experts_per_tok 2", p41.stdout)
            self.assertIn("--moe_aux_loss_weight 0.01", p41.stdout)
            self.assertEqual(os.listdir(tmp), [])

            p42 = subprocess.run(
                [sys.executable, "-B", r42, "--work_dir", tmp, "--preset", "150m", "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(p42.returncode, 0, p42.stdout + "\n" + p42.stderr)
            self.assertIn("--rope_scaling_type yarn", p42.stdout)
            self.assertIn("--rope_scaling_factor 16.0", p42.stdout)
            self.assertIn("--seq_len 16384", p42.stdout)
            self.assertEqual(os.listdir(tmp), [])


@unittest.skipUnless(HAS_TORCH, "PyTorch no instalado localmente (corre en Colab)")
class TestPhase4PyTorchParityAndBackward(unittest.TestCase):
    def test_pytorch_sparse_moe_yarn_checkpoint_and_numpy_parity(self):
        import torch
        from millm_studio.model import MiLLM, MiLLMConfig, SparseMoE, precompute_rope

        # 1. Config retrocompatible y validaciones
        base_cfg = MiLLMConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
        )
        self.assertEqual(base_cfg.num_experts, 0)
        self.assertEqual(base_cfg.rope_scaling_type, "linear")
        with self.assertRaises(ValueError):
            MiLLMConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, intermediate_size=32, num_experts=2, num_experts_per_tok=3)
        with self.assertRaises(ValueError):
            MiLLMConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, intermediate_size=32, rope_scaling_type="bad")

        # 2. Paridad precompute_rope YaRN PyTorch vs NumPy
        pt_cos, pt_sin = precompute_rope(16, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn")
        np_cos, np_sin = _precompute_rope(16, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn")
        np.testing.assert_allclose(pt_cos.numpy(), np_cos, atol=1e-6)
        np.testing.assert_allclose(pt_sin.numpy(), np_sin, atol=1e-6)

        # 3. SparseMoE forward/backward + gradient checkpointing
        moe_cfg = MiLLMConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
            rope_scaling_factor=2.0,
            rope_scaling_type="yarn",
            num_experts=4,
            num_experts_per_tok=2,
            moe_aux_loss_weight=0.05,
        )
        model = MiLLM(moe_cfg)
        self.assertIsInstance(model.layers[0].mlp, SparseMoE)
        model.gradient_checkpointing = True
        model.train()
        x = torch.randint(0, 32, (2, 8))
        logits, loss, _ = model(x, labels=x)
        self.assertEqual(logits.shape, (2, 8, 32))
        self.assertIsNotNone(model.last_aux_loss)
        loss.backward()
        self.assertIsNotNone(model.layers[0].mlp.gate.weight.grad)

        # 4. Guardado y carga roundtrip PyTorch + paridad con NumPyMiLLM
        model.eval()
        model.gradient_checkpointing = False
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_pt = os.path.join(tmp, "moe_yarn.pt")
            torch.save(
                {"config": moe_cfg.to_dict(), "model": {k: v.half() for k, v in model.state_dict().items()}},
                ckpt_pt,
            )
            reloaded_pt, _ = MiLLM.from_checkpoint(ckpt_pt, device="cpu")
            reloaded_pt = reloaded_pt.float().eval()
            np_model, _ = NumPyMiLLM.from_checkpoint(ckpt_pt, quant="fp32", kv_int8=False)

            ids = [1, 4, 8, 12, 16]
            with torch.no_grad():
                t_logits, _, _ = reloaded_pt(torch.tensor([ids], dtype=torch.long))
            n_logits = np_model.forward_all_logits(ids)
            np.testing.assert_allclose(n_logits, t_logits[0].numpy(), atol=2e-2)


if __name__ == "__main__":
    unittest.main()
