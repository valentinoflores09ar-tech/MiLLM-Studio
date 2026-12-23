"""Tests Fase 4 (v3.0): YaRN con original_max_position_embeddings, MoE+YaRN+KV int8 y recetas."""

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from millm_studio import merge_models
from millm_studio.chat_cli import NumPyChatBackend
from millm_studio.numpy_engine import NumPyMiLLM, _precompute_rope

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_cfg(
    *,
    num_experts: int = 0,
    num_experts_per_tok: int = 2,
    max_pos: int = 64,
    scaling_factor: float = 1.0,
    scaling_type: str = "linear",
) -> dict:
    return {
        "vocab_size": 32,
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
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_aux_loss_weight": 0.01,
    }


def _make_weights(cfg: dict, seed: int = 17) -> dict:
    rng = np.random.default_rng(seed)
    v = int(cfg["vocab_size"])
    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = h // nh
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


def _run_recipe(script: str, tmp: str, extra_args: list):
    return subprocess.run(
        [sys.executable, "-B", script, "--work_dir", tmp, "--dry_run", *extra_args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


class TestPhase4YarnOriginalCtxAndMoE(unittest.TestCase):
    def test_yarn_original_max_position_embeddings_engine_checkpoint_and_kv8(self):
        cfg = _make_cfg(max_pos=64, scaling_factor=4.0, scaling_type="yarn")
        cfg["original_max_position_embeddings"] = 8
        weights = _make_weights(cfg, seed=51)

        model = NumPyMiLLM(cfg, weights, quant="fp32", kv_int8=False)
        self.assertEqual(model.original_max_position_embeddings, 8)
        self.assertEqual(model.rope_scaling_type, "yarn")
        cos8, sin8 = _precompute_rope(
            4, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn", original_max_position_embeddings=8
        )
        np.testing.assert_allclose(model.cos, cos8, atol=1e-7)
        np.testing.assert_allclose(model.sin, sin8, atol=1e-7)

        default_cfg = {k: v for k, v in cfg.items() if k != "original_max_position_embeddings"}
        model_default = NumPyMiLLM(default_cfg, weights, quant="fp32")
        self.assertIsNone(model_default.original_max_position_embeddings)
        cos_fb, sin_fb = _precompute_rope(4, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn")
        np.testing.assert_allclose(model_default.cos, cos_fb, atol=1e-7)
        np.testing.assert_allclose(model_default.sin, sin_fb, atol=1e-7)
        # original=8 != fallback max_pos/factor=16: los ángulos deben diferir.
        self.assertFalse(np.allclose(model.cos, model_default.cos))

        ids = [1, 4, 7, 9, 12]
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "yarn_orig.pt")
            merge_models.write_pt_without_torch(pt_path, cfg, weights)

            loaded_kv8, loaded_cfg = NumPyMiLLM.from_checkpoint(pt_path, quant="fp32", kv_int8=True)
            self.assertEqual(loaded_cfg["original_max_position_embeddings"], 8)
            self.assertEqual(loaded_kv8.original_max_position_embeddings, 8)
            np.testing.assert_allclose(loaded_kv8.cos, cos8, atol=1e-7)

            loaded_fp, _ = NumPyMiLLM.from_checkpoint(pt_path, quant="fp32", kv_int8=False)
            logits_fp = loaded_fp.forward_all_logits(ids)
            logits_kv8 = loaded_kv8.forward_all_logits(ids)
            self.assertEqual(logits_kv8.shape, (len(ids), 32))
            self.assertTrue(np.isfinite(logits_kv8).all())
            np.testing.assert_allclose(logits_kv8, logits_fp, atol=2e-2)
            self.assertLess(loaded_kv8.kv_cache_bytes(), loaded_fp.kv_cache_bytes() * 0.5)

            gen_a = loaded_kv8.generate([1, 4, 7], max_new_tokens=4, temperature=0.0, eos_token_ids=())
            gen_b = loaded_kv8.generate([1, 4, 7], max_new_tokens=4, temperature=0.0, eos_token_ids=())
            self.assertEqual(gen_a, gen_b)
            self.assertEqual(len(gen_a), 7)

        for bad in (0, -4, True, 2.5, "8"):
            with self.assertRaises(ValueError):
                NumPyMiLLM({**cfg, "original_max_position_embeddings": bad}, weights, quant="fp32")

    def test_moe_yarn_original_ctx_kv8_and_numpy_chat_backend(self):
        cfg = _make_cfg(
            num_experts=4,
            num_experts_per_tok=2,
            max_pos=64,
            scaling_factor=4.0,
            scaling_type="yarn",
        )
        cfg["original_max_position_embeddings"] = 8
        weights = _make_weights(cfg, seed=61)

        m_fp = NumPyMiLLM(cfg, weights, quant="fp32", kv_int8=False)
        m_kv8 = NumPyMiLLM(cfg, weights, quant="fp32", kv_int8=True)
        self.assertEqual(m_fp.num_experts, 4)
        self.assertEqual(m_fp.num_experts_per_tok, 2)
        self.assertEqual(m_fp.original_max_position_embeddings, 8)
        self.assertEqual(m_kv8.rope_scaling_type, "yarn")

        ids = [1, 3, 5, 7]
        logits_fp = m_fp.forward_all_logits(ids)
        logits_kv8 = m_kv8.forward_all_logits(ids)
        self.assertEqual(logits_fp.shape, (4, 32))
        self.assertTrue(np.isfinite(logits_kv8).all())
        np.testing.assert_allclose(logits_kv8, logits_fp, atol=2e-2)

        out_a = m_kv8.generate([1, 3, 5], max_new_tokens=4, temperature=0.0, eos_token_ids=())
        out_b = m_kv8.generate([1, 3, 5], max_new_tokens=4, temperature=0.0, eos_token_ids=())
        self.assertEqual(out_a, out_b)
        self.assertEqual(len(out_a), 7)

        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "moe_yarn_orig.pt")
            merge_models.write_pt_without_torch(pt_path, cfg, weights)
            if HAS_TOKENIZERS:
                _write_minimal_tokenizer(os.path.join(tmp, "tokenizer.json"), vocab_size=32)
                backend = NumPyChatBackend(tmp, ckpt_name="moe_yarn_orig.pt", use_int8=False, kv_int8=True)
                self.assertEqual(backend.backend_label, "NUMPY fp32+kv8")
                self.assertEqual(backend.model.original_max_position_embeddings, 8)
                self.assertEqual(backend.model.num_experts, 4)
                from millm_studio.chat_cli import ChatSettings

                txt, n_toks, _sec = backend.reply("abc", ChatSettings(max_new_tokens=4, temperature=0.0))
                self.assertIsInstance(txt, str)
                self.assertGreaterEqual(n_toks, 1)

    def test_recipes_original_max_flag_dry_run_and_validation(self):
        r41 = os.path.join(REPO_ROOT, "training_scripts", "41_pretrain_moe_compacto_es.py")
        r42 = os.path.join(REPO_ROOT, "training_scripts", "42_contexto_largo_yarn_16k.py")
        with tempfile.TemporaryDirectory() as tmp:
            p42 = _run_recipe(r42, tmp, ["--preset", "150m", "--original_max_position_embeddings", "1024"])
            self.assertEqual(p42.returncode, 0, p42.stdout + "\n" + p42.stderr)
            self.assertIn("--original_max_position_embeddings 1024", p42.stdout)
            self.assertIn("--rope_scaling_type yarn", p42.stdout)
            self.assertEqual(os.listdir(tmp), [])

            p41 = _run_recipe(r41, tmp, ["--preset", "400m", "--original_max_position_embeddings", "512"])
            self.assertEqual(p41.returncode, 0, p41.stdout + "\n" + p41.stderr)
            self.assertIn("--original_max_position_embeddings 512", p41.stdout)
            self.assertIn("--num_experts 8", p41.stdout)
            self.assertEqual(os.listdir(tmp), [])

            p42_default = _run_recipe(r42, tmp, ["--preset", "150m"])
            self.assertEqual(p42_default.returncode, 0, p42_default.stdout + "\n" + p42_default.stderr)
            self.assertNotIn("--original_max_position_embeddings", p42_default.stdout)
            self.assertEqual(os.listdir(tmp), [])

            p41_default = _run_recipe(r41, tmp, ["--preset", "400m"])
            self.assertEqual(p41_default.returncode, 0, p41_default.stdout + "\n" + p41_default.stderr)
            self.assertNotIn("--original_max_position_embeddings", p41_default.stdout)
            self.assertEqual(os.listdir(tmp), [])

            for script, extra in ((r42, ["--preset", "150m"]), (r41, ["--preset", "400m"])):
                bad = _run_recipe(script, tmp, [*extra, "--original_max_position_embeddings", "0"])
                self.assertNotEqual(bad.returncode, 0, bad.stdout + "\n" + bad.stderr)
                self.assertIn("original_max_position_embeddings", bad.stdout + bad.stderr)
                self.assertEqual(os.listdir(tmp), [])

    def test_pretrain_help_has_original_max_position_embeddings_flag(self):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", "pretrain", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        self.assertIn("--original_max_position_embeddings", proc.stdout)


@unittest.skipUnless(HAS_TORCH, "PyTorch no instalado localmente (corre en Colab)")
class TestPhase4PyTorchOriginalCtxAndCpuPaths(unittest.TestCase):
    def test_model_config_precompute_yarn_original_and_from_checkpoint_override(self):
        import torch
        from millm_studio.model import MiLLM, MiLLMConfig, precompute_rope

        base = {
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 32,
            "max_position_embeddings": 64,
            "rope_scaling_factor": 4.0,
            "rope_scaling_type": "yarn",
        }
        default_cfg = MiLLMConfig(**base)
        self.assertIsNone(default_cfg.original_max_position_embeddings)

        cfg = MiLLMConfig(**{**base, "original_max_position_embeddings": 8})
        self.assertEqual(cfg.original_max_position_embeddings, 8)
        self.assertEqual(cfg.to_dict()["original_max_position_embeddings"], 8)
        for bad in (0, -1, True, 2.0, "8"):
            with self.assertRaises(ValueError):
                MiLLMConfig(**{**base, "original_max_position_embeddings": bad})

        torch.manual_seed(7)
        model = MiLLM(cfg).eval()
        exp_cos8, exp_sin8 = precompute_rope(
            4, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn", original_max_position_embeddings=8
        )
        np.testing.assert_allclose(model.rope_cos.numpy(), exp_cos8.numpy(), atol=1e-6)
        np.testing.assert_allclose(model.rope_sin.numpy(), exp_sin8.numpy(), atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "yarn_orig_pt.pt")
            torch.save(
                {
                    "config": cfg.to_dict(),
                    "model": {k: v.half() for k, v in model.state_dict().items()},
                },
                pt_path,
            )
            loaded, loaded_cfg = MiLLM.from_checkpoint(pt_path, device="cpu")
            self.assertEqual(loaded_cfg.original_max_position_embeddings, 8)
            np.testing.assert_allclose(loaded.rope_cos.numpy(), exp_cos8.numpy(), atol=1e-6)

            loaded16, loaded16_cfg = MiLLM.from_checkpoint(
                pt_path, device="cpu", original_max_position_embeddings=16
            )
            self.assertEqual(loaded16_cfg.original_max_position_embeddings, 16)
            self.assertEqual(loaded16.cfg.original_max_position_embeddings, 16)
            exp_cos16, _ = precompute_rope(
                4, 64, 10000.0, scaling_factor=4.0, scaling_type="yarn", original_max_position_embeddings=16
            )
            np.testing.assert_allclose(loaded16.rope_cos.numpy(), exp_cos16.numpy(), atol=1e-6)

    def test_evaluate_val_cpu_safe_wrapper_and_cpu_pretrain_smoke_moe_yarn(self):
        import torch
        from millm_studio import train_pretrain

        calls = {}

        def fake_eval(model, val_tokens, seq_len, device, amp_dtype, **kwargs):
            with torch.amp.autocast("cuda", dtype=torch.float32, enabled=(device == "cuda")):
                calls["ok"] = True
            return {"val_loss": 0.0}

        orig_autocast = torch.amp.autocast
        res = train_pretrain._evaluate_val_torch_cpu_safe(
            fake_eval, "cpu", None, [1, 2, 3], 8, "cpu", torch.float32
        )
        self.assertEqual(res["val_loss"], 0.0)
        self.assertTrue(calls.get("ok"))
        self.assertIs(torch.amp.autocast, orig_autocast)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir, exist_ok=True)
            tokens = (np.arange(64, dtype=np.uint16) % 32).astype(np.uint16)
            tokens.tofile(os.path.join(data_dir, "pretrain_tokens.bin"))
            (tokens % 32).astype(np.uint16).tofile(os.path.join(data_dir, "val_tokens.bin"))
            metrics_out = os.path.join(tmp, "out", "metrics.jsonl")
            argv = [
                "--work_dir", tmp,
                "--optimizer", "adamw",
                "--use_qk_norm", "1",
                "--z_loss", "0.0",
                "--vocab_size", "32",
                "--hidden_size", "16",
                "--num_layers", "1",
                "--num_heads", "4",
                "--num_kv_heads", "2",
                "--intermediate_size", "32",
                "--seq_len", "8",
                "--batch_size", "1",
                "--grad_accum", "1",
                "--lr", "0.001",
                "--min_lr", "0.0001",
                "--warmup_steps", "1",
                "--target_steps", "1",
                "--total_steps", "1",
                "--save_every", "1",
                "--log_every", "1",
                "--eval_every", "1",
                "--eval_blocks", "1",
                "--num_experts", "2",
                "--num_experts_per_tok", "1",
                "--moe_aux_loss_weight", "0.01",
                "--rope_scaling_type", "yarn",
                "--rope_scaling_factor", "2.0",
                "--rope_theta", "10000.0",
                "--original_max_position_embeddings", "4",
                "--dtype", "auto",
                "--chunk_mb", "0",
                "--metrics_out", metrics_out,
            ]
            orig_is_available = torch.cuda.is_available
            torch.cuda.is_available = lambda: False
            try:
                train_pretrain.main(argv)
            finally:
                torch.cuda.is_available = orig_is_available

            out_pt = os.path.join(tmp, "out", "millm_pretrain_fp16.pt")
            self.assertTrue(os.path.isfile(out_pt))
            np_model, cfg = NumPyMiLLM.from_checkpoint(out_pt, quant="fp32", kv_int8=False)
            self.assertEqual(cfg["num_experts"], 2)
            self.assertEqual(cfg["num_experts_per_tok"], 1)
            self.assertEqual(cfg["rope_scaling_type"], "yarn")
            self.assertAlmostEqual(cfg["rope_scaling_factor"], 2.0, places=6)
            self.assertEqual(cfg["original_max_position_embeddings"], 4)
            self.assertEqual(cfg["max_position_embeddings"], 8)
            logits = np_model.forward_all_logits([1, 2, 3])
            self.assertEqual(logits.shape, (3, 32))
            self.assertTrue(np.isfinite(logits).all())

            with open(metrics_out, "r", encoding="utf-8") as fh:
                events = [json.loads(line)["event"] for line in fh if line.strip()]
            self.assertIn("train", events)
            self.assertIn("val", events)


if __name__ == "__main__":
    unittest.main()
