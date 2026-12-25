"""Tests unitarios y de integración (100 % NumPy, sin requerir PyTorch local) para:
1. `millm_studio.model_expansion` (Block Expansion identidad exacta + Sparse MoE Upcycling).
2. `millm_studio.steering` (Abliteración Direccional Multi-Rango ARA + proyección ortogonal + KL).
3. Recetas `48` y `49` (`--dry_run` limpio y ejecución real sobre checkpoints sintéticos).
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, Tuple

import numpy as np

from millm_studio.model_expansion import (
    count_unique_state_params,
    expand_millm_blocks_numpy,
    main as expand_cli_main,
    upcycle_millm_to_moe_numpy,
)
from millm_studio.numpy_engine import NumPyMiLLM
from millm_studio.safetensors_io import inspect_safetensors_header, load_safetensors, save_safetensors
from millm_studio.steering import (
    main as steer_cli_main,
    orthonormalize_directions,
    project_weight_matrix_numpy,
    steer_millm_checkpoint_numpy,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "training_scripts")


def _make_tiny_millm_state(seed: int = 123) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cfg = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": True,
        "num_experts": 0,
        "num_experts_per_tok": 2,
    }
    h = cfg["hidden_size"]
    v = cfg["vocab_size"]
    inter = cfg["intermediate_size"]
    head_dim = h // cfg["num_attention_heads"]
    kv_dim = cfg["num_key_value_heads"] * head_dim

    emb = (rng.standard_normal((v, h)) * 0.04).astype(np.float32)
    state: Dict[str, np.ndarray] = {
        "embed_tokens.weight": emb,
        "lm_head.weight": emb,
        "norm.weight": np.ones((h,), dtype=np.float32),
    }
    for idx in range(cfg["num_hidden_layers"]):
        p = f"layers.{idx}."
        state[f"{p}input_norm.weight"] = np.ones((h,), dtype=np.float32)
        state[f"{p}post_attn_norm.weight"] = np.ones((h,), dtype=np.float32)
        state[f"{p}attn.q_proj.weight"] = (rng.standard_normal((h, h)) * 0.05).astype(np.float32)
        state[f"{p}attn.k_proj.weight"] = (rng.standard_normal((kv_dim, h)) * 0.05).astype(np.float32)
        state[f"{p}attn.v_proj.weight"] = (rng.standard_normal((kv_dim, h)) * 0.05).astype(np.float32)
        state[f"{p}attn.o_proj.weight"] = (rng.standard_normal((h, h)) * 0.05).astype(np.float32)
        state[f"{p}attn.q_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        state[f"{p}attn.k_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        state[f"{p}mlp.gate_proj.weight"] = (rng.standard_normal((inter, h)) * 0.05).astype(np.float32)
        state[f"{p}mlp.up_proj.weight"] = (rng.standard_normal((inter, h)) * 0.05).astype(np.float32)
        state[f"{p}mlp.down_proj.weight"] = (rng.standard_normal((h, inter)) * 0.05).astype(np.float32)
    return cfg, state


class TestModelExpansionAndAbliterationMIT(unittest.TestCase):
    def test_block_expansion_preserves_exact_identity_logits_and_adds_params(self):
        cfg, state = _make_tiny_millm_state(seed=11)
        base_engine = NumPyMiLLM(cfg, state, quant="fp32")
        sample_tokens = [1, 7, 19, 23, 41, 12]
        logits_before = base_engine.forward_all_logits(sample_tokens)

        new_cfg, new_state, rep = expand_millm_blocks_numpy(cfg, state, add_layers=2)
        self.assertEqual(new_cfg["num_hidden_layers"], 6)
        self.assertEqual(rep["added_layers"], 2)
        self.assertGreater(rep["added_params"], 0)
        self.assertEqual(rep["expanded_params"], count_unique_state_params(new_state))

        expanded_engine = NumPyMiLLM(new_cfg, new_state, quant="fp32")
        logits_after = expanded_engine.forward_all_logits(sample_tokens)
        max_diff = float(np.max(np.abs(logits_before - logits_after)))
        self.assertLess(max_diff, 1e-6, f"Block expansion debe preservar identidad exacta al paso 0 (diff={max_diff})")

    def test_sparse_moe_upcycling_runs_cleanly_in_numpy_engine(self):
        cfg, state = _make_tiny_millm_state(seed=22)
        moe_cfg, moe_state, rep = upcycle_millm_to_moe_numpy(cfg, state, num_experts=4, top_k=2, jitter_std=0.0)
        self.assertEqual(moe_cfg["num_experts"], 4)
        self.assertGreater(rep["added_params"], 0)

        moe_engine = NumPyMiLLM(moe_cfg, moe_state, quant="fp32")
        logits = moe_engine.forward_all_logits([3, 14, 15, 9])
        self.assertEqual(logits.shape, (4, cfg["vocab_size"]))
        self.assertTrue(np.all(np.isfinite(logits)))

    def test_ara_orthogonal_projection_annihilates_target_subspace(self):
        rng = np.random.default_rng(99)
        w = rng.standard_normal((16, 24)).astype(np.float32)
        raw_dirs = rng.standard_normal((2, 16)).astype(np.float32)
        basis = orthonormalize_directions(raw_dirs, rank=2)

        w_abliterated = project_weight_matrix_numpy(w, basis, alpha=1.0)
        # U @ W' debe ser ~0 para todo vector de entrada
        residual_proj = basis @ w_abliterated
        self.assertLess(float(np.max(np.abs(residual_proj))), 1e-5)

    def test_end_to_end_cli_expand_and_steer_safetensors_without_torch(self):
        cfg, state = _make_tiny_millm_state(seed=55)
        with tempfile.TemporaryDirectory() as tmp:
            base_st = os.path.join(tmp, "base.safetensors")
            save_safetensors(base_st, state, config=cfg, dtype="f32")

            exp_dir = os.path.join(tmp, "expanded_out")
            rc_exp = expand_cli_main(
                [
                    "--base_model",
                    base_st,
                    "--strategy",
                    "block_expansion",
                    "--add_layers",
                    "2",
                    "--domain",
                    "ciberseguridad_defensiva",
                    "--goal",
                    "Auditoria OWASP y codigo Rust seguro",
                    "--dtype",
                    "f32",
                    "--out_dir",
                    exp_dir,
                ]
            )
            self.assertEqual(rc_exp, 0)
            exp_ckpt = os.path.join(exp_dir, "expanded_model.safetensors")
            self.assertTrue(os.path.isfile(exp_ckpt))
            self.assertTrue(os.path.isfile(os.path.join(exp_dir, "domain_seed_sft.jsonl")))
            with open(os.path.join(exp_dir, "expansion_report.json"), "r", encoding="utf-8") as fh:
                rep_json = json.load(fh)
            self.assertEqual(rep_json["added_layers"], 2)

            steered_st = os.path.join(tmp, "steered_abliterated.safetensors")
            dirs_st = os.path.join(tmp, "directions.safetensors")
            rc_st = steer_cli_main(
                [
                    "--ckpt",
                    exp_ckpt,
                    "--preset",
                    "abliterate",
                    "--alpha",
                    "1.0",
                    "--rank",
                    "2",
                    "--save_directions",
                    dirs_st,
                    "--dtype",
                    "f32",
                    "--out",
                    steered_st,
                ]
            )
            self.assertEqual(rc_st, 0)
            self.assertTrue(os.path.isfile(steered_st))
            self.assertTrue(os.path.isfile(dirs_st))

            dirs_info = inspect_safetensors_header(dirs_st)
            self.assertIn("layers.1.basis", dirs_info["tensor_names"])

            st_cfg, st_state = load_safetensors(steered_st)
            steered_engine = NumPyMiLLM(st_cfg, st_state, quant="fp32")
            gen_ids = steered_engine.generate([1, 5, 9], max_new_tokens=6, temperature=0.0)
            self.assertGreater(len(gen_ids), 3)

    def test_recipes_48_and_49_dry_run_leave_disk_clean(self):
        for script_name in (
            "48_expandir_y_especializar_modelo_es.py",
            "49_steering_abliteracion_es.py",
        ):
            script_path = os.path.join(SCRIPTS_DIR, script_name)
            with tempfile.TemporaryDirectory() as tmp:
                proc = subprocess.run(
                    [sys.executable, "-B", script_path, "--work_dir", tmp, "--dry_run"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
                self.assertEqual(os.listdir(tmp), [])


if __name__ == "__main__":
    unittest.main()
