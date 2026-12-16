import contextlib
import hashlib
import importlib.util
import io
import math
import os
import sys
import tempfile
import unittest

from millm_studio.colab_runner import reassemble_chunks
from millm_studio.merge_models import (
    linear_merge_arrays,
    main as merge_main,
    slerp_arrays,
    task_arithmetic_arrays,
    write_chunks,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _norm(vec):
    return math.sqrt(sum(x * x for x in vec))


def _angle(a, b):
    na = _norm(a)
    nb = _norm(b)
    cos_v = sum(x * y for x, y in zip(a, b)) / (na * nb)
    cos_v = max(-1.0, min(1.0, cos_v))
    return math.acos(cos_v)


class TestLazyImport(unittest.TestCase):
    def test_import_without_torch(self):
        if not HAS_TORCH:
            self.assertNotIn("torch", sys.modules)
        self.assertTrue(callable(linear_merge_arrays))
        self.assertTrue(callable(slerp_arrays))
        self.assertTrue(callable(task_arithmetic_arrays))


class TestLinearMergeArrays(unittest.TestCase):
    def test_equal_weights_default(self):
        merged = linear_merge_arrays([[1.0, 3.0, -2.0], [3.0, 5.0, 6.0]])
        self.assertEqual(len(merged), 3)
        for got, exp in zip(merged, [2.0, 4.0, 2.0]):
            self.assertAlmostEqual(got, exp, places=7)

    def test_custom_unnormalized_weights(self):
        merged = linear_merge_arrays(
            [[0.0, 10.0], [4.0, 2.0], [8.0, 6.0]],
            weights=[1.0, 2.0, 1.0],
        )
        # Normalized: [0.25, 0.50, 0.25] -> [0 + 2 + 2, 2.5 + 1.0 + 1.5] = [4.0, 5.0]
        for got, exp in zip(merged, [4.0, 5.0]):
            self.assertAlmostEqual(got, exp, places=7)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            linear_merge_arrays([])
        with self.assertRaises(ValueError):
            linear_merge_arrays([[], []])
        with self.assertRaises(ValueError):
            linear_merge_arrays([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            linear_merge_arrays([[1.0, 2.0], [3.0, 4.0]], weights=[1.0])
        with self.assertRaises(ValueError):
            linear_merge_arrays([[1.0, 2.0], [3.0, 4.0]], weights=[0.0, 0.0])
        with self.assertRaises(ValueError):
            linear_merge_arrays([[1.0, 2.0], [3.0, 4.0]], weights=[-2.0, 1.0])


class TestSlerpArrays(unittest.TestCase):
    def test_endpoints_t0_and_t1(self):
        v0 = [2.0, -1.0, 0.5]
        v1 = [-3.0, 4.0, 1.5]
        out0 = slerp_arrays(v0, v1, t=0.0)
        out1 = slerp_arrays(v0, v1, t=1.0)
        for got, exp in zip(out0, v0):
            self.assertAlmostEqual(got, exp, places=7)
        for got, exp in zip(out1, v1):
            self.assertAlmostEqual(got, exp, places=7)

    def test_midpoint_norm_and_angle_preservation(self):
        v0 = [2.0, 0.0, 0.0]
        v1 = [0.0, 4.0, 0.0]
        mid = slerp_arrays(v0, v1, t=0.5)

        expected_norm = 0.5 * _norm(v0) + 0.5 * _norm(v1)
        self.assertAlmostEqual(_norm(mid), expected_norm, places=7)
        self.assertAlmostEqual(_angle(v0, mid), math.pi / 4.0, places=7)
        self.assertAlmostEqual(_angle(v1, mid), math.pi / 4.0, places=7)

        qtr = slerp_arrays(v0, v1, t=0.25)
        self.assertAlmostEqual(_norm(qtr), 0.75 * 2.0 + 0.25 * 4.0, places=7)
        self.assertAlmostEqual(_angle(v0, qtr), 0.25 * (math.pi / 2.0), places=7)

    def test_collinear_and_antiparallel_fallback(self):
        v0 = [1.0, 0.0]
        v1_near = [3.0, 1e-6]
        res_near = slerp_arrays(v0, v1_near, t=0.5)
        exp_near = [0.5 * x + 0.5 * y for x, y in zip(v0, v1_near)]
        for got, exp in zip(res_near, exp_near):
            self.assertAlmostEqual(got, exp, places=7)

        v1_opp = [-1.0, 0.0]
        res_opp = slerp_arrays(v0, v1_opp, t=0.5)
        for got, exp in zip(res_opp, [0.0, 0.0]):
            self.assertAlmostEqual(got, exp, places=7)

    def test_zero_vector_safety(self):
        res = slerp_arrays([0.0, 0.0, 0.0], [2.0, 4.0, -6.0], t=0.25)
        for got, exp in zip(res, [0.5, 1.0, -1.5]):
            self.assertAlmostEqual(got, exp, places=7)

        res_both_zero = slerp_arrays([0.0, 0.0], [0.0, 0.0], t=0.5)
        self.assertEqual(res_both_zero, [0.0, 0.0])

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            slerp_arrays([], [])
        with self.assertRaises(ValueError):
            slerp_arrays([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            slerp_arrays([1.0, 0.0], [0.0, 1.0], t=float("nan"))


class TestTaskArithmeticArrays(unittest.TestCase):
    def test_exact_task_vector_deltas(self):
        base = [1.0, 2.0, 3.0]
        spec_math = [1.5, 2.0, 4.0]   # delta = [0.5, 0.0, 1.0]
        spec_code = [1.0, 3.0, 2.0]   # delta = [0.0, 1.0, -1.0]

        merged_default = task_arithmetic_arrays(base, [spec_math, spec_code])
        for got, exp in zip(merged_default, [1.5, 3.0, 3.0]):
            self.assertAlmostEqual(got, exp, places=7)

        merged_scaled = task_arithmetic_arrays(base, [spec_math, spec_code], scales=[0.5, 2.0])
        for got, exp in zip(merged_scaled, [1.25, 4.0, 1.5]):
            self.assertAlmostEqual(got, exp, places=7)

        # Task negation
        merged_neg = task_arithmetic_arrays(base, [spec_math], scales=[-1.0])
        for got, exp in zip(merged_neg, [0.5, 2.0, 2.0]):
            self.assertAlmostEqual(got, exp, places=7)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            task_arithmetic_arrays([], [[1.0]])
        with self.assertRaises(ValueError):
            task_arithmetic_arrays([1.0, 2.0], [])
        with self.assertRaises(ValueError):
            task_arithmetic_arrays([1.0, 2.0], [[1.0]])
        with self.assertRaises(ValueError):
            task_arithmetic_arrays([1.0, 2.0], [[1.0, 3.0]], scales=[0.5, 0.5])


class TestChunkingAndCLI(unittest.TestCase):
    def test_write_chunks_and_reassemble_sha256(self):
        payload = os.urandom(2_400_000)
        expected_hash = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "merged.pt")
            stale_part = src_path + ".part99"
            with open(src_path, "wb") as f:
                f.write(payload)
            with open(stale_part, "wb") as f:
                f.write(b"stale")

            num_parts = write_chunks(src_path, chunk_mb=1)
            self.assertEqual(num_parts, 3)
            self.assertFalse(os.path.exists(stale_part))

            part_paths = [f"{src_path}.part{i}" for i in range(num_parts)]
            for p in part_paths:
                self.assertTrue(os.path.isfile(p))
                self.assertLessEqual(os.path.getsize(p), 1024 * 1024)

            joined = os.path.join(tmp, "rejoined.pt")
            reassemble_chunks(part_paths, joined)
            with open(joined, "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), expected_hash)

            exact_path = os.path.join(tmp, "exact.pt")
            with open(exact_path, "wb") as f:
                f.write(b"\xab" * (2 * 1024 * 1024))
            self.assertEqual(write_chunks(exact_path, chunk_mb=1), 2)

    def test_cli_validation_errors(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                merge_main(["--method", "unknown", "--ckpts", "a.pt", "--out", "out.pt"])
            self.assertNotEqual(ctx.exception.code, 0)

        with self.assertRaises(ValueError):
            merge_main(["--method", "task_arithmetic", "--ckpts", "a.pt", "--out", "out.pt"])

        with self.assertRaises(ValueError):
            merge_main(["--method", "slerp", "--ckpts", "a.pt", "--out", "out.pt"])


@unittest.skipUnless(HAS_TORCH, "PyTorch no instalado localmente")
class TestMergeCheckpoints(unittest.TestCase):
    def test_merge_checkpoints_all_methods_and_cli(self):
        import torch
        from millm_studio.merge_models import merge_checkpoints

        cfg = {"vocab_size": 32, "hidden_size": 8, "num_hidden_layers": 1}
        with tempfile.TemporaryDirectory() as tmp:
            base_p = os.path.join(tmp, "base.pt")
            c1_p = os.path.join(tmp, "spec1.pt")
            c2_p = os.path.join(tmp, "spec2.pt")
            bad_p = os.path.join(tmp, "bad.pt")

            base_state = {
                "w": torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float16),
                "b": torch.tensor([1.0, 1.0], dtype=torch.float16),
            }
            s1_state = {
                "w": torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float16),
                "b": torch.tensor([3.0, 1.0], dtype=torch.float16),
            }
            s2_state = {
                "w": torch.tensor([[1.0, 2.0], [0.0, 4.0]], dtype=torch.float16),
                "b": torch.tensor([1.0, 5.0], dtype=torch.float16),
            }
            bad_state = {
                "w": torch.tensor([1.0], dtype=torch.float16),
                "b": torch.tensor([1.0, 1.0], dtype=torch.float16),
            }

            torch.save({"config": cfg, "model": base_state}, base_p)
            torch.save({"config": cfg, "model": s1_state}, c1_p)
            torch.save({"config": cfg, "model": s2_state}, c2_p)
            torch.save({"config": cfg, "model": bad_state}, bad_p)

            out_lin = os.path.join(tmp, "out", "lin.pt")
            res = merge_checkpoints("linear", [c1_p, c2_p], out_lin, weights=[3.0, 1.0], chunk_mb=1)
            self.assertEqual(res, out_lin)
            self.assertTrue(os.path.isfile(out_lin + ".part0"))
            d_lin = torch.load(out_lin, map_location="cpu", weights_only=True)
            self.assertEqual(d_lin["model"]["w"].dtype, torch.float16)
            self.assertEqual(d_lin["merge_info"]["method"], "linear")
            self.assertTrue(
                torch.allclose(
                    d_lin["model"]["w"].float(),
                    torch.tensor([[1.75, 0.5], [0.0, 2.5]]),
                    atol=1e-2,
                )
            )

            out_slerp = os.path.join(tmp, "out", "slerp.pt")
            merge_checkpoints("slerp", [c1_p, c2_p], out_slerp, t=0.5, chunk_mb=1)
            d_slerp = torch.load(out_slerp, map_location="cpu", weights_only=True)
            self.assertEqual(d_slerp["merge_info"]["method"], "slerp")
            self.assertEqual(d_slerp["model"]["b"].dtype, torch.float16)

            out_ta = os.path.join(tmp, "out", "ta.pt")
            merge_main(
                [
                    "--method",
                    "task_arithmetic",
                    "--base",
                    base_p,
                    "--ckpts",
                    c1_p,
                    c2_p,
                    "--scales",
                    "0.5",
                    "1.0",
                    "--out",
                    out_ta,
                    "--chunk_mb",
                    "1",
                ]
            )
            d_ta = torch.load(out_ta, map_location="cpu", weights_only=True)
            self.assertEqual(d_ta["merge_info"]["method"], "task_arithmetic")
            self.assertTrue(
                torch.allclose(
                    d_ta["model"]["b"].float(),
                    torch.tensor([2.0, 5.0]),
                    atol=1e-2,
                )
            )

            with self.assertRaises(ValueError):
                merge_checkpoints("linear", [c1_p, bad_p], os.path.join(tmp, "fail.pt"))


if __name__ == "__main__":
    unittest.main()
