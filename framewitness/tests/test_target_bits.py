"""Synthetic tests for the independent low-budget RGB adaptation."""

import json
import math
import unittest

import numpy as np

import target_bits as tb

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ReadingTests(unittest.TestCase):
    def test_rules(self):
        self.assertAlmostEqual(tb.ORIGINAL.cos_bias, math.cos(math.pi / 8))
        self.assertEqual(tb.ORIGINAL.epsilon, 0.01)
        dev = tb.from_development_medians(0.01, 0.05)
        self.assertEqual(dev, tb.development_rule(0.97, 0.01))
        self.assertEqual(dev.variant, "development")
        with self.assertRaises(ValueError):
            tb.BitRule("original", 0.97, 0.01)
        for u, v in ((0.0, 0.0), (0.2, 0.1), (-0.1, 0.1), (0.0, 1.1), (0.9, float("nan"))):
            with self.assertRaises(ValueError):
                tb.from_development_medians(u, v)
        for u, v in ((0, 0.1), (1, 0.1), (0.9, 0.2), (0.5, 0.0), (0.5, float("inf"))):
            with self.assertRaises(ValueError):
                tb.development_rule(u, v)

    def test_registration(self):
        for k in (6, 8):
            reg = tb.register(k, target_seed=2**64 - 1)
            self.assertEqual(reg["candidate_calls"], k * 2)
            self.assertEqual(sorted(reg["target"]), [-1] * (k // 2) + [1] * (k // 2))
            self.assertEqual(reg, json.loads(json.dumps(reg, allow_nan=False)))
            self.assertEqual(reg, tb.register(k, target_seed=2**64 - 1))
            reg["target"][0] *= -1
            with self.assertRaises(ValueError):
                tb.score(np.ones((2 * k, 3)), reg)
        for seed in (-1, True, 2**64, 1.5):
            with self.assertRaises((TypeError, ValueError)):
                tb.register(6, target_seed=seed)
        for k in (0, 5, 7, 256):
            with self.assertRaises(ValueError):
                tb.register(k, target_seed=1)

    def test_direction_and_half_error(self):
        for k in (6, 8):
            reg = tb.register(k, target_seed=3)
            x = np.tile(np.array([255, 0, 0], dtype=np.uint8), (2 * k, 1))
            pos = np.asarray(reg["target"]) == 1
            x[1::2][~pos] = [0, 255, 0]
            for source in (x, x.astype(float) / 255):
                result = tb.score(source, reg)
                self.assertEqual(result["cosine"], pos.astype(float).tolist())
                self.assertEqual(result["bits"], reg["target"])
                self.assertEqual(result["ber"], 0.0)
                self.assertEqual(result["score"], 1.0)
                self.assertFalse(result["constant_word"])
                self.assertEqual(result["margin_fraction"], 1.0)
            x[1::2] = x[1::2, [1, 0, 2]]
            self.assertEqual(tb.score(x, reg)["score"], 0.0)
            x[1] = 0
            result = tb.score(x, reg)
            self.assertEqual(result["undefined_count"], 1)
            self.assertEqual(result["bits"][0], 0)
            self.assertIsNone(result["cosine"][0])
            self.assertEqual(result["error_by_bit"][0], 0.5)
            self.assertAlmostEqual(result["ber"], 1 - 0.5 / k)
            self.assertEqual(result["hit_fraction"], 0.0)
            self.assertEqual(result["margin_fraction"], 0.0)

    def test_constant_and_zero_norm(self):
        reg = tb.register(6, target_seed=21)
        for value in (0, 1):
            result = tb.score(np.full((12, 9), value, np.uint8), reg)
            self.assertEqual(result["constant_word"], bool(value))
            self.assertEqual(result["constant_valid_bit"], 1 if value else None)
            self.assertEqual(result["bits"], [value] * 6)
            self.assertEqual(result["cosine"], [1.0 if value else None] * 6)
            self.assertEqual(result["unchanged_count"], 6)
            self.assertEqual(result["valid_count"], value * 6)
            self.assertEqual(result["score"], 0.5)
            self.assertEqual(result["negative_hit_fraction"], 0.0)
            json.dumps(result, allow_nan=False)

    def test_zero_margin_maps_to_positive(self):
        x = np.tile(np.array([[5, 0, 0], [3, 4, 0]], np.uint8), (6, 1))
        reg = tb.register(6, target_seed=2, rule=tb.development_rule(0.6, 0.01))
        result = tb.score(x, reg)
        self.assertEqual(result["cosine"], [0.6] * 6)
        self.assertEqual(result["shifted"], [0.0] * 6)
        self.assertEqual(result["bits"], [1] * 6)
        self.assertEqual(result["margin_fraction"], 0.0)
        original = tb.score(x, tb.register(6, target_seed=2))
        self.assertEqual(original["constant_valid_bit"], -1)

    def test_displacement_is_only_necessary(self):
        reg = tb.register(6, target_seed=19)
        parallel = np.tile(np.array([[1, 0, 0], [2, 0, 0]], np.uint8), (6, 1))
        result = tb.score(parallel, reg)
        self.assertAlmostEqual(result["negative_distance_gate"], math.sin(math.pi / 8))
        self.assertEqual(result["relative_displacement"], [1.0] * 6)
        self.assertEqual(result["negative_distance_gate_fraction"], 1.0)
        self.assertEqual(result["negative_hit_fraction"], 0.0)
        parallel[1::2] = 0
        result = tb.score(parallel, reg)
        self.assertEqual(result["negative_distance_gate_fraction"], 0.0)
        self.assertEqual(result["relative_displacement"], [None] * 6)

    def test_invalid_observations(self):
        reg = tb.register(6, target_seed=44)
        for x in (
            np.zeros((11, 3)),
            np.zeros((12, 3, 1)),
            np.zeros((12, 0)),
            np.ones((12, 3), np.int32),
            np.full((12, 3), np.nan),
            np.full((12, 3), -1.0),
            np.full((12, 3), 1.1),
        ):
            with self.assertRaises(ValueError):
                tb.score(x, reg)


@unittest.skipIf(torch is None, "requires PyTorch for owner input gradients")
class GenerationTests(unittest.TestCase):
    def _base(self, k=6, device="cpu"):
        return torch.full((k, 5, 3, 4, 4), 128, device=device, dtype=torch.uint8)

    def _read(self, model, q, reg):
        with torch.no_grad():
            a = model(q).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1)
        centers = a.contiguous().cpu().numpy().reshape(len(q), -1)
        return tb.score(centers, reg)

    def _check_direction(self, device, k, dtype):
        class Gain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.tensor(5.5))
                self.identity = torch.nn.Identity()
                self.calls = []

            def forward(self, x):
                self.calls.append((self.training, self.identity.training, len(x)))
                return self.identity(0.5 + self.gain * (x[:, 4] - 128 / 255))

        model = Gain().to(device=device, dtype=dtype)
        model.identity.eval()
        model.gain.grad = torch.tensor(7.0, device=device, dtype=dtype)
        base = (self._base(k, device).to(dtype=dtype) / 255).requires_grad_()
        global_state = torch.random.get_rng_state()
        with torch.no_grad():
            q, reg = tb.make_pairs(base, model, target_seed=32, start_seed=72)
        self.assertTrue(torch.equal(global_state, torch.random.get_rng_state()))
        self.assertEqual(model.calls, [(False, False, k)] * (tb.STEPS + 2))
        self.assertTrue(model.training)
        self.assertFalse(model.identity.training)
        self.assertEqual(model.gain.grad.item(), 7.0)
        self.assertIsNone(base.grad)
        self.assertFalse(q.requires_grad)
        self.assertEqual(q.device, base.device)
        self.assertEqual(q.dtype, dtype)
        self.assertEqual(tuple(q.shape), (2 * k, 5, 3, 4, 4))
        self.assertTrue(torch.equal(q[::2], base))
        self.assertTrue(torch.equal(q[1::2, :4], base[:, :4]))
        self.assertTrue(torch.equal(q, (q * 255).round() / 255))
        self.assertEqual(reg["initial_linf"], [1.0] * k)
        for i, bit in enumerate(reg["target"]):
            if bit > 0:
                self.assertEqual(reg["pair_linf"][i], 1.0)
                self.assertAlmostEqual(reg["final_cosine"][i], reg["initial_cosine"][i])
            else:
                self.assertGreater(reg["initial_cosine"][i], tb.ORIGINAL.cos_bias)
                self.assertLess(reg["final_cosine"][i], tb.ORIGINAL.cos_bias - 0.01)
                self.assertLessEqual(reg["pair_linf"][i], 20.0)
        self.assertEqual(reg["owner_margin_fraction"], 1.0)
        self.assertEqual(reg["owner_forward_clips"], k * (tb.STEPS + 2))
        result = self._read(model, q, json.loads(json.dumps(reg, allow_nan=False)))
        self.assertEqual(result["ber"], 0.0)
        self.assertEqual(result["bits"], reg["target"])
        q2, reg2 = tb.make_pairs(base, model, target_seed=32, start_seed=72)
        self.assertTrue(torch.equal(q, q2))
        self.assertEqual(reg["target"], reg2["target"])

    def test_target_direction_cpu(self):
        self._check_direction("cpu", 6, torch.float32)
        self._check_direction("cpu", 8, torch.float64)

    def test_target_direction_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._check_direction("cuda", 6, torch.float32)

    def test_projection_at_edges(self):
        base = self._base()
        base[0, 4] = 0
        base[1, 4] = 255
        base[2:, 4, :, 0] = torch.tensor([0, 1, 254, 255])
        copy = base.clone()
        q, reg = tb.make_pairs(base, lambda x: x[:, 4], target_seed=2, start_seed=17)
        self.assertTrue(torch.equal(base, copy))
        self.assertTrue(torch.equal((q[::2] * 255).round().byte(), base))
        self.assertEqual(q.dtype, torch.float32)
        self.assertEqual(reg["mutable_fraction"][:2], [0.0, 0.0])
        self.assertAlmostEqual(reg["mutable_pair_fraction"], 4 / 6)
        self.assertEqual(reg["initial_linf"][:2], [0.0, 0.0])
        self.assertEqual(reg["pair_linf"][:2], [0.0, 0.0])
        self.assertEqual(reg["initial_linf"][2:], [1.0] * 4)
        self.assertEqual(reg["initial_cosine"][0], None)
        self.assertEqual(reg["final_cosine"][0], None)
        self.assertTrue(torch.equal(q[::2, :4], q[1::2, :4]))
        delta = (255 * q[1::2, 4]).round() - base[:, 4]
        bound = torch.minimum(base[:, 4], 255 - base[:, 4]).clamp_max(20)
        self.assertTrue((delta.abs() <= bound).all().item())
        self.assertTrue((delta.abs() == 20).any().item())
        np.testing.assert_allclose(reg["pair_l2"], np.linalg.norm(delta.numpy().reshape(6, -1), axis=1))

    def test_constant_and_spatial_owner(self):
        for model, bit in ((lambda x: x[:, 2], 1), (lambda x: torch.zeros_like(x[:, 2]), 0)):
            q, reg = tb.make_pairs(self._base(), model, target_seed=0, start_seed=0)
            result = self._read(model, q, reg)
            self.assertEqual(reg["pair_linf"], [1.0] * 6)
            self.assertEqual(result["ber"], 0.5)
            self.assertEqual(result["bits"], [bit] * 6)
            self.assertEqual(result["negative_margin_fraction"], 0.0)
            json.dumps(reg, allow_nan=False)

    def test_distinct_development_rule(self):
        def weak(x):
            return x[:, 4]

        q, reg = tb.make_pairs(self._base(), weak, target_seed=12, start_seed=19)
        original = self._read(weak, q, reg)
        self.assertEqual(original["constant_valid_bit"], 1)
        self.assertEqual(original["score"], 0.5)
        qq, new = tb.make_pairs(
            self._base(), weak, target_seed=12, start_seed=19, rule=tb.development_rule(0.996, 0.001)
        )
        self.assertEqual(reg["target"], new["target"])
        self.assertEqual(reg["initial_cosine"], new["initial_cosine"])
        self.assertFalse(torch.equal(q, qq))
        self.assertEqual(self._read(weak, qq, new)["score"], 1.0)

    def test_errors_and_state_restoration(self):
        base = self._base()
        wrong = torch.nn.Identity()
        for model in (wrong, lambda x: x[:, 2].byte(), lambda x: x[:, 2] * float("nan")):
            with self.assertRaises(ValueError):
                tb.make_pairs(base, model, target_seed=1, start_seed=2)
        self.assertTrue(wrong.training)
        for bad in (
            base[:5],
            base[:, :-1],
            base.short(),
            base.float(),
            base.float() / 256,
            torch.full_like(base.float(), float("nan")),
        ):
            with self.assertRaises((TypeError, ValueError)):
                tb.make_pairs(bad, lambda x: x[:, 2], target_seed=1, start_seed=2)
        with torch.inference_mode(), self.assertRaises(ValueError):
            tb.make_pairs(base, lambda x: x[:, 2], target_seed=1, start_seed=2)


if __name__ == "__main__":
    unittest.main()
