"""Synthetic tests only. No weights, media, or network calls."""

import json
import unittest

import numpy as np

import bit_calibration as bc
import target_bits as tb

try:
    import torch
except ModuleNotFoundError:
    torch = None


class InputPulseTests(unittest.TestCase):
    def setUp(self):
        self.reg = tb.register(8, target_seed=7)
        self.q = np.full((16, 5, 3, 2, 3), 110, dtype=np.uint8)

    def test_exact_ties_and_signed_deltas(self):
        empty = bc.pulse_diagnostic(self.q, self.reg)
        self.assertEqual(empty["zero_pair_count"], 8)
        self.assertEqual(empty["l2"]["auc"], 0.5)
        self.assertEqual(empty["linf"]["ties"], 16)
        for i, bit in enumerate(self.reg["target"]):
            if bit < 0:
                self.q[2 * i + 1, 4, 0, 0, 0] -= 5
            else:
                self.q[2 * i + 1, 4] += 2
        d = bc.pulse_diagnostic(self.q, self.reg)
        self.assertEqual(d["l2"]["auc"], 0.0)
        self.assertEqual(d["linf"]["auc"], 1.0)
        self.assertEqual(d["linf"]["comparisons"], 16)
        self.assertEqual(d["linf"]["wins"], 16)
        self.assertEqual(d["energy"], [25 if v < 0 else 72 for v in self.reg["target"]])
        self.assertEqual(d, bc.pulse_diagnostic(self.q.astype(float) / 255, self.reg))
        self.assertEqual(d, bc.pulse_diagnostic(self.q.transpose(0, 1, 3, 4, 2), self.reg))
        json.dumps(d, allow_nan=False)

    def test_partial_ties_and_grid(self):
        first_negative = self.reg["target"].index(-1)
        self.q[2 * first_negative + 1, 4] += 1
        d = bc.pulse_diagnostic(self.q, self.reg)
        for name in ("l2", "linf"):
            self.assertEqual(d[name]["ties"], 12)
            self.assertEqual(d[name]["auc"], 0.625)
        for bad in (
            self.q[:-2],
            self.q[:, :-1],
            self.q.astype(float) / 256,
            self.q.astype(np.int32),
            self.q.flatten(),
            np.full_like(self.q, np.nan, float),
        ):
            with self.assertRaises(ValueError):
                bc.pulse_diagnostic(bad, self.reg)
        for key in ("pair_linf", "pair_l2"):
            with self.assertRaises(ValueError):
                bc.pulse_diagnostic(self.q, dict(self.reg, **{key: [0.0] * 8}))

    def test_bounds_and_prefix(self):
        self.q[1, 0] += 1
        with self.assertRaises(ValueError):
            bc.pulse_diagnostic(self.q, self.reg)
        self.q[1, 0] -= 1
        self.q[1, 4] += 21
        with self.assertRaises(ValueError):
            bc.pulse_diagnostic(self.q, self.reg)
        self.q[0, 4] = 1
        self.q[1, 4] = 3
        with self.assertRaises(ValueError):
            bc.pulse_diagnostic(self.q, self.reg)

    def test_near_unit_precision(self):
        for d1 in (1e-24, np.nextafter(0.0, 1.0)):
            rule, reason = bc._freeze(0.0, d1)
            self.assertIsNone(rule)
            self.assertEqual(reason, "unrepresentable_margin")
        self.assertEqual(bc._freeze(0.0, 1.0)[0], tb.development_rule(0.5, 0.25))


@unittest.skipIf(torch is None, "requires PyTorch")
class DevelopmentTests(unittest.TestCase):
    def base(self, n=8, device="cpu"):
        return torch.full((n, 5, 3, 4, 4), 128, dtype=torch.uint8, device=device)

    def run_calibration(self, x, model):
        result = bc.calibrate(x, model, start_seed=33, source_ids=np.arange(len(x)))
        json.dumps(result[1], allow_nan=False)
        return result

    def direction(self, device):
        def owner(x):
            return x[:, 4]

        x = self.base(device=device)
        original = x.clone()
        state = torch.random.get_rng_state()
        with torch.no_grad():
            rule, diag = self.run_calibration(x, owner)
        self.assertTrue(torch.equal(original, x))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(diag["status"], "ok")
        self.assertIsNone(diag["reason"])
        self.assertEqual(diag["source_ids"], list(range(8)))
        self.assertEqual(rule.variant, "development")
        row = diag["owners"][0]
        self.assertEqual(row["valid_count"], 8)
        self.assertEqual(row["initial_linf"], [1.0] * 8)
        self.assertEqual(row["final_linf"], [20.0] * 8)
        self.assertTrue(all(n > 0 for n in row["active_gradient_steps"]))
        self.assertEqual(row["owner_forward_clips"], 8 * 12)
        signs = tb._rng(33, 1).integers(0, 2, (8, 3, 4, 4), dtype=np.int8) * 2 - 1
        signs = signs.astype(np.int16).transpose(0, 2, 3, 1).reshape(8, -1)
        # This owner copies its last frame. Every initial sign persists, so the
        # exact two RGB8 column endpoints can be constructed independently.
        reg = tb.register(8, target_seed=19)
        for name, radius in (("initial", 1), ("final", 20)):
            raw = np.full((16, signs.shape[1]), 128, dtype=np.uint8)
            raw[1::2] = 128 + radius * signs
            expected = tb.score(raw, reg)["cosine"]
            self.assertEqual(row[name + "_cosine_rgb8"], expected)
            np.testing.assert_array_equal(row[name + "_distance"], 1 - np.asarray(expected))
        self.assertAlmostEqual(rule.cos_bias, 1 - (diag["d0"] + diag["d1"]) / 2)
        self.assertAlmostEqual(rule.epsilon, (diag["d1"] - diag["d0"]) / 4)
        q, generated = tb.make_pairs(x, owner, start_seed=33, target_seed=19, rule=rule)
        self.assertEqual(generated["rule"], diag["rule"])
        pulse = bc.pulse_diagnostic(q, generated)
        self.assertEqual(pulse["l2"]["auc"], 1.0)
        self.assertEqual(pulse["linf"]["auc"], 1.0)
        np.testing.assert_allclose(row["initial_cosine_float"], generated["initial_cosine"])

    def test_direction_cpu(self):
        self.direction("cpu")

    def test_direction_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.direction("cuda")

    def test_multisource_and_unpadded_last_chunk(self):
        class Gain(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(scale, dtype=torch.float64))
                self.child = torch.nn.Identity()
                self.child.eval()
                self.calls = []

            def forward(self, x):
                self.calls.append((len(x), self.training, self.child.training))
                return self.child(128 / 255 + self.scale * (x[:, 4] - 128 / 255))

        x = (self.base(9).double() / 255).requires_grad_()
        owners = {"a": Gain(1.0), "b": Gain(0.5)}
        rule, diag = self.run_calibration(x, owners)
        self.assertIsNotNone(rule)
        self.assertIsNone(x.grad)
        for model, measured in zip(owners.values(), diag["owners"]):
            self.assertTrue(model.training)
            self.assertFalse(model.child.training)
            self.assertIsNone(model.scale.grad)
            self.assertEqual(sum(c[0] for c in model.calls), 9 * 12)
            self.assertFalse(any(t or u for _, t, u in model.calls))
            self.assertEqual(len(measured["initial_cosine_rgb8"]), 9)
            self.assertEqual(measured["d0"], np.median(measured["initial_distance"]))
            self.assertEqual(measured["d1"], np.median(measured["final_distance"]))
        for key in ("d0", "d1"):
            self.assertEqual(diag[key], np.median([row[key] for row in diag["owners"]]))
        self.assertEqual((rule, diag), self.run_calibration(x, owners))

    def test_quantization_plateau(self):
        def tiny(x):
            return 128 / 255 + 0.01 * (x[:, 4] - 128 / 255)

        rule, diag = self.run_calibration(self.base(), tiny)
        self.assertIsNone(rule)
        self.assertEqual(diag["reason"], "unseparated")
        self.assertEqual(diag["d0"], 0.0)
        self.assertEqual(diag["d1"], 0.0)
        row = diag["owners"][0]
        self.assertTrue(
            all(b < a for a, b in zip(row["initial_cosine_float"], row["final_cosine_float"]))
        )
        self.assertEqual(row["final_cosine_rgb8"], [1.0] * 8)

    def test_unequal_valid_counts_preserve_owner_weights(self):
        x = self.base()
        x[1:, 2] = 0

        def sparse(z):
            mask = z[:, 2, 0, 0, 0] > 0
            result = 0.5 + 3 * (z[:, 4] - 128 / 255)
            return torch.where(mask[:, None, None, None], result, 0.0)

        rule, diag = self.run_calibration(x, {"a": lambda z: z[:, 4], "b": sparse})
        self.assertIsNotNone(rule)
        dense, partial = diag["owners"]
        self.assertEqual([dense["valid_count"], partial["valid_count"]], [8, 1])
        pooled = dense["final_distance"] + [partial["final_distance"][0]]
        self.assertAlmostEqual(diag["d1"], (dense["d1"] + partial["d1"]) / 2)
        self.assertNotAlmostEqual(diag["d1"], np.median(pooled))

    def test_bad_gradient_prevents_freezing(self):
        class BrokenGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                return torch.full_like(grad, float("nan"))

        rule, diag = self.run_calibration(self.base(), lambda z: BrokenGradient.apply(z[:, 4]))
        self.assertIsNone(rule)
        self.assertEqual(diag["reason"], "nonfinite_gradient")
        self.assertIsNone(diag["rule"])

    def test_exclude_only_paired_invalid_angles(self):
        x = self.base(6)
        x[0, 2] = 0
        x[1, 4] = 255

        def owner(z):
            last = z[:, 4]
            marked = z[:, 2, 0, 0, 0] == 0
            large = (last * 255 - 128).abs().flatten(1).amax(1) > 2
            return torch.where((marked & large)[:, None, None, None], 0.0, last)

        rule, diag = self.run_calibration(x, owner)
        self.assertIsNotNone(rule)
        row = diag["owners"][0]
        self.assertEqual(row["invalid_count"], 1)
        self.assertIsNotNone(row["initial_cosine_rgb8"][0])
        self.assertIsNone(row["final_cosine_rgb8"][0])
        self.assertEqual(row["initial_distance"][:2], [None, 0.0])
        self.assertEqual(row["final_distance"][:2], [None, 0.0])
        self.assertEqual(row["mutable_fraction"][1], 0.0)
        self.assertEqual(row["valid_count"], 5)

    def test_degenerate_and_numerical_failures(self):
        x = self.base()
        for model, reason in (
            (lambda z: z[:, 2], "unseparated"),
            (lambda z: torch.zeros_like(z[:, 4]), "no_valid_pairs"),
            (lambda z: z[:, 2] * float("nan"), "nonfinite_owner"),
            ({"good": lambda z: z[:, 4], "bad": lambda z: -z[:, 4]}, "no_valid_pairs"),
        ):
            rule, diag = self.run_calibration(x, model)
            self.assertIsNone(rule)
            self.assertEqual(diag["reason"], reason)
            self.assertIsNone(diag["rule"])
        x[:, 4] = 255
        rule, diag = self.run_calibration(x, lambda z: z[:, 4])
        self.assertIsNone(rule)
        self.assertEqual(diag["owners"][0]["initial_linf"], [0.0] * 8)

    def test_unstable_owner_rejected(self):
        class Moving(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.n = 0

            def forward(self, x):
                self.n += 1
                return x[:, 4] + 0.01 * self.n

        owner = Moving()
        rule, diag = self.run_calibration(self.base(), owner)
        self.assertIsNone(rule)
        self.assertEqual(diag["reason"], "anchor_output_changed")
        self.assertTrue(owner.training)

    def test_malformed_inputs(self):
        x = self.base()
        owner = torch.nn.Identity()
        for ids in (
            [1] * 8,
            range(7),
            ["X"] * 8,
            "abcdefgh",
            set(range(8)),
            list(range(7)) + ["0"],
            [" "] + list(range(7)),
        ):
            with self.assertRaises(ValueError):
                bc.calibrate(x, owner, start_seed=0, source_ids=ids)
        for bad in (x[:0], x[:, 1:], x[:, :, :2], x.float() / 256, x.short()):
            with self.assertRaises((ValueError, TypeError)):
                self.run_calibration(bad, lambda z: z[:, 2])
        for model in ({}, owner, {"x": owner, "y": owner}):
            with self.assertRaises(ValueError):
                self.run_calibration(x, model)
        self.assertTrue(owner.training)
        with torch.inference_mode(), self.assertRaises(ValueError):
            self.run_calibration(x, lambda z: z[:, 4])


if __name__ == "__main__":
    unittest.main()
