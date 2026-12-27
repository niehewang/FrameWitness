"""Synthetic-only checks of query order, budget, masks, and owner gradients."""

import json
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import external_probes as probes


@unittest.skipIf(torch is None, "requires torch")
class ExternalProbesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(902)
        cls.x = torch.randint(0, 256, (8, 5, 3, 128, 128), dtype=torch.uint8, generator=generator)
        # Guarantee saturated locations independent of generator version.
        cls.x[:, -1, :, :, :2] = 0
        cls.x[:, -1, :, :, -2:] = 255

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def check_grid(self, anchors, q, diag):
        self.assertEqual(q.shape, (16, 5, 3, 128, 128))
        self.assertEqual(q.device, anchors.device)
        self.assertEqual(q.dtype, torch.float32)
        self.assertFalse(q.requires_grad)
        self.assertTrue(q.is_contiguous())
        self.assertTrue((q >= 0).all() and (q <= 1).all())
        u = (255 * q).round().to(torch.uint8)
        self.assertTrue(torch.equal(q, u.float() / 255))
        self.assertEqual(diag, json.loads(json.dumps(diag, allow_nan=False)))
        self.assertEqual(diag["candidate_calls"], 16)
        pair = u[::2].double() - u[1::2].double()
        self.assertEqual(diag["pair_linf"], pair.abs().flatten(1).amax(1).tolist())
        np.testing.assert_allclose(diag["pair_l2"], pair.square().flatten(1).sum(1).sqrt().tolist())
        delta = u.double() - anchors.repeat_interleave(2, 0).double()
        self.assertEqual(diag["from_anchor"]["linf"], delta.abs().flatten(1).amax(1).tolist())
        return u

    def test_sac_masks_and_spatial_transpose(self):
        original = self.x.clone()
        q, diag = probes.cutmix(self.x, 17)
        u = self.check_grid(self.x, q, diag).transpose(-1, -2)
        self.assertTrue(torch.equal(self.x, original))
        self.assertEqual(diag["owner_forward_clips"], 0)
        self.assertEqual(len(diag["rounds"]), 2)
        for j, row in enumerate(diag["rounds"]):
            ids = row["donor_indices"]
            self.assertEqual(sorted(ids), list(range(8)))
            self.assertTrue(all(i != v for i, v in enumerate(ids)))
            a, b, c, d = row["box_tblr"]
            self.assertTrue(0 <= a < b <= 128 and 0 <= c < d <= 128)
            self.assertTrue(12 <= b - a <= 24 and 12 <= d - c <= 24)
            self.assertEqual(row["area_fraction"], (b - a) * (d - c) / (128 * 128))
            expected = original.clone()
            expected[..., a:b, c:d] = original[ids, ..., a:b, c:d]
            self.assertTrue(torch.equal(u[j::2], expected))

    def test_objective_full_gram(self):
        x = torch.tensor([[3.0, 4.0], [0.0, 0.0], [3.0, 0.0]])
        total, divergence, diversity = probes._objective(torch.zeros_like(x), x)
        # Euclidean distances are 5, 4 and 3. Ordered pairs include 3 zeros.
        self.assertAlmostEqual(divergence.item(), 8 / 3, places=5)
        self.assertAlmostEqual(diversity.item(), 24 / 9, places=5)
        self.assertAlmostEqual(total.item(), 4.0, places=5)

    def test_modeldiff_budget_ascent_and_owner_gradient(self):
        class Local(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.weight = torch.nn.Parameter(torch.tensor(0.75))

            def forward(self, z):
                self.calls += 1
                return z[:, -1] * self.weight + z[:, 2] * (1 - self.weight)

        model = Local().eval()
        x = self.x.clone()
        with torch.no_grad():
            q, diag = probes.modeldiff(x, model, np.int64(4242))
        self.assertTrue(torch.equal(self.x, x))
        self.assertEqual(model.calls, 8)
        self.assertEqual(diag["owner_forward_clips"], 64)
        self.assertEqual(diag["owner_backward_clips"], 48)
        self.assertFalse(model.training)
        self.assertIsNone(model.weight.grad)
        self.assertTrue(model.weight.requires_grad)
        u = self.check_grid(x, q, diag)
        self.assertTrue(torch.equal(u[::2], x))
        self.assertTrue(torch.equal(u[1::2, :-1], x[:, :-1]))
        last = x[:, -1].short()
        change = (u[1::2, -1].short() - last).abs()
        self.assertTrue((change <= torch.minimum(last, 255 - last).clamp_max(20)).all())
        self.assertEqual(diag["initial_linf"], [1.0] * 8)
        self.assertEqual(diag["pair_linf"], [20] * 8)
        self.assertEqual(diag["active_gradient_steps"], [6] * 8)
        history = diag["history"]
        self.assertEqual(len(history), 7)
        self.assertGreater(history[-1]["objective"], history[0]["objective"])
        with torch.no_grad():
            y = model(q).flatten(1)
        terms = probes._objective(y[::2], y[1::2])
        for name, val in zip(("objective", "divergence", "diversity"), terms):
            self.assertAlmostEqual(history[-1][name], val.item(), places=4)

    def test_no_signal_and_no_available_pixels(self):
        def constant(x):
            return torch.zeros_like(x[:, 2])

        q, diag = probes.modeldiff(torch.zeros_like(self.x), constant, 11)
        self.assertFalse(q.any())
        self.assertEqual(diag["active_gradient_steps"], [0] * 8)
        self.assertEqual(diag["pair_linf"], [0] * 8)
        self.assertEqual(diag["history"][-1]["objective"], 0.0)

    def test_seed_repeatability_and_rng_isolation(self):
        state = torch.get_rng_state()
        numpy_state = np.random.get_state()
        for func, args in ((probes.cutmix, ()), (probes.modeldiff, (lambda z: z[:, 2],))):
            q, diag = func(self.x, *args, 2**64 - 1)
            other, alt = func(self.x, *args, 2**64 - 1)
            self.assertTrue(torch.equal(q, other))
            self.assertEqual(diag, alt)
            self.assertFalse(torch.equal(q, func(self.x, *args, 0)[0]))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(numpy_state[0], np.random.get_state()[0])
        np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
        self.assertEqual(numpy_state[2:], np.random.get_state()[2:])

    def test_reject_bad_inputs(self):
        for seed in (-1, True, 2**64, 0.5):
            with self.assertRaises((ValueError, TypeError)):
                probes.cutmix(self.x, seed)
        with self.assertRaises(ValueError):
            probes.cutmix(self.x[:7], 3)
        with self.assertRaises(TypeError):
            probes.cutmix(self.x.float(), 3)
        with self.assertRaises(ValueError):
            probes.modeldiff(self.x, torch.nn.Identity(), 3)
        with self.assertRaises(ValueError):
            probes.modeldiff(self.x, torch.nn.Identity().eval(), 3)
        with self.assertRaises(FloatingPointError):
            probes.modeldiff(self.x, lambda z: z[:, 2] * float("nan"), 3)
        with torch.inference_mode(), self.assertRaises(RuntimeError):
            probes.modeldiff(self.x, lambda z: z[:, -1], 0)

    def test_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        x = self.x.cuda()
        self.check_grid(x, *probes.cutmix(x, 81))
        self.check_grid(x, *probes.modeldiff(x, lambda z: z[:, -1], 81))


if __name__ == "__main__":
    unittest.main()
