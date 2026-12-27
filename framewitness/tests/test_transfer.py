"""Offline checks for control probes, cross moments and within-corpus rankings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from framewitness.restorer import make_pairs
from holdout_ledger import byte_query
from support_ablation import probes, audit_input, audit_prefix, _sign_seed
import transfer_experiment as ex
import transfer_results as tr


class TransferTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(ex.MODES, tr.MODES)
        self.assertEqual(tuple(ex.PANELS), tr.CORPORA)
        self.assertEqual(sum(64 * 28 * len(q) for _, _, q in tr.jobs()), 32256)
        refs, services = tr.labels(3)
        self.assertEqual(refs[5:], ["f1t3", "f1t4", "f1t5", "f1t6", "f1t7"])
        self.assertEqual(services[14:17], ["f1t3", "f1t31", "f1t16"])
        self.assertEqual(_sign_seed(ex.per_group(15)), 87001 + 17 * 15)
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                ex.panels(Path(d))

    def test_noise_and_randomization(self):
        x = torch.full((8, 5, 3, 128, 128), 0.5)
        seed = ex.per_group(3)
        a, w = make_pairs(x, None, "refresh", seed)
        r, t = probes(x, None, seed, "refresh")
        self.assertTrue(torch.equal(r, a) and torch.equal(t, w))
        q, t = probes(x, None, seed, "random2")
        self.assertTrue(torch.equal(t, w))
        b = byte_query(q).astype(np.int16)
        self.assertTrue(np.array_equal(b[::2] + b[1::2], 2 * byte_query(a)[::2].astype(np.int16)))
        self.assertEqual(int(np.abs(b[::2] - b[1::2]).max()), 40)
        q[0, 0, 0, 0, 0] = 0.5
        with self.assertRaises(ValueError):
            audit_input(q, "random2")

    def test_support_and_one_sided_center(self):
        x = torch.full((8, 5, 3, 128, 128), 0.5)
        seed = ex.per_group(1)
        anchor = byte_query(make_pairs(x, None, "refresh", seed)[0])[::2].astype(np.int16)
        owner = lambda y: y[:, 3] + y[:, 4]
        control = lambda y: torch.zeros_like(y[:, 2])
        refs = [[owner] + [control] * 4] * 2
        for mode, cap in (("gap10", 10), ("oneside", 20), ("far_gap", 20)):
            q, _ = probes(x, refs, seed, mode)
            coded = byte_query(q).astype(np.int16)
            delta = coded[::2] - anchor
            self.assertEqual(int(np.abs(delta).max()), cap)
            self.assertTrue(np.array_equal(coded[1::2], anchor if mode == "oneside" else anchor - delta))
            prefix = 4 if mode == "far_gap" else 3
            self.assertFalse(delta[:, :prefix].any())
            self.assertTrue(delta[:, prefix].any())
        y = np.zeros((16, 5, 3, 2, 3), np.uint8)
        y[0, 1, 0, 0, 0] = 1
        self.assertEqual(audit_prefix(y, "gap10"), [0, 1, 0, 0, 0])
        with self.assertRaises(ValueError):
            audit_prefix(y, "far_gap")

    def test_pixel_moments(self):
        rng = np.random.default_rng(455)
        a = rng.integers(-200, 201, size=(5, 23), dtype=np.int64)
        y = rng.integers(-200, 201, size=(28, 23), dtype=np.int64)
        w2, wy, rank = tr.project(a @ a.T, y @ a.T)
        self.assertEqual(rank, 4)
        w = a[0] - a[1:].T @ np.linalg.lstsq(a[1:].T, a[0], rcond=1.0e-6)[0]
        self.assertAlmostEqual(w2, w @ w, places=7)
        np.testing.assert_allclose(wy, y @ w, atol=1.0e-8, rtol=0.0)
        a[0] = a[2]
        w2, wy, _ = tr.project(a @ a.T, y @ a.T)
        self.assertEqual(w2, 0.0)
        self.assertFalse(wy.any())

    def test_tile_validation_and_ties(self):
        ref = np.zeros((10, 8, 16, 16), np.int32)
        obs = np.zeros((3, 28, 8, 16, 16), np.int32)
        ref[0, :, 1, 1] = 1_000_000
        obs[:, 0, :, 1, 1] = 500_000
        scores = np.zeros((3, 28, 2))
        scores[:, 0, 0] = 1.0
        result = tr.control_scores({"scores": scores}, ref, obs, "direct")
        v, ok = result["direction"]
        self.assertFalse(ok[:, 1:].any())
        self.assertTrue((v[:, 0, 0] == 1.0).all())
        scores[0, 0, 0] = 0.8
        with self.assertRaises(ValueError):
            tr.control_scores({"scores": scores}, ref, obs, "altered")
        d = tr.matrix(np.zeros(tr.SHAPE))
        cell = tr.summary(d)["010"]
        self.assertAlmostEqual(cell["top"], 1 / 13)
        self.assertEqual(cell["win"], 0.5)


if __name__ == "__main__":
    unittest.main()
