"""Small deterministic checks for the public API, including optional codecs."""

import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import framewitness as fw
from framewitness.restorer import Local


class TemporalMean(nn.Module):
    def forward(self, x):
        return x.mean(1)


class SpatialOnly(nn.Module):
    def forward(self, x):
        return x[:, 2]


class Triplet(nn.Module):
    """A simple differentiable fixture with no external state."""

    def __init__(self, value):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(value)))

    def forward(self, left, center, right, noise):
        return (left + center + right) * self.scale + noise


def setUpModule():
    fw.configure()


def clips():
    return torch.rand(3, 5, 3, 16, 24, generator=torch.Generator().manual_seed(10))


class ProbeTests(unittest.TestCase):
    def test_perturbation_support_and_balance(self):
        clean = clips()
        seed, noise, masks = fw.video_seeds(2)
        self.assertEqual((seed, noise, masks), (39345, 39346, 39364))
        ordinary, expected_w = fw.make_pairs(clean, None, "refresh", seed)
        self.assertTrue(torch.equal(ordinary[::2, 2], ordinary[1::2, 2]))
        self.assertTrue(torch.equal(expected_w[:, 0, ::8, ::8].sign().sum((1, 2)), torch.zeros(3)))
        for mode, active in [("far", [4]), ("random", [4]), ("suffix", [3, 4]), ("both", [0, 4])]:
            with self.subTest(mode=mode):
                q, w = fw.make_pairs(clean, TemporalMean(), mode, seed)
                self.assertTrue(torch.equal(w, expected_w))
                grid = (q * 255).round()
                self.assertTrue(torch.equal(grid, q * 255))
                self.assertTrue(torch.equal(grid[::2] + grid[1::2], 510 * ordinary[::2]))
                diff = (grid[::2] - grid[1::2]).abs().amax((0, 2, 3, 4))
                self.assertEqual((diff > 0).nonzero().flatten().tolist(), active)
                self.assertLessEqual(diff.max().item(), 40)

    def test_changed_center_requires_temporal_dependence(self):
        q, _ = fw.make_pairs(clips(), TemporalMean(), "far", 73)
        models = {"temporal": TemporalMean(), "spatial": SpatialOnly()}
        _, raw, delivered = next(fw.observations(models, models, q, (0,)))
        self.assertIs(raw, delivered)
        for y in raw.values():
            np.testing.assert_array_equal(y[::2, :2], y[1::2, :2])
        centers = fw.observed_centers(raw)
        self.assertTrue(np.any(fw.delta(centers["temporal"])))
        self.assertFalse(np.any(fw.delta(centers["spatial"])))
        self.assertEqual(fw.similarity(centers["temporal"], centers["spatial"])["score"], [0.] * 3)

    def test_replicated_boundaries_and_quantization(self):
        x = torch.tensor([0., .2, .4, .6, .8]).view(1, 5, 1, 1, 1).expand(1, 5, 3, 8, 8)
        rgb = fw.render(TemporalMean(), x)
        self.assertEqual(rgb.shape, (1, 5, 8, 8, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb[0, :, 0, 0, 0], [31, 61, 102, 143, 173])

    def test_quality_and_shared_draw(self):
        q = fw.quality({"identity": SpatialOnly()}, clips(), 129)
        self.assertEqual(q["identity"], q["input"])
        self.assertEqual(len(q["input"]), 3)
        self.assertTrue(np.isfinite(q["input"]).all())

    def test_masks_cover_two_temporal_domains(self):
        base, _ = fw.make_pairs(clips(), None, "refresh", 440)
        edge, masks = fw.masked(base, 459)
        tube, other = fw.masked(base, 459, last=False)
        np.testing.assert_array_equal(masks, other)
        self.assertEqual(np.unique(masks, axis=0).shape, (12, 9))
        self.assertTrue(masks[0].all())
        self.assertTrue(torch.equal(edge[0], base[0]))
        self.assertTrue(torch.equal(edge[:, :4], base[:1, :4].expand(12, -1, -1, -1, -1)))
        self.assertTrue(torch.equal(tube[:, 4], edge[:, 4]))
        self.assertFalse(torch.equal(tube[:, :4], edge[:, :4]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fw.make_pairs(clips(), None, "far", 4)
        with self.assertRaises(ValueError):
            fw.make_pairs(clips(), TemporalMean(), "invalid", 4)
        with self.assertRaises(ValueError):
            fw.delta(np.ones((3, 2)))
        with self.assertRaises(ValueError):
            fw.similarity(np.zeros((4, 2), np.uint8), np.zeros((4, 1), np.uint8))


class ScoreTests(unittest.TestCase):
    def test_integer_moments_and_zero_norm(self):
        ref = np.array([[255, 0, 0], [0, 0, 0], [4, 0, 2], [4, 0, 2]], np.uint8)
        test = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 1], [1, 0, 0]], np.uint8)
        target = np.array([[1., 0., 0.], [0., 1., 0.]])
        result = fw.similarity(ref, test, target, test)
        self.assertEqual(result["dot"], [-510, 0])
        self.assertEqual(result["ref2"], [65025, 0])
        self.assertEqual(result["test2"], [4, 3])
        self.assertEqual(result["score"], [-1., 0.])
        self.assertEqual(result["transfer"], [-2., 1.])
        np.testing.assert_allclose(result["matched"], [1., 1.])
        self.assertEqual(result["matched_l1"], 0.)
        self.assertAlmostEqual(fw.pack(ref, test)["pooled"], -2 / np.sqrt(7))

    def test_rgb_adaptations_and_cache(self):
        rng = np.random.default_rng(16)
        ref = rng.integers(0, 256, (12, 33), dtype=np.uint8)
        cal = rng.integers(0, 256, (4, 12, 33), dtype=np.uint8)
        score = fw.prepare_owner(ref, cal)
        identical = score(ref)
        self.assertEqual(identical, fw.compare(ref, ref, cal))
        self.assertEqual(set(identical), {"modeldiff", "sac", "nfard", "cka", "mae", "cosine"})
        for name in ("modeldiff", "cka", "cosine"):
            self.assertAlmostEqual(identical[name], 1.)
        self.assertEqual(identical["mae"], 0.)
        self.assertAlmostEqual(identical["sac"], 0.)
        self.assertTrue(np.isfinite(identical["nfard"]))
        self.assertEqual(score(np.zeros_like(ref))["modeldiff"], 0.)
        with self.assertRaises(ValueError):
            score(np.full(ref.shape, np.nan))

    def test_surrogate_requires_masked_responses(self):
        masks = fw.zest_masks(12, 9, 99)
        outputs = masks.astype(float)
        self.assertAlmostEqual(fw.zest_similarity(masks, outputs, outputs), 1.)
        self.assertAlmostEqual(fw.zest_similarity(masks, outputs, 1. - outputs), -1.)
        self.assertEqual(fw.zest_similarity(masks, outputs, np.zeros_like(outputs)), 0.)


class ConstructionTests(unittest.TestCase):
    def test_coupled_correction_uses_spatial_estimate(self):
        class EchoEstimate(nn.Module):
            def forward(self, x):
                return x[:, -3:]

        x = clips()
        model = fw.Denoise(nn.Identity(), EchoEstimate())
        self.assertTrue(torch.equal(model(x), 4 * x[:, 2]))
        self.assertEqual(Local(18)(torch.zeros(2, 18, 8, 8)).shape, (2, 3, 8, 8))

    def test_controlled_schedule_without_fitting(self):
        seen = []

        def record(x, seed, steps, base, progress, directory, init):
            block = nn.Identity()
            seen.append((seed, steps, base, init, block))
            return block, []

        with patch.object(fw.restorer, "train", side_effect=record):
            models, losses = fw.fit_controlled(None)
        self.assertEqual(len(models), 42)
        self.assertEqual(len(losses), 22)
        self.assertEqual(sum(r[1] for r in seen), 48000)
        self.assertEqual(list(losses), [11001, 11002, *range(12001, 12017), *range(13001, 13005)])
        for i in range(4):
            self.assertIs(seen[18 + i][3], seen[2 + i][4])
            self.assertIs(models[f"b1t{i}"].t, models[f"b0t{i}"].t)
        self.assertIs(models["b0t8"].b, models["s0"].b)
        self.assertIsNot(models["s0"].b, models["s1"].b)
        self.assertTrue(all(item[2] is models["s0"].b for item in seen[2:]))

    def test_two_temporal_stages_use_distinct_copies(self):
        first, second = Triplet(.2), Triplet(.5)
        net = fw.build_cross(first, second)
        x = torch.ones(1, 5, 3, 17, 22, requires_grad=True)
        y = net(x)
        expected = 1.5 * (.6 + 25 / 255) + 25 / 255
        torch.testing.assert_close(y, torch.full_like(y, expected))
        y.sum().backward()
        self.assertTrue((x.grad.abs().sum((0, 2, 3, 4)) > 0).all())
        self.assertIsNone(first.scale.grad)
        self.assertIsNone(second.scale.grad)
        self.assertIsNot(net.temp2.scale, second.scale)

    def test_unrecognized_upstream_bytes_rejected_before_loading(self):
        with patch.object(Path, "exists", return_value=False), \
                patch.object(Path, "read_bytes", return_value=b"unrecognized"), \
                patch.object(torch, "load") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fw.load_pair(".", device="cpu")
            load.assert_not_called()


class CodecTests(unittest.TestCase):
    def test_raw_delivery(self):
        a = np.zeros((2, 5, 16, 16, 3), dtype=np.uint8)
        out, n = fw.encode(a, 0)
        self.assertIs(out, a)
        self.assertEqual(n, a.nbytes)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg and FFprobe")
    def test_group_boundaries_and_prefix(self):
        codecs = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True)
        if b"libx264 " not in codecs.stdout:
            self.skipTest("requires libx264")
        q, _ = fw.make_pairs(clips(), None, "random", 72)
        a = fw.render(TemporalMean(), q)
        b = fw.render(SpatialOnly(), q)
        for qp in (32, 38, -32):
            decoded, n = fw.encode(np.concatenate([a, b]), qp, inspect=True)
            self.assertGreater(n, 0)
            if qp > 0:
                np.testing.assert_array_equal(decoded[:len(a)], fw.encode(a, qp)[0])
                np.testing.assert_array_equal(decoded[len(a):], fw.encode(b, qp)[0])
                np.testing.assert_array_equal(decoded[::2, :2], decoded[1::2, :2])
                np.testing.assert_array_equal(decoded[len(a)::2, 2], decoded[len(a) + 1::2, 2])


if __name__ == "__main__":
    unittest.main()
