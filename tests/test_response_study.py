"""Synthetic checks for differential readouts and the eight-window protocol."""
import contextlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from local_response import READOUTS, blocks, bounded, readouts
import rank
import response_study as study


def evidence():
    # Original transferred correction averages 0.25. Its continued copy
    # averages zero. On base 0 there is a tie for first, while base 1 has
    # eight negatives tied at zero. Control scores must not enter the ranks.
    full = [1.] * 8
    mixed = [1., 1., 1., 1., 1., -1., -1., -1.]
    zero = [0.] * 8
    registry = {}
    for mode in ("far", "random", "refresh", "both", "suffix"):
        for i in range(4):
            panel = registry[f"{mode}_{i}"] = {}
            for channel in ("0", "32", "38"):
                rows = panel[channel] = {}
                for key in rank._slots(i):
                    vector = zero
                    if key in (f"b1t{i}", "b0t8"):
                        vector = mixed
                    if key in ("b0t4", "s1", f"b0t{16+i}"):
                        vector = full
                    rows[key] = {k: list(vector) for k in READOUTS}
    registry["both_2"]["38"]["b1t2"]["sign"] = [-1.]*8
    return registry


class ResponseStudyTests(unittest.TestCase):
    def test_signed_subtraction_and_reference_moments(self):
        pixels = np.zeros((16, 128, 128, 3), np.uint8)
        pixels[1::2] = 255
        reference = study.difference(pixels)
        self.assertEqual(reference.dtype, np.int16)
        self.assertTrue((reference == -255).all())
        norm = 128*128*3*255**2
        baseline = dict(score=[-1.]*8, ref2=[norm]*8, test2=[norm]*8, dot=[-norm]*8)
        row = study.measure(reference, -reference, baseline)
        self.assertEqual(set(row), set(READOUTS))
        np.testing.assert_allclose(row["bounded_inner"], -255**2 / (255**2+1), atol=1e-13)
        with self.assertRaisesRegex(ValueError, "moments"):
            study.measure(reference, -reference, dict(baseline, dot=[-norm+1]*8))
        with self.assertRaisesRegex(ValueError, "similarity"):
            study.measure(reference, -reference, dict(baseline, score=[1.]*8))
        for wrong in (pixels[:14], pixels[..., 0], pixels.astype(np.int16)):
            with self.assertRaises(ValueError):
                study.difference(wrong)

    def test_aligned_inverted_and_zero(self):
        a = np.ones((3, 16, 16, 3), dtype=np.int16)
        b = a.copy()
        b[1] *= -1
        b[2] *= 0
        for key, result in readouts(a, b).items():
            scale = .5 if key == "bounded_inner" else 1
            np.testing.assert_allclose(result, [scale, -scale, 0], atol=1e-13)
        for value in readouts(0*a, b).values():
            np.testing.assert_equal(value, np.zeros(3))

    def test_outlier_and_tile_order(self):
        a = np.ones((1, 16, 16, 3), dtype=np.int16)
        b = a.copy()
        b[:, :8, :8] = -255
        scores = readouts(a, b)
        self.assertLess(scores["plain"][0], 0)
        self.assertGreater(scores["robust"][0], 0)
        self.assertAlmostEqual(scores["sign"][0], .5)
        expected = (1.5 - 255/np.sqrt(2*(255**2 + 1)))/4
        self.assertAlmostEqual(scores["bounded_inner"][0], expected)
        grid = blocks(np.arange(256).reshape(1, 16, 16), 8)
        self.assertEqual(grid[0, :, 0].tolist(), [0, 8, 128, 136])

    def test_randomized_manual_tile_calculation(self):
        gen = np.random.default_rng(42)
        first, second = gen.integers(-15, 16, size=(2, 3, 16, 24, 3), dtype=np.int16)
        # The independent matrix product can round exact color cancellation
        # differently from the reference contraction. Test those pixels below.
        for frame in (first, second):
            frame[frame @ np.array([299, 587, 114]) == 0] = 0
        scores = readouts(first, second)

        def split(frame):
            y = frame @ np.array([.299, .587, .114])
            tiles = np.array([y[i:i+8, j:j+8] for i in (0, 8) for j in (0, 8, 16)])
            soft = np.array([tile / np.sqrt(1 + np.mean(tile**2)) for tile in tiles])
            return y, tiles.mean((1, 2)), soft, soft.mean((1, 2))

        def cos(u, v):
            x, y = u.astype(float).ravel(), v.astype(float).ravel()
            return (x @ y)/np.sqrt((x @ x)*(y @ y))

        for i, (x, y) in enumerate(zip(first, second)):
            a, ta, sa, ma = split(x)
            b, tb, sb, mb = split(y)
            expected = dict(plain=cos(x, y), luma=cos(a, b), robust=cos(sa, sb),
                            pooled_luma=cos(ta, tb), robust_pooled=cos(ma, mb),
                            sign=cos(np.sign(a), np.sign(b)), bounded_inner=np.mean(sa*sb))
            for key, value in expected.items():
                self.assertAlmostEqual(scores[key][i], value, places=12)

    def test_sign_at_luminance_cancellation(self):
        a = np.ones((1, 8, 8, 3), dtype=np.int16)
        b = a.copy()
        b[:, :4] = [-15, 9, -7]
        luma = np.einsum("nhwc,c->nhw", b, np.array([.299, .587, .114]))
        v = np.sign(luma).ravel()
        expected = v.sum() / (8 * np.linalg.norm(v))
        self.assertAlmostEqual(readouts(a, b)["sign"][0], expected, places=14)

    def test_invalid_input(self):
        a = np.zeros((2, 16, 16, 3), dtype=np.int16)
        for x in (a.astype(np.uint8), a[:, :-1], a[:0], a[..., :2], a.astype(float)+np.nan):
            with self.assertRaises(ValueError):
                readouts(x, x)
        with self.assertRaises(ValueError):
            readouts(a, a[:1])
        for scale in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                bounded(a, floor=scale)

    def test_summary_and_ties(self):
        report = study.summarize(evidence())
        self.assertEqual(report["rows"], 1560)
        for result in report["results"]["far"]["32"].values():
            self.assertEqual(result["exact_0"]["macro"], [.9375, .5, 0])
            self.assertEqual(result["continued_0"]["macro"], [.4375, 0, -.25])
            self.assertEqual(result["exact_1"]["macro"], [1, 1, .25])
            self.assertEqual(result["continued_1"]["macro"], [.5, 1/9, 0])
        contrast = report["results"]["both"]["38"]["sign"]["exact_1"]
        self.assertEqual(contrast["owner"][2], [0, 0, -1])
        self.assertEqual(contrast["macro"], [.75, .75, -.0625])

    def test_summary_requires_complete_rows(self):
        for edit in (lambda x: x.pop("far_0"),
                     lambda x: x["far_0"].pop("38"),
                     lambda x: x["far_0"]["0"].pop("s0"),
                     lambda x: x["far_0"]["0"]["s0"].pop("luma"),
                     lambda x: x["far_0"]["0"]["s0"]["robust"].pop(),
                     lambda x: x["far_0"]["0"]["s0"]["plain"].__setitem__(0, True),
                     lambda x: x["far_0"]["0"]["s0"]["sign"].__setitem__(1, np.nan)):
            values = evidence()
            edit(values)
            with self.assertRaises(ValueError):
                study.summarize(values)

    def test_model_and_channel_assignment(self):
        # Exercise the orchestration without importing a model or invoking a codec.
        saved = evidence()
        seen = []

        def paired(x, owner, mode, seed):
            self.assertEqual(seed, 19001)
            seen.append((mode, owner))
            return (mode, owner), None

        def deliver(models, slots, query, channels, validation_protocol):
            self.assertTrue(validation_protocol)
            self.assertEqual(list(channels), [0, 32, 38])
            i = int(query[1][-1])
            self.assertEqual(slots, rank._slots(i))
            raw = {k: np.full((1, 5), i if k == query[1] else 10) for k in slots}
            for qp in channels:
                yield qp, raw, {k: np.full((1, 5), qp) for k in slots}

        def measure(ref, served, baseline):
            self.assertEqual(int(ref[0]), int(seen[-1][1][-1]))
            self.assertIn(int(served[0]), (0, 32, 38))
            return baseline

        modules = {"comparisons": SimpleNamespace(candidates=rank._slots, deliver=deliver,
                                                  check_controls=lambda v, qp, mode: None),
                   "framewitness.restorer": SimpleNamespace(make_pairs=paired)}
        owners = {f"b0t{i}": f"b0t{i}" for i in range(4)}
        with patch.dict(sys.modules, modules), patch.object(study, "difference", lambda x: x), \
                patch.object(study, "measure", measure), contextlib.redirect_stdout(io.StringIO()):
            result = study.regenerate(None, owners, {"standard": saved})
        self.assertEqual(result, saved)
        self.assertEqual(len(set(seen)), 20)

    def test_refuse_existing_destination(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            args = ["--clips", tmp, "--models", tmp, "--validation", tmp, "--out", tmp]
            with self.assertRaises(SystemExit):
                study.main(args)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
