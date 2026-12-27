"""Synthetic temporal support, delivery, ranking and selection checks."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fusion_family import fresh
import support_experiment as study
import temporal_support as ts

if __package__:
    from .test_fusion_experiment import Pair
else:
    from test_fusion_experiment import Pair


def identity(x, qp, inspect=False):
    return x.copy(), x.nbytes


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.fronts = [Pair(32), Pair(45)]
        cls.dev = torch.rand(2, 5, 3, 32, 32, generator=torch.Generator().manual_seed(905))
        cls.heads = {j: fresh(cls.fronts[j%2], 407+j) for j in study.SELECTED}

    def test_symmetric_queries_and_grid(self):
        refs, _, _ = study.assemble(0, self.heads, self.fronts)
        reference, carrier = ts.pulse(self.dev, refs, 92800, "refresh")
        for name in ts.MODES:
            pairs, target = ts.pulse(self.dev, refs, 92800, name)
            ts.audit_input(pairs, name)
            self.assertTrue(torch.equal(target, carrier))
            if name != "refresh":
                code = (pairs*255).round()
                self.assertTrue(torch.equal(code[::2]+code[1::2], 2*(reference[::2]*255).round()))
        codes = torch.arange(256).view(1, 1, 1, 16, 16).expand(2, 5, 3, -1, -1).clone().float()
        ts.audit_input(codes/255, "suffix")
        for position, level, reason in ((0, 2, "prefix"), (4, 1, "midpoint"),
                                        (4, 42, "radius"), (4, 1.5, "grid")):
            bad = codes.clone()
            bad[1, position, 0, 0, 0] = level
            with self.assertRaisesRegex(ValueError, reason):
                ts.audit_input(bad/255, "suffix")
        codes[1, 3, 0, 0, 0] = 2
        ts.audit_input(codes/255, "suffix")
        with self.assertRaisesRegex(ValueError, "prefix"):
            ts.audit_input(codes/255, "far")

    def test_phase_hypothesis_is_shared_and_prefix_is_mode_specific(self):
        zero = np.zeros((2, 5, 16, 16, 3), np.uint8)
        raw = {f"f{f}t{j}": zero.copy() for f in range(2) for j in (0, 4, 5, 6, 7)}
        raw["f0t0"][0, 1], raw["f0t0"][1, 2] = 1, 1
        raw["f1t0"][1, 1], raw["f1t0"][0, 2] = 1, 1
        candidate = zero.copy()
        candidate[0, 1:3] = 1
        scoring = ts.PairedReadout(0, raw)
        scores = scoring.score(candidate)["scores"]
        self.assertAlmostEqual(scores["early"], 1.)
        self.assertAlmostEqual(scores["direction"], 1.)
        self.assertAlmostEqual(scores["paired"], 0.)
        self.assertAlmostEqual(scores["phase"], 0.)
        self.assertEqual(set(scoring.score(zero)["scores"].values()), {0.})
        self.assertEqual(ts.audit_prefix(candidate, "suffix"), [0, 768, 768, 0, 0])
        with self.assertRaises(ArithmeticError):
            ts.audit_prefix(candidate, "far")
        candidate[0, 0] = 2
        with self.assertRaises(ArithmeticError):
            ts.audit_prefix(candidate, "twin")
        ts.audit_prefix(candidate, "refresh")

    def test_group_source_order_and_exclusions(self):
        names = {"DAVIS-test": 30, "REDS4": 4, "Set8": 8, "UDM10": 10, "Vid4": 4}

        def fake(root, name):
            rows = []
            for i in range(names[name]):
                video = "park_joy" if name == "Set8" and i == 0 else str(i)
                rows.extend([dict(video=video, hashes=[name+video])]*6)
            x = np.arange(len(rows), dtype=np.uint8).reshape(-1, 1, 1, 1, 1)
            return np.broadcast_to(x, (len(rows), 5, 192, 192, 3)), rows

        with patch.object(study, "load", fake), patch.object(study, "check_order") as check:
            groups = study.panels(None, "cpu")
        self.assertEqual(len(check.call_args.args[0]), 47)
        self.assertEqual(groups[0][0][0], ["DAVIS-test", "8", 50])
        self.assertEqual(groups[1][0][4], ["Vid4", "0", 2])
        self.assertEqual(groups[2][0][0], ["Set8", "1", 8])
        self.assertEqual(groups[2][0][7], ["UDM10", "3", 20])
        for ids, x in groups:
            self.assertEqual(tuple(x.shape), (8, 5, 3, 128, 128))
            self.assertEqual((x[:, 0, 0, 0, 0]*255).round().tolist(), [r[2] for r in ids])

    def test_jobs_and_worker_bounds(self):
        with patch.object(ts, "encode", identity):
            ts.parity()
        for args in ((0, 6), (True, 6), (5, 1), (2, 7)):
            with self.assertRaises(ValueError):
                ts.delivered({0: np.zeros((2, 5, 16, 16, 3), np.uint8)}, 32, *args)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg and FFprobe")
    def test_closed_gop_parallel_codec(self):
        ts.parity()

    def test_complete_synthetic_comparison(self):
        groups = [([], self.dev)]*3
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(ts, "encode", identity):
            folder = Path(tmp)
            study.evaluate(groups, self.heads, self.fronts, folder, workers=1)
            summary = json.loads((folder/"summary.json").read_bytes())
            self.assertEqual(summary["rows"], 5040)
            self.assertEqual(len(list(folder.glob("*.npz"))), 84)
            self.assertEqual(len(summary["selection"]["tested"]), 10)
            self.assertEqual(len(summary["selection"]["all"]), 109)
            for mode in ts.MODES:
                row = json.loads((folder/f"p2_{mode}_3.json").read_bytes())
                self.assertEqual(row["seed"], 92882)
                self.assertEqual(len(row["records"]["32"]), 20)
                self.assertEqual(row["records"]["0"], row["records"]["38"])
                obs = row["records"]["32"]["f1t3"]
                self.assertEqual(tuple(obs["scores"]), study.metrics(mode))
                self.assertEqual("modeldiff" in obs["scores"], mode in study.FULL)
            with np.load(folder/"p1_suffix_0.npz", allow_pickle=False) as archive:
                self.assertEqual(len(archive.files), 71)
                self.assertEqual(archive["q32_f1t8"].shape, (4, 2, 32, 32, 3))
                np.testing.assert_array_equal(archive["r_f0t0"], archive["q0_f0t0"])

    def test_eligibility_and_tie_order(self):
        def cells(mode):
            return {metric: {status: {"f1": {f: dict(win_rate=.7 if metric == "rgb" else .9,
                                                     top1=.6) for f in study.FRONTS}}
                             for status in ("exact", "tune")} for metric in study.metrics(mode)}
        values = {q: {m: cells(m) for m in ts.MODES} for q in (32, 38)}
        chosen = study.selection(values)["advanced"]
        self.assertEqual((chosen["mode"], chosen["metric"]), ("suffix", "direction"))
        for mode in study.COST:
            for kind in ("paired", "direction"):
                values[38][mode][kind]["exact"]["f1"]["f0"]["win_rate"] = .74
        report = study.selection(values)
        self.assertIsNone(report["advanced"])
        self.assertTrue(report["primary"]["passed"])
        self.assertFalse(report["primary"]["stress"])
        values[38]["gap2"]["paired"]["exact"]["f1"]["f0"]["win_rate"] = .75
        self.assertEqual(study.selection(values)["advanced"]["mode"], "gap2")
        values[32]["gap2"]["paired"]["tune"]["f1"]["f1"]["win_rate"] = .74
        self.assertIsNone(study.selection(values)["advanced"])
