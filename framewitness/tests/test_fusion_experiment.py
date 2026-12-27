"""Small synthetic CPU controls for training, projection and video delivery."""
import contextlib
import io
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import fusion_experiment as study
from fusion_family import _state_hash, fresh, quality
from fusion_render import Bank
from profile_response import Registration, fit_basis, make_profile, readout


class Triplet(nn.Module):
    """Tiny residual operator with a center bypass and normalization buffers."""
    def __init__(self, num_input_frames=3):
        super().__init__()
        self.conv = nn.Conv2d(num_input_frames*3+1, 6, 1)
        self.bn = nn.BatchNorm2d(6)
        self.outc = nn.Sequential(nn.Conv2d(6, 5, 1), nn.ReLU(), nn.Conv2d(5, 3, 1))

    def forward(self, left, middle, right, noise):
        x = torch.cat([left, middle, right, noise], 1)
        return middle - self.outc(self.bn(self.conv(x)))


class Pair(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.temp1, self.temp2 = Triplet(), Triplet()
        self.eval()


def constant_quality(model, dev, seed):
    return dict(front=[24.]*len(dev), fusion=[24.25]*len(dev))


class FusionExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        cls.fronts = [Pair(32), Pair(45)]
        cls.windows = torch.randint(0, 256, (3, 52, 56, 5, 3), dtype=torch.uint8,
                                    generator=torch.Generator().manual_seed(52))
        cls.dev = torch.rand(2, 5, 3, 32, 32, generator=torch.Generator().manual_seed(905))

    def test_fixed_training_specification(self):
        for j in range(32):
            i, cfg, name = study.specification(j)
            self.assertEqual(i, j if j < 28 else j-28)
            self.assertEqual(cfg.seed, 17230+j if j < 28 else 18330+i)
            self.assertEqual(cfg.steps, 3500 if j < 28 else 400)
            self.assertEqual(cfg.zero_last, j < 28)
            self.assertEqual((cfg.batch_size, cfg.crop, cfg.record_every), (12, 48, 20))
            self.assertEqual(name, f"fusion-{cfg.seed}-{cfg.steps}.pt")
        for invalid in (-1, True, 32, "3"):
            with self.assertRaises(ValueError):
                study.specification(invalid)

    def test_utility_decision_boundaries(self):
        def records(x, y):
            # Exchanged-front quality must never trigger this decision.
            bad = {"front": [0.], "fusion": [2.]}
            return {0: {0: {"front": [0.], "fusion": [x]}, 1: bad},
                    1: {0: bad, 1: {"front": [0.], "fusion": [y]}}}
        self.assertTrue(study.low_utility(records(-1., math.nextafter(.05, 0.))))
        self.assertFalse(study.low_utility(records(.05, -1.)))
        self.assertFalse(study.low_utility(records(.04, .051)))
        with self.assertRaises(ArithmeticError):
            study.low_utility(records(.1, math.nan))

    def test_low_utility_skips_panels_and_reserved_fits(self):
        zero = dict(front=[24.]*2, fusion=[24.]*2)
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(study, "STEPS", 2), patch.object(study, "evaluate") as evaluate, \
                patch.object(study, "quality", return_value=zero) as measured:
            directory = Path(tmp)
            report = study.run(self.windows, self.dev, self.fronts, directory)
            evaluate.assert_not_called()
            self.assertEqual(measured.call_count, 4)
            self.assertEqual(report["decision"], "low_utility")
            self.assertEqual((report["rows"], report["training"]), (0, 2))
            self.assertEqual(len(list(directory.glob("*.pt"))), 2)
            self.assertFalse((directory/"rankings.json").exists())
            with self.assertRaisesRegex(ValueError, "complete"):
                study.restore(directory, self.fronts, [0], "cpu")

    def test_complete_small_run_and_restore(self):
        # Use an identity delivery stub here only. A separate control below
        # exercises the real encoder and decoder on synthetic clips.
        def identity(a, qp):
            self.assertIn(qp, (32, 38))
            return a, a.nbytes

        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(study, "STEPS", 2), patch.object(study, "EXTRA", 1), \
                patch.object(study, "quality", side_effect=constant_quality) as measured, \
                patch.object(study, "encode", identity):
            directory = Path(tmp)
            summary = study.run(self.windows, self.dev, self.fronts, directory)
            self.assertEqual((summary["training"], summary["development_quality"], summary["rows"]),
                             (32, 20, 1728))
            self.assertEqual(summary["decision"], "development")
            self.assertEqual(measured.call_count, 40)
            self.assertTrue(all(c.args[2] == 90763 for c in measured.call_args_list))
            logs = json.loads((directory/"training.json").read_text())
            self.assertEqual(set(map(int, logs["quality"])), set(range(16)) | set(range(28, 32)))
            records = logs["records"]
            self.assertEqual(len({v["history"][-1]["fusion_hash"] for v in records.values()}), 32)
            for i in range(4):
                parent = records[str(i)]["history"][0]
                history = records[str(28+i)]["history"]
                self.assertEqual(parent, history[0])
                self.assertEqual(parent["fusion_hash"], history[1]["initial_fusion_hash"])
                self.assertEqual((parent["initial_lr"], history[1]["initial_lr"]), (.0008, .00015))
            restored = study.restore(directory, self.fronts, [0, 16, 27, 28], "cpu")
            for j, model in restored.items():
                self.assertEqual(_state_hash(model.temp2), records[str(j)]["history"][-1]["fusion_hash"])
                self.assertEqual(_state_hash(model.temp1), _state_hash(self.fronts[j%2].temp1))
            self.assertEqual(len(list(directory.glob("*.npz"))), 24)
            for i in range(4):
                for mode in study.QUERIES:
                    stem = f"{mode}_{i}"
                    record = json.loads((directory/(stem+".json")).read_text())
                    self.assertEqual(record["query_seed"], 91921)
                    self.assertEqual(len(record["power"]), 5 if mode == "profile" else 0)
                    items = record["records"]["0"]["items"]
                    expected = {f"source{k}" for k in (i, 28+i, *range(4, 16))}
                    expected |= {f"other{k}" for k in (i, 28+i, *range(8, 16))}
                    self.assertEqual(set(items), expected)
                    with np.load(directory/(stem+".npz"), allow_pickle=False) as archive:
                        self.assertEqual(len(archive.files), 74)
                        q = archive["q"]
                        if mode in ("far", "random", "profile", "subtract"):
                            np.testing.assert_array_equal(q[::2, :4], q[1::2, :4])
                        for key, row in items.items():
                            y = archive["q0_"+key]
                            energy = ((y[::2].astype(np.int64)-y[1::2])**2).sum((1, 2, 3))
                            self.assertEqual(row["energy"], energy.tolist())
                            self.assertEqual(row["scores"], row["with_channel"])
            result = json.loads((directory/"rankings.json").read_text())
            self.assertEqual(len(result["32"]["profile"]), 15)
            self.assertEqual(result["0"], result["38"])
            first = directory / records["0"]["name"]
            first.write_bytes(b"damaged synthetic checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                study.restore(directory, self.fronts, [0], "cpu")

    def test_query_and_front_roles(self):
        heads = {j: fresh(self.fronts[j%2], 407+j)
                 for j in (*range(16), *range(28, 32))}
        for i in range(4):
            bank = study.build_bank(heads, self.fronts, i)
            self.assertEqual(len(bank), 24)
            for name, model in bank.items():
                index = int(name.removeprefix("source").removeprefix("other"))
                expected = self.fronts[(i+int(name.startswith("other")))%2]
                self.assertEqual(_state_hash(model.temp2), _state_hash(heads[index].temp2))
                self.assertEqual(_state_hash(model.temp1), _state_hash(expected.temp1))
        owner = bank["source3"]
        controls = [bank[k] for k in study.CONTROLS]
        q, w = study.make_pairs(self.dev, owner, "far", 91921)
        p, target, _ = make_profile(self.dev, owner, controls, 91921, mode="carrier")
        self.assertTrue(torch.equal(q, p) and torch.equal(w, target))
        with self.assertRaises(ValueError):
            Bank(bank, dict.fromkeys(bank, 0))

    def test_zero_last_and_quality(self):
        model = fresh(self.fronts[0], 321, zero_last=True)
        row = quality(model, self.dev, 90763)
        self.assertEqual(row["front"], [values[1] for values in row["triplets"]])
        self.assertEqual(row["front"], row["fusion"])
        self.assertEqual(row, quality(model, self.dev, 90763))

    def test_residual_basis_and_zero_energy(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(2, 16))
        basis = rng.normal(size=(2, 16, 4))
        residual, coeff = fit_basis(x, basis)
        np.testing.assert_allclose(residual + (basis @ coeff[..., None])[..., 0], x, atol=1e-12)
        np.testing.assert_allclose(basis.transpose(0, 2, 1) @ residual[..., None], 0, atol=1e-12)
        obs = rng.integers(0, 255, (4, 32, 32, 3), dtype=np.uint8)
        reg = Registration(obs, [obs, obs])
        row = readout(reg.record(), reg.moments(obs))
        self.assertEqual(row["gain"], 0.)
        self.assertFalse(row["observable"])
        self.assertAlmostEqual(row["tile"], 1.)

    def test_ranking_uses_other_front_positive_and_half_ties(self):
        panel = {}
        for i in range(4):
            records = {k: dict(gain=0.) for k in [f"source{i}", f"other{i}", f"other{28+i}"]}
            for j in range(8, 16):
                records[f"source{j}"] = dict(gain=-1.)
                records[f"other{j}"] = dict(gain=0.)
            records[f"source{i}"]["gain"] = 5.
            records[f"other{28+i}"]["gain"] = -2.
            panel[f"far_{i}"] = {0: records}
        with patch.object(study, "QUERIES", ("far",)), patch.object(study, "CHANNELS", (0,)):
            result = study.rankings(panel)[0]["far"]["gain"]
        self.assertEqual(result["exact"]["other"]["macro"], dict(pair=.5, top1=1/9, margin=0.))
        self.assertEqual(result["exact"]["source"]["macro"], dict(pair=1., top1=1., margin=1.))
        self.assertEqual(result["continued"]["other"]["macro"], dict(pair=0., top1=0., margin=-2.))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg and FFprobe")
    def test_real_codec_on_synthetic_clips(self):
        diagnostics = study.synthetic(self.fronts, "cpu")
        self.assertTrue(diagnostics["codec"] and diagnostics["zero_null"])
        self.assertEqual(diagnostics["gradient_steps"], 6)


if __name__ == "__main__":
    unittest.main()
