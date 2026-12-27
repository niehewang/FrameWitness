"""Synthetic compatibility and disjoint-state tests for the calibration bank."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import calibration_experiment as study
import fusion_experiment as fusion
from fusion_family import _state_hash
from rank import VALIDATION_VIDEOS

if __package__:
    from .test_fusion_experiment import Pair, constant_quality
else:
    from test_fusion_experiment import Pair, constant_quality


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.fronts = [Pair(32), Pair(45)]
        cls.clips = torch.randint(0, 256, (3, 52, 56, 5, 3), dtype=torch.uint8,
                                  generator=torch.Generator().manual_seed(52))
        cls.dev = torch.rand(2, 5, 3, 32, 32, generator=torch.Generator().manual_seed(905))

    def test_fixed_fit_schedule(self):
        for i in range(38):
            cfg, name = study.specification(i)
            self.assertEqual((cfg.seed, cfg.steps, cfg.zero_last), (29000+i, 3500, True))
            self.assertEqual((cfg.batch_size, cfg.crop, cfg.record_every), (12, 48, 20))
            self.assertEqual(name, f"fusion-{29000+i}-3500.pt")
        for invalid in (True, 38, -1, "1"):
            with self.assertRaises(ValueError):
                study.specification(invalid)

    def test_small_bank_and_development_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(fusion, "STEPS", 2), patch.object(fusion, "EXTRA", 1), \
                patch.object(study, "STEPS", 2), patch.object(fusion, "quality", constant_quality):
            root = Path(tmp)
            config = dict(fronts=[_state_hash(f.temp1) for f in self.fronts],
                          public_fusion=[_state_hash(f.temp2) for f in self.fronts],
                          videos=VALIDATION_VIDEOS, n_train=444, device="cpu")
            fusion.save(root/"configuration.json", config)
            _, _, _, decision = fusion.fit(self.clips, self.dev, self.fronts, root)
            fusion.save(root/"summary.json", dict(decision=decision, training=32, rows=1728))
            videos = list(VALIDATION_VIDEOS)
            with patch.object(torch, "load", side_effect=AssertionError("Unexpected prior model read")):
                prior = study.previous(root, self.fronts, videos, "cpu")
                with self.assertRaises(ValueError):
                    study.previous(root, self.fronts[::-1], videos, "cpu")
            self.assertEqual(tuple(map(len, prior)), (64, 32))
            out = root/"outputs"
            out.mkdir()
            report = study.fit(self.clips, self.fronts, out, prior)
            self.assertEqual((report["n"], report["updates"], report["scores"]), (38, 76, 0))
            self.assertEqual(report["by_front"], [19, 19])
            self.assertIsNone(report["peak"])
            self.assertEqual(len(list(out.glob("*.pt"))), 38)
            rows = json.loads((out/"calibration.json").read_bytes())
            states = set()
            for i, row in enumerate(rows):
                self.assertEqual((row["index"], row["front"], row["stratum_draw"]), (i, i%2, i//2))
                self.assertEqual(row["sha256"], study.digest(out/row["filename"]))
                self.assertNotIn(row["sha256"], prior[1])
                segment = row["record"]
                self.assertEqual(segment["loss_steps"], [2])
                self.assertEqual(segment["front_hash"], config["fronts"][i%2])
                states.update((segment["initial_fusion_hash"], segment["fusion_hash"]))
            self.assertEqual(len(states), 76)
            self.assertFalse(states & prior[0])
            # Introduce collisions in the metadata. No corrupted bank may get a summary.
            for key in ("initial_fusion_hash", "fusion_hash"):
                bad = root/key
                bad.mkdir()
                other = (prior[0] | {rows[0]["record"][key]}, prior[1])
                with self.assertRaisesRegex(ArithmeticError, "Reused"):
                    study.fit(self.clips, self.fronts, bad, other)
                self.assertFalse((bad/"summary.json").exists())

    def test_preconditions_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()), \
                patch.object(study, "prepare") as prepare:
            fusion.save(Path(tmp)/"summary.json", dict(decision="low_utility"))
            args = ["--clips", tmp, "--models", tmp, "--fusion", tmp, "--out"]
            for destination in (tmp, str(Path(tmp)/"new")):
                with self.assertRaises(SystemExit):
                    study.main(args+[destination])
            prepare.assert_not_called()
            self.assertFalse((Path(tmp)/"new").exists())
