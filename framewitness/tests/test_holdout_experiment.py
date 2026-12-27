"""Local synthetic controls for fixed-group evaluation and score replay."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import holdout_experiment as study
import holdout_ledger as ledger
import holdout_results as results
import calibration_experiment as calibration
import fusion_experiment as fusion
from rank import VALIDATION_VIDEOS
import temporal_support
import tile_replay
from fusion_family import fresh, _state_hash

if __package__:
    from .test_fusion_experiment import Pair, constant_quality
else:
    from test_fusion_experiment import Pair, constant_quality


class HoldoutTests(unittest.TestCase):
    def test_both_training_outputs_and_disjoint_loader(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        fronts = [Pair(32), Pair(45)]
        videos = list(VALIDATION_VIDEOS)
        gen = torch.Generator().manual_seed(231)
        x = torch.randint(0, 256, (3, 50, 52, 5, 3), dtype=torch.uint8, generator=gen)
        dev = torch.rand((2, 5, 3, 32, 32), generator=gen)
        cfg = dict(videos=videos, device="cpu", n_train=444, fronts=[_state_hash(f.temp1) for f in fronts],
                   public_fusion=[_state_hash(f.temp2) for f in fronts])
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(fusion, "STEPS", 2), patch.object(fusion, "EXTRA", 1), \
                patch.object(fusion, "quality", constant_quality), patch.object(calibration, "STEPS", 2):
            root = Path(tmp)
            other = root/"calibration"
            other.mkdir()
            study.save(root/"configuration.json", cfg)
            _, _, _, decision = fusion.fit(x, dev, fronts, root)
            study.save(root/"summary.json", dict(decision=decision, training=32, rows=1728))
            prior = calibration.previous(root, fronts, videos, "cpu")
            calibration.fit(x, fronts, other, prior)
            study.save(other/"configuration.json", dict(cfg, count=38, first_seed=29000,
                       training_sha256=study.digest(root/"training.json")))
            with patch.object(fusion, "load_checkpoint", wraps=fusion.load_checkpoint) as spy:
                models, digests = study.bank(fronts, root, other, videos, "cpu")
                names = [call.args[1].name for call in spy.call_args_list]
                self.assertEqual(names, [fusion.specification(i)[2] for i in study.TRAINED])
            self.assertEqual(tuple(models), study.TRAINED + study.CAL)
            self.assertEqual(len(set(digests.values())), 62)
            with (other/"calibration.json").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "calibration records"):
                study.bank(fronts, root, other, videos, "cpu")

    def test_groups(self):
        rows = [dict(video=str(i), start=j) for i in range(128) for j in range(6)]
        groups = study.groups(rows)
        self.assertEqual(len(groups), 16)
        self.assertTrue(all(len(g) == 8 for g in groups))
        self.assertEqual(sorted(sum(groups, [])), list(range(2, 768, 6)))
        self.assertEqual((ledger.per_group(0), ledger.per_group(15)), (190636, 191281))
        rows[:6] = rows[6:12]
        with self.assertRaises(ValueError):
            study.groups(rows)
        with self.assertRaises(ValueError):
            ledger.per_group(16)

    def test_signed_byte_range_and_tile_scaling(self):
        pairs = np.zeros((16, 5, 16, 16, 3), np.uint8)
        pairs[::2, 1] = 255
        pairs[1::2, 2] = 255
        grains = ledger.grains(pairs)
        self.assertEqual(grains.dtype, np.int32)
        self.assertTrue((grains[:, 0] == 16320000).all())
        self.assertTrue((grains[:, 1] == -16320000).all())
        values = tile_replay.read_tile(dict(x=grains), "x")
        self.assertTrue((values[:, 0] == 255).all())
        self.assertTrue((values[:, 1] == -255).all())
        grains[0, 1, 0, 0] -= 1
        with self.assertRaises(ValueError):
            tile_replay.read_tile(dict(x=grains), "x")

    def test_stratum_ranks_ties_and_abstention(self):
        x = np.zeros((16, 4, 2, 52))
        x[:, :, :, 0] = 2
        x[:, :, :, 1] = 1
        x[:, :, 0, 14] = 1
        valid = np.ones_like(x, dtype=bool)
        valid[0, 0, 1, 0] = False
        record = results.matrix(x, valid)
        self.assertEqual(record["p"][1, 0, 1, 0], .05)
        self.assertEqual(record["p"][0, 0, 1, 0], 1.)
        self.assertEqual(record["p"][1, 0, 1, 1], .10)
        self.assertEqual(record["counts"][0, 0, 1, 1].tolist(), [[1, 0], [0, 0]])
        self.assertEqual(record["counts"][0, 1, 1, 1].tolist(), [[0, 1], [0, 0]])
        self.assertFalse(record["alert"][:, :, :, 1].any())
        table = results.summary(record)
        self.assertEqual(table["010"]["tpr"], 63/64)
        self.assertEqual(table["010"]["fpr"], 0.)
        self.assertEqual(table["010"]["win"], 1.)
        self.assertEqual(table["010"]["top"], 1.)
        tied = results.summary(results.matrix(np.zeros_like(x)))
        self.assertEqual(tied["011"]["win"], .5)
        self.assertAlmostEqual(tied["011"]["top"], 1/13)
        self.assertFalse(results.decision({"32_direction": table, "38_direction": table,
                                           "32_rgb": table}, "direction")["ranking"])

    def test_complete_panel_and_replay(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        fronts = [Pair(32), Pair(45)]
        heads = {i: fresh(fronts[i%2], 400+i) for i in study.TRAINED+study.CAL}
        with self.assertRaises(ValueError):
            study.copies(0, {**heads, 8: heads[16]}, fronts)
        group = study.copies(1, heads, fronts)
        for f, models in enumerate(group[0]):
            for m, j in zip(models, (1, 4, 5, 6, 7)):
                self.assertEqual(_state_hash(m.temp1), _state_hash(fronts[1-f].temp1))
                self.assertEqual(_state_hash(m.temp2), _state_hash(heads[j].temp2))
        dev = torch.rand(8, 5, 3, 32, 32, generator=torch.Generator().manual_seed(917))
        def identity(x, qp):
            return x, x.nbytes
        with TemporaryDirectory() as tmp, patch.object(temporal_support, "encode", identity):
            folder = Path(tmp)
            trace, arrays = ledger.one(2, 1, dev, group, folder, workers=1)
            self.assertEqual(len(arrays), 344)
            self.assertEqual(trace["mode"], "gap2")
            self.assertEqual(tuple(trace["records"]), (0, 32, 38))
            self.assertEqual(len(trace["records"][0]["scores"]), 104)
            replay = results.verified_panel(folder, 2, 1, side=32)
            self.assertEqual(replay["geometry"], trace["geometry"])
            self.assertEqual(replay["records"]["32"], trace["records"][32])
            for name, row in replay["records"]["32"]["scores"].items():
                self.assertNotIn(name, ("f0t8", "f1t15"))
                values = results.score_row(row, replay["geometry"], "direction", int(name[1]))
                self.assertEqual(values["direction"][0], max(v["direction"] for v in row["values"]))
                self.assertEqual(values["direction"][0], values["codec_direction"][0])
                self.assertTrue({"ctrl_raw", "ctrl_1", "ctrl_2", "calls2", "calls4", "calls8"} <= values.keys())
            record = trace["records"][32]["scores"]["f1t16"]["values"][0]
            record["direction"] += .01
            with self.assertRaisesRegex(ValueError, "score discrepancy"):
                tile_replay.audit(trace, arrays)
            arrays["q"][0, 0, 0, 0, 0] ^= 1
            with self.assertRaisesRegex(ValueError, "altered"):
                tile_replay.audit(trace, arrays)
