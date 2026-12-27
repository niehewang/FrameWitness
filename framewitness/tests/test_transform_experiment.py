"""Synthetic CPU checks for transformed models, registration and paired analysis."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import holdout_experiment as original
import holdout_ledger
from holdout_results import matrix, verified_panel
import temporal_support
import transform_experiment as study
import transform_results as results
from fusion_family import fresh, _state_hash
from fusion_transforms import prune, quantize

if __package__:
    from .test_fusion_experiment import Pair
else:
    from test_fusion_experiment import Pair


def tagged_channel(x, qp):
    """Local byte tag for checking dispatch and order without invoking a codec."""
    return np.bitwise_xor(x, np.uint8(qp)), x.nbytes


class TransformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.fronts = [Pair(204), Pair(308)]
        cls.all_heads = {j: fresh(cls.fronts[j % 2], 5600+j) for j in original.TRAINED+original.CAL}
        cls.heads = {j: cls.all_heads[j] for j in original.TRAINED}
        cls.initial = {str(j): _state_hash(m.temp2) for j, m in cls.all_heads.items()}
        cls.models, cls.records = study.altered(cls.heads)
        cls.x = torch.rand(8, 5, 3, 32, 32, generator=torch.Generator().manual_seed(904))

    def test_independent_ancestors_and_protected_groups(self):
        expected = [(k, j) for j in (*range(4), *range(16, 28)) for k in ("p10", "p30", "q8", "q4")]
        self.assertEqual(list(self.models), expected)
        self.assertEqual(len({entry["result"] for entry in self.records.values()}), 64)
        self.assertEqual(self.initial, {str(j): _state_hash(m.temp2) for j, m in self.all_heads.items()})
        parent = dict(training="same", panels=[], device="cpu", digests=self.initial)
        new = dict(parent, fronts=[_state_hash(m.temp1) for m in self.fronts])
        results.check_transformations(self.records, parent, new)
        occupied = {p.untyped_storage().data_ptr() for m in self.heads.values()
                    for p in m.state_dict().values()}
        for (k, j), m in self.models.items():
            self.assertEqual(_state_hash(m.temp1), new["fronts"][j % 2])
            report = self.records[f"{k}_{j}"]
            self.assertEqual(_state_hash(m.temp2), report["result"])
            self.assertEqual(report["ancestor"], self.initial[str(j)])
            ptr = {p.untyped_storage().data_ptr() for p in m.state_dict().values()}
            self.assertFalse(ptr & occupied)
            occupied.update(ptr)
            self.assertFalse(any(p.requires_grad for p in m.parameters()))
        bad = copy.deepcopy(self.records)
        bad["q4_27"]["ancestor"] = self.initial["0"]
        with self.assertRaises(ValueError):
            results.check_transformations(bad, parent, new)
        with self.assertRaises(ValueError):
            study.altered(self.all_heads)

    def test_layerwise_pruning_and_signed_output_channels(self):
        source = copy.deepcopy(self.heads[1])
        kernel = source.temp2.conv.weight
        with torch.no_grad():
            kernel.fill_(1.)
            kernel[0].zero_()
            kernel[1].fill_(2.)
            kernel[1, 2] = .5
            kernel[1, 4] = -.5
        for amount in (.1, .3):
            model, report = prune(source, amount)
            for name, row in report["layers"].items():
                old = source.state_dict()[name].numpy().ravel()
                count = int(len(old)*amount+.5)
                order = sorted(range(len(old)), key=lambda ix: (abs(float(old[ix])), ix))
                expected = old.copy()
                expected[order[:count]] = 0.
                np.testing.assert_array_equal(model.state_dict()[name].numpy().ravel(), expected)
                self.assertEqual(row["selected"], count)
        for bits, bound in ((8, 127), (4, 7)):
            model, report = quantize(source, bits)
            self.assertFalse(report["policy"]["integer_inference"])
            self.assertEqual(report["layers"]["temp2.conv.weight"]["zero_channels"], 1)
            w = kernel.numpy().astype(float)
            scale = np.abs(w).max(axis=(1, 2, 3), keepdims=True)/bound
            code = np.rint(w/np.where(scale > 0, scale, 1))
            np.testing.assert_array_equal(model.temp2.conv.weight.numpy(), (code*scale).astype(np.float32))

    def test_front_major_order_and_partition(self):
        for i in range(4):
            refs, local, bank = study.group(i, self.heads, self.models, self.fronts)
            expect = [f"f{f}_{k}_{j}" for f in (0, 1) for k in ("p10", "p30", "q8", "q4")
                      for j in (i, *range(16, 28))]
            self.assertEqual(list(bank._models), expect)
            self.assertEqual(len(expect), 104)
            self.assertEqual(len(local._models), 10)
            for f, group in enumerate(refs):
                for m, j in zip(group, (i, 4, 5, 6, 7)):
                    self.assertEqual(_state_hash(m.temp1), _state_hash(self.fronts[(i+f) % 2].temp1))
                    self.assertEqual(_state_hash(m.temp2), self.initial[str(j)])
            for name, m in bank._models.items():
                f, k, j = name.split("_")
                self.assertEqual(_state_hash(m.temp1), _state_hash(self.fronts[(i+int(f[1])) % 2].temp1))
                self.assertEqual(_state_hash(m.temp2), self.records[k+"_"+j]["result"])
        with self.assertRaises(ValueError):
            study.group(16, self.heads, self.models, self.fronts)

    def test_paired_registration_and_tile_replay(self):
        i, n = 1, 3
        original_group = original.copies(i, self.all_heads, self.fronts)
        transformed = study.group(i, self.heads, self.models, self.fronts)
        with TemporaryDirectory() as tmp, patch.object(temporal_support, "encode", tagged_channel):
            first, second = Path(tmp)/"original", Path(tmp)/"changed"
            first.mkdir()
            second.mkdir()
            _, raw = holdout_ledger.one(n, i, self.x, original_group, first, workers=1)
            base = verified_panel(first, n, i, side=32)
            trace, arrays = study.measure(n, i, self.x, transformed, base, second, workers=1)
            replay = results.verified_transform(second, base, n, i, side=32)
            self.assertEqual(trace["query"], base["query"])
            self.assertEqual(replay["reference"], base["reference"])
            self.assertEqual(replay["geometry"], base["geometry"])
            self.assertEqual(len(arrays), 324)
            for k in ("q", "carrier", *["r_"+k for k in base["reference"]]):
                np.testing.assert_array_equal(raw[k], arrays[k])
            for qp, obs in replay["records"].items():
                self.assertEqual(obs, trace["records"][int(qp)])
                self.assertEqual(len(obs["scores"]), 104)
                for row in obs["scores"].values():
                    self.assertNotIn("matched", row)
                    s, valid = results.scores(row, replay["geometry"])
                    self.assertEqual(s, max(h["direction"] for h in row["values"]))
                    self.assertIsInstance(valid, bool)
            changed = copy.deepcopy(base)
            changed["arrays"]["carrier"] = "changed"
            with self.assertRaisesRegex(ValueError, "template"):
                results.verified_transform(second, changed, n, i, side=32)
            file = second/"g3_gap2_1.json"
            obj = json.loads(file.read_bytes())
            obj["records"]["32"]["scores"]["f1_p10_16"]["values"][0]["direction"] += .02
            file.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "score discrepancy"):
                results.verified_transform(second, base, n, i, side=32)

    def test_physical_psnr_and_relative_reporting(self):
        clips = (self.x[:, :, :, :16, :16]*255).byte()
        values = study.utility(self.heads, self.models, self.fronts, [([], clips)], "cpu")
        self.assertEqual(len(values), 168)
        for key, row in values.items():
            self.assertEqual(row[0]["input"], values["original_0_0"][0]["input"])
            self.assertEqual(row[0]["front"], values["original_0_"+key[-1]][0]["front"])
        self.assertNotEqual(values["original_0_0"][0]["front"], values["original_1_1"][0]["front"])
        expanded = {k: v*16 for k, v in values.items()}
        report = results.quality(expanded)
        self.assertEqual(report["original_negative_1"]["delta"]["mean"], 0)
        for j in range(4):
            f = (j+1) % 2
            diff = np.subtract(values[f"q4_{j}_{f}"][0]["fusion"], values[f"original_{j}_{f}"][0]["fusion"])
            self.assertAlmostEqual(report["q4_owner_1"]["delta"]["by_model"][j], diff.mean())
        expanded.pop("q4_27_1")
        with self.assertRaises(ValueError):
            results.quality(expanded)

    def test_original_threshold_ties_and_abstention(self):
        old = np.zeros((16, 4, 2, 52))
        old[:, :, :, 0] = .8
        old[:, :, :, 14:] = .5
        base = matrix(old)
        x = np.full((16, 4, 2, 13), .5)
        flags = np.ones_like(x, bool)
        x[:, :, 0, 0] = .6
        flags[0, 0, 0, 0] = False
        table, intervals = results.outcomes(x, flags, base["threshold"], base, 1, 0)
        self.assertEqual(table["win"], .5)
        self.assertAlmostEqual(table["top"], 1/13)
        self.assertEqual(table["tpr"], 0)
        self.assertEqual(table["fpr"], 0)
        self.assertEqual(intervals["win"]["difference"]["overall"]["estimate"], -.5)
        other, _ = results.outcomes(x, flags, base["threshold"], base, 0, 1)
        self.assertEqual(other["tpr"], 63/64)
        self.assertEqual(other["coverage"], 63/64)
        with self.assertRaises(ValueError):
            results.outcomes(x, flags, base["threshold"]-.1, base, 0, 1)


if __name__ == "__main__":
    unittest.main()
