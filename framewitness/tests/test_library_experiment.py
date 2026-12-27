"""Offline synthetic tests of the two-front development protocol."""
import contextlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import fusion_experiment as fusion
import library_experiment as study
from fusion_family import _state_hash, fresh
from library import Library, READOUTS, design, recognition
from rank import VALIDATION_VIDEOS

if __package__:
    from .test_fusion_experiment import Pair, constant_quality
else:
    from test_fusion_experiment import Pair, constant_quality


def identity(raw, qp):
    if qp not in (32, 38):
        raise ValueError("Unexpected codec setting")
    return raw, raw.nbytes


class LibraryExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.fronts = [Pair(32), Pair(45)]
        cls.dev = torch.rand(2, 5, 3, 32, 32, generator=torch.Generator().manual_seed(905))
        cls.models = {j: fresh(cls.fronts[j%2], 407+j) for j in study.SELECTED}

    def test_fixed_roles_and_order(self):
        self.assertEqual(study.SELECTED, (*range(16), 28, 29, 30, 31))
        self.assertEqual(study.QP, (0, 32, 38))
        self.assertEqual(study.SEED, 91921)
        self.assertEqual(study.MODES, ("far", "profile", "refresh", "random", "both", "suffix",
                                       "joint", "difference", "power"))
        for i in range(4):
            refs, local, service = study.assemble(i, self.models, self.fronts)
            for j, family in enumerate(refs):
                for k, model in zip((i, 4, 5, 6, 7), family):
                    self.assertEqual(_state_hash(model.temp1), _state_hash(self.fronts[(i+j)%2].temp1))
                    self.assertEqual(_state_hash(model.temp2), _state_hash(self.models[k].temp2))
            p, _, _ = design(self.dev, refs, 91921, "random")
            registrations, outputs = local.render(p), service.render(p)
            self.assertEqual(list(registrations), [f"f{j}t{k}" for j in (0, 1) for k in (i, 4, 5, 6, 7)])
            self.assertEqual(list(outputs), [f"f{j}t{k}" for j in (0, 1) for k in (i, 28+i, *range(8, 16))])
            for j in (0, 1):
                name = f"f{j}t{i}"
                np.testing.assert_array_equal(registrations[name], outputs[name])
        for invalid in ([], [8, 8], [3], [4], [28], [False]):
            with self.assertRaises(ValueError):
                study.assemble(0, self.models, self.fronts, invalid)

    def test_fusion_output_and_reserved_head_isolation(self):
        # Small training schedules and identity delivery isolate the I/O contract.
        clips = torch.randint(0, 256, (3, 52, 56, 5, 3), dtype=torch.uint8,
                              generator=torch.Generator().manual_seed(52))
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(fusion, "STEPS", 2), patch.object(fusion, "EXTRA", 1), \
                patch.object(fusion, "quality", constant_quality), patch.object(fusion, "encode", identity):
            folder = Path(tmp)
            config = dict(fronts=[_state_hash(f.temp1) for f in self.fronts],
                          public_fusion=[_state_hash(f.temp2) for f in self.fronts],
                          videos=VALIDATION_VIDEOS, n_train=444, query_seed=91921, quality_seed=90763)
            fusion.save(folder/"configuration.json", config)
            result = fusion.run(clips, self.dev, self.fronts, folder)
            self.assertEqual(result["decision"], "development")
            with patch.object(fusion, "load_checkpoint", wraps=fusion.load_checkpoint) as spy:
                heads, lineage = study.retrieve(self.fronts, folder, "cpu")
                names = [call.args[1].name for call in spy.call_args_list]
                self.assertEqual(names, [fusion.specification(j)[2] for j in study.SELECTED])
                self.assertEqual(tuple(heads), study.SELECTED)
                self.assertEqual(lineage["digests"], {j: _state_hash(v.temp2) for j, v in heads.items()})
            with self.assertRaisesRegex(ValueError, "order"):
                study.retrieve(self.fronts[::-1], folder, "cpu")

    def test_early_stop_refused_before_loading(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            fusion.save(Path(tmp)/"summary.json", {"decision": "low_utility"})
            with self.assertRaises(SystemExit), patch.object(study, "prepare") as prepare:
                study.main(["--clips", tmp, "--models", tmp, "--fusion", tmp, "--out", str(Path(tmp)/"new")])
            prepare.assert_not_called()
            self.assertFalse((Path(tmp)/"new").exists())

    def test_maximum_after_whole_query_scoring(self):
        x = np.zeros((4, 16, 16, 3), np.uint8)
        y = np.zeros_like(x)
        x[::2] = 1
        y[1::2] = 1
        candidate = np.concatenate([x[:2], y[2:]])
        zeros = [np.zeros_like(x) for _ in range(4)]
        reg = Library([x, y], [zeros, zeros])
        row = reg.score(candidate)
        self.assertEqual(tuple(row["scores"]), READOUTS)
        self.assertEqual(len(READOUTS), 15)
        np.testing.assert_allclose([h["vectors"]["rgb"] for h in row["hypotheses"]], [[1, -1], [-1, 1]])
        self.assertAlmostEqual(row["scores"]["rgb"], 0.)
        for key, value in row["scores"].items():
            self.assertEqual(value, max(h["scores"][key] for h in row["hypotheses"]))
        reverse = Library([y, x], [zeros, zeros]).score(candidate)
        self.assertEqual(row["hypotheses"], reverse["hypotheses"][::-1])
        self.assertEqual(row["scores"], reverse["scores"])
        self.assertEqual(reg.score(np.zeros_like(x))["scores"]["exclusive"], 0.)
        with self.assertRaises(ValueError):
            reg.score(candidate.astype(np.int16))
        with self.assertRaises(ValueError):
            Library([x, y], [zeros, zeros[:3]])

    def test_all_designs_and_power_trace(self):
        refs, _, _ = study.assemble(0, self.models, self.fronts)
        for mode in study.MODES:
            q, target, trace = design(self.dev, refs, study.SEED, mode)
            self.assertEqual(tuple(q.shape), (4, 5, 3, 32, 32))
            self.assertTrue(torch.equal(q[::2, 2], q[1::2, 2]))
            self.assertEqual(tuple(target.shape), (2, 3, 32, 32))
            if mode in study.LAST_ONLY:
                self.assertTrue(torch.equal(q[::2, :4], q[1::2, :4]))
                self.assertLessEqual(float((q[::2]-q[1::2]).abs().max())*255, 40.001)
            shape = {"power": (5, 2, 2), "profile": (5, 2)}.get(mode, (0,))
            self.assertEqual(np.shape(trace), shape)
        with self.assertRaises(ValueError):
            design(self.dev, refs[:1], 1, "power")

    def test_complete_synthetic_panels(self):
        with TemporaryDirectory() as tmp, patch.object(fusion, "encode", identity), \
                contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            study.evaluate(self.dev, self.models, self.fronts, directory)
            report = json.loads((directory/"summary.json").read_text())
            self.assertEqual(report["rows"], 2160)
            self.assertEqual(len(list(directory.glob("*.npz"))), 36)
            self.assertEqual(report["results"]["0"], report["results"]["38"])
            for mode in study.MODES:
                self.assertEqual(tuple(report["results"]["32"][mode]), READOUTS)
                for i in range(4):
                    artifact = json.loads((directory/f"{mode}_{i}.json").read_text())
                    block = artifact["records"]["32"]
                    self.assertEqual(len(block["scores"]), 20)
                    self.assertEqual(len(block["compare"]), 8)
                    for kind, off in (("exact", 0), ("tune", 28)):
                        for a in (0, 1):
                            for b in (0, 1):
                                metric = report["results"]["32"][mode]["exclusive"][kind][f"f{a}"][f"f{b}"]
                                self.assertEqual(metric["owners"][i],
                                                 block["compare"][f"f{a}t{i+off}_b{b}"]["exclusive"])
            with np.load(directory/"power_1.npz", allow_pickle=False) as data:
                self.assertEqual(len(data.files), 71)
                np.testing.assert_array_equal(data["r_f1t1"], data["q0_f1t1"])

    def test_ties_and_label_safety(self):
        scores = {k: dict(scores=dict(rgb=x)) for k, x in enumerate((.5, .5, .1, .5))}
        self.assertEqual(recognition(scores, 0, [1, 2, 3])["rgb"], [2/3, 1/3, 0.])
        for bad in ([], [1, 1], [0, 1]):
            with self.assertRaises(ValueError):
                recognition(scores, 0, bad)
        scores[2]["scores"]["rgb"] = math.nan
        with self.assertRaises(ValueError):
            recognition(scores, 0, [2])


if __name__ == "__main__":
    unittest.main()
