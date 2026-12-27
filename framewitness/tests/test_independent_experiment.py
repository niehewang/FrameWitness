"""CPU-only producer checks. No datasets, weights, encoder, or service access."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import independent_experiment as c
import temporal_support
from fusion_family import fresh
import independent_queries as p
import holdout_experiment as reserve
from framewitness.restorer import render
import target_bits as tb


def sha(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def code(q):
    return (q * 255).round().byte().cpu().numpy()


class Triplet(nn.Module):
    """A deterministic operator with independently identifiable stage offsets."""

    def __init__(self, num_input_frames=3):
        super().__init__()
        self.offset = nn.Conv2d(1, 1, 1, bias=False)

    def forward(self, left, center, right, sigma):
        return (left + 2 * center + right) / 8 + self.offset.weight.reshape(()) / 255


class Pair(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.temp1 = Triplet()
        self.temp2 = Triplet()
        self.eval().requires_grad_(False)
        self.temp1.offset.weight.fill_(offset)


def synthetic_codec(x, qp):
    # A stateless tag makes wrong channel reuse observable in every byte.
    return np.bitwise_xor(x, np.uint8(qp)), x.nbytes


class RecordedBank:
    """Preserve all 16x5 queries, reduce only the spatial cost of rendering."""

    def __init__(self, bank, label, events, corrupt=None):
        self.bank, self.label, self.events = bank, label, events
        self.corrupt = corrupt
        self.raw = None

    def render(self, q):
        if self.raw is not None:
            raise AssertionError("unexpected additional query batch")
        self.events.append(self.label)
        self.query_sha = sha(code(q))
        self.q = q[..., ::32, ::32].contiguous().clone()
        self.raw = self.bank.render(self.q)
        if self.corrupt:
            # A non-center byte should still fail full-volume self agreement.
            self.raw[self.corrupt][15, 4, 3, 3, 2] ^= np.uint8(1)
        return self.raw


class ComparisonProducer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(24)
            cls.x = torch.rand((8, 5, 3, 128, 128))
            cls.fronts = [Pair(0), Pair(68)]
            cls.heads = {}
            for j in (*reserve.TRAINED, *reserve.CAL):
                head = fresh(cls.fronts[j % 2], 200 + j)
                head.temp2.offset.weight.fill_(j)
                cls.heads[j] = head
        cls.shared = c.shared_bank(cls.heads, cls.fronts)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.out = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(temporal_support, "encode", synthetic_codec))

    def test_shared_bank_isolation_and_full_partition(self):
        a, b = self.shared
        labels = (*range(4), *range(28, 32), *range(16, 28), *range(100, 138))
        self.assertEqual(set(a._models), {f"f{f}t{j}" for f in (0, 1) for j in range(8)})
        self.assertEqual(set(b._models), {f"f{f}t{j}" for f in (0, 1) for j in labels})
        used = {v.data_ptr() for m in (*self.fronts, *self.heads.values()) for v in m.parameters()}
        for bank in (a, b):
            bank.validate()
            for key, model in bank._models.items():
                front, tail = int(key[1]), int(key[3:])
                self.assertEqual(model.temp1.offset.weight.item(), front * 68)
                self.assertEqual(model.temp2.offset.weight.item(), tail)
                self.assertEqual(model.origin_seed, self.heads[tail].origin_seed)
                self.assertIn(key, bank._groups[str(front)])
                self.assertFalse(model.training)
                for tensor in model.parameters():
                    self.assertFalse(tensor.requires_grad)
                    self.assertNotIn(tensor.data_ptr(), used)
                    used.add(tensor.data_ptr())

    def run_panel(self, name, i=None, save=False, n=3):
        if i is None:
            a, b = self.shared
            owner = None
            targets = tuple(range(4))
        else:
            refs, a, b = reserve.copies(i, self.heads, self.fronts)
            owner = refs[0][0]
            targets = (i,)
        events = []
        reg = RecordedBank(a, "register", events)
        svc = RecordedBank(b, "service", events)
        local = []

        def make_readout(record, groups):
            events.append("finalize")
            local.append(groups)
            return p.finalize(record, groups)

        rule = tb.from_development_medians(0.0001, 0.0004) if i is not None else None
        with patch.object(c, "finalize", make_readout), patch.object(
            c, "create", wraps=p.create
        ) as generator:
            result = c.dispatch(
                n, name, self.x, reg, svc, i, owner, rule, directory=self.out if save else None
            )
            generator.assert_called_once_with(name, n, self.x, owner, rule)
        self.assertEqual(events, ["register"] + ["finalize"] * len(targets) + ["service"])
        self.assertEqual(reg.query_sha, svc.query_sha)
        self.assertEqual(result["query"]["query"], svc.query_sha)
        self.assertEqual(result["owners"], targets)
        self.assertEqual(result["reference"], {k: sha(y) for k, y in reg.raw.items()})
        self.assertEqual(set(result["records"]), {0, 32, 38})
        self.assertEqual((result["group"], result["name"]), (n, name))
        for qp, record in result["records"].items():
            tagged = {k: sha(y ^ np.uint8(qp)) for k, y in svc.raw.items()}
            self.assertEqual(record["hashes"], tagged)
            self.assertEqual(tuple(record["scores"]), targets)
        for j, groups in zip(targets, local):
            for relative in (0, 1):
                physical = j % 2 if relative == 0 else 1 - j % 2
                key_front = physical if i is None else relative
                expected = [reg.raw[f"f{key_front}t{k}"] for k in (j, 4, 5, 6, 7)]
                self.assertEqual(len(groups[relative]), 5)
                for row, item in zip(groups[relative], expected):
                    np.testing.assert_array_equal(row, item)
                owner_key = f"f{key_front}t{j}"
                # Compare the shared front cache to a separate single-model renderer.
                individual = render(b._models[owner_key], svc.q)
                np.testing.assert_array_equal(reg.raw[owner_key], individual)
                np.testing.assert_array_equal(svc.raw[owner_key], individual)
                self.assertFalse(np.shares_memory(reg.raw[owner_key], svc.raw[owner_key]))
                self.assertEqual(b._models[owner_key].temp1.offset.weight.item(), physical * 68)
            self.check_scores(result, svc.raw, groups, j, i is None)
        json.dumps(result, allow_nan=False)
        return result

    def check_scores(self, result, service, groups, owner, shared):
        method = result["name"]
        tests = (owner, 28 + owner, *range(16, 28), *range(100, 138))
        for qp, record in result["records"].items():
            scores = record["scores"][owner]
            self.assertEqual(set(scores), {f"f{f}t{j}" for f in (0, 1) for j in tests})
            for f in (0, 1):
                actual = (owner % 2) ^ f if shared else f
                for j in tests:
                    y = service[f"f{actual}t{j}"] ^ np.uint8(qp)
                    score = scores[f"f{f}t{j}"]
                    if method in ("bits", "adjusted"):
                        expected = tb.score(y[:, 2].reshape(16, -1), result["query"]["metadata"])
                        self.assertEqual(score, expected)
                    elif method == "masks":
                        if j == owner and qp == 0:
                            self.assertAlmostEqual(score[f]["zest"], 1.0)
                        for row in score:
                            self.assertEqual(set(row), {"zest", "zest_ridge", "relative", "scale"})
                    else:
                        # This independent integer calculation detects wrong template
                        # order as well as a candidate looked up on the wrong front.
                        for k in (0, 1):
                            delta = groups[k][0][:, 2].astype(np.int16) - y[:, 2]
                            self.assertAlmostEqual(
                                score[k]["mae"], -np.abs(delta).mean() / 255, places=12
                            )
                        if j == owner and qp == 0:
                            self.assertEqual(score[f]["mae"], 0.0)
                            self.assertLess(score[1 - f]["mae"], 0.0)
                            if method == "mixed":
                                self.assertAlmostEqual(score[f]["sac"], 0.0)
                            if method == "dispersion":
                                self.assertAlmostEqual(score[f]["modeldiff"], 1.0)

    def test_shared_both_orientations_and_persistence(self):
        trace = self.run_panel("natural", save=True)
        self.check_artifacts(trace, "g3_natural_all")
        # Independent generation must reproduce the *entire* persisted byte grid.
        q, meta = p.create("natural", 3, self.x)
        self.assertEqual(trace["query"], meta)
        with np.load(self.out / "g3_natural_all.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["q"], code(q))

    def check_artifacts(self, trace, stem):
        self.assertEqual({p.name for p in self.out.iterdir()}, {stem + ".json", stem + ".npz"})
        with np.load(self.out / (stem + ".npz"), allow_pickle=False) as saved:
            self.assertEqual(saved.files, ["q"])
            self.assertEqual(saved["q"].dtype, np.uint8)
            self.assertEqual(saved["q"].shape, (16, 5, 3, 128, 128))
            self.assertEqual(sha(saved["q"]), trace["query"]["query"])
        on_disk = json.loads((self.out / (stem + ".json")).read_text(encoding="utf8"))
        self.assertEqual(on_disk, json.loads(json.dumps(trace, allow_nan=False)))

    def test_other_shared_modes_no_persistence(self):
        for mode in ("mixed", "masks"):
            with self.subTest(mode=mode):
                self.run_panel(mode, n=0)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_specific_both_orientations_and_frozen_rule(self):
        for owner in (0, 1):
            with self.subTest(owner=owner):
                self.run_panel("dispersion", i=owner)
        fixed = self.run_panel("bits", i=2, n=15)
        adjusted = self.run_panel("adjusted", i=3, save=True, n=15)
        self.assertEqual(fixed["query"]["metadata"]["rule"]["variant"], "original")
        self.assertEqual(adjusted["query"]["metadata"]["rule"]["variant"], "development")
        self.assertEqual(fixed["query"]["anchor"], adjusted["query"]["anchor"])
        self.check_artifacts(adjusted, "g15_adjusted_3")

    def test_reject_bad_dependence_before_generation(self):
        with patch.object(c, "create") as generation:
            for method, i, owner in (
                ("mixed", 0, None),
                ("natural", None, self.heads[1]),
                ("dispersion", 4, self.heads[1]),
                ("bits", 0, None),
                ("adjusted", None, self.heads[1]),
                ("invalid", None, None),
            ):
                with self.subTest(method=method), self.assertRaises(ValueError):
                    c.dispatch(1, method, self.x, *self.shared, i, owner)
            generation.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_no_angle_and_unseparated_rule(self):
        class CenterOnly(nn.Module):
            def forward(self, x):
                return x[:, 2]

        heads = {i: CenterOnly().eval() for i in range(4)}
        rule, diag = p.fit_dev(self.x, heads)
        self.assertIsNone(rule)
        self.assertEqual(diag["reason"], "unseparated")
        with self.assertRaisesRegex(ValueError, "missing frozen"):
            p.create("adjusted", 0, self.x, heads[0], rule)
        _, registration = p.create("bits", 0, self.x, heads[0])
        zeros = np.zeros((16, 5, 4, 4, 3), dtype=np.uint8)
        obs = p.finalize(registration, [[zeros]*5]*2)(zeros)
        self.assertEqual(obs["valid_count"], 0)
        self.assertEqual(obs["undefined_count"], 8)
        self.assertEqual(obs["error_by_bit"], [.5]*8)
        self.assertEqual(obs["score"], .5)

    def test_missing_relative_zest_does_not_change_ordinary_fit(self):
        _, registration = p.create("masks", 0, self.x)
        rng = np.random.default_rng(73)
        local = rng.integers(0, 256, (16, 5, 4, 4, 3), dtype=np.uint8)
        obs = p.finalize(registration, [[local]*5]*2)(local)
        for row in obs:
            self.assertAlmostEqual(row["zest"], 1.)
            self.assertLessEqual(row["scale"], 1e-12)
            self.assertIsNone(row["relative"])

    def test_noncentral_byte_mismatch_aborts_before_channel_and_write(self):
        events = []
        reg = RecordedBank(self.shared[0], "register", events)
        svc = RecordedBank(self.shared[1], "service", events, corrupt="f0t3")
        with patch.object(c, "delivered") as channel:
            with self.assertRaisesRegex(ValueError, "self agreement"):
                c.dispatch(2, "natural", self.x, reg, svc)
            channel.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
