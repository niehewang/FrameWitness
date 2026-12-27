"""Synthetic, model-free checks of the independent comparison summary."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import comparison_summary as s
from io import BytesIO


def bits(available):
    reg = s.tb.register(8, target_seed=87001)
    x = np.ones((16, 2), np.uint8)
    if not available:
        x.fill(0)
    return s.tb.score(x, reg)


def sample_query(n, mode):
    def measure(count):
        return dict(linf=[1] * count, l2=[2.0] * count, changed_fraction=[0.5] * count)

    q = dict(name=mode, n=n, anchor="a" * 64, query="b" * 64, paired=measure(8), amplitude=measure(16))
    if mode in s.BIT:
        seed = 87001 + 17 * n
        rule = s.tb.ORIGINAL if mode == "bits" else s.tb.from_development_medians(0.01, 0.03)
        reg = s.tb.register(8, target_seed=seed, rule=rule)
        target = reg["target"]
        reg.update(
            start_seed=seed + 1,
            initial_cosine=[1.0] * 8,
            final_cosine=[1.0 if t == 1 else 0.0 for t in target],
            owner_margin_fraction=1.0,
            mutable_pair_fraction=1.0,
            leakage=dict(
                l2=dict(auc=1.0),
                linf=dict(auc=0.5),
                zero_pair_count=0,
                pair_l2=[2.0 if t == 1 else 8.0 for t in target],
                pair_linf=[1] * 8,
            ),
        )
        q["metadata"] = reg
    return q


def score(i, n, h, j):
    # Distinct values identify the original item even with odd owner IDs.
    if j == i:
        return 0.8 + 0.002 * i + 0.01 * h + 0.001 * n
    if j == 28 + i:
        return 0.18 + 0.01 * h
    if j < 100:
        return 0.45 + 0.46 * h + 0.001 * (j - 16)
    return 0.60 + 0.01 * h - 0.001 * (j - 100)


def loader(name):
    g, mode, who = name[:-5].split("_")
    n = int(g[1:])
    owners = list(range(4)) if who == "all" else [int(who)]
    tables = {}
    ordinary, missing = bits(True), bits(False)
    for i in owners:
        block = tables[str(i)] = {}
        for h in (0, 1):
            for j in (i, 28 + i, *range(16, 28), *range(100, 138)):
                label = f"f{h}t{j}"
                if mode in s.BIT:
                    block[label] = missing if j == 137 else ordinary
                else:
                    models = []
                    for k in (0, 1):
                        z = score(i, n, h, j) - (0.1 if k != (n + i) % 2 else 0.0)
                        row = {m: z for m in s.COLUMNS[mode]}
                        if "sac" in row:
                            row["sac"] = z - 1 if mode == "natural" else z * 0.5 - 1
                        if "mae" in row:
                            row["mae"] = z - 1
                        if mode == "masks":
                            row["scale"] = 0.0 if n == 0 and i == 1 else 0.75
                            row["relative"] = (z - 1) / 0.75 if row["scale"] else None
                        models.append(row)
                    block[label] = models
    return dict(
        name=mode,
        group=n,
        owners=owners,
        query=sample_query(n, mode),
        design_time=0.1,
        render_time=0.2,
        total=1.0,
        records={qp: dict(scores=tables) for qp in ("0", "32", "38")},
    )


GROUPS = [list(range(8 * n, 8 * n + 8)) for n in range(16)]
INDEX = s.sha(json.dumps(GROUPS).encode())


def lineage():
    selected = [*range(8), *range(16, 32), *s.CAL]
    return dict(
        selected=selected,
        digests={str(i): s.sha(str(i).encode()) for i in selected},
        training="1" * 64,
        calibration="2" * 64,
        panels=GROUPS,
        index=INDEX,
        rows_sha256=s.ROWS,
        torch="synthetic",
        numpy="synthetic",
        device="cpu",
        parallel_parity=True,
    )


def put(path, obj):
    data = json.dumps(obj, separators=(",", ":")).encode()
    path.write_bytes(data)
    return s.sha(data)


def reference(root):
    base, endpoints = root / "holdout", root / "endpoints"
    base.mkdir()
    endpoints.mkdir()
    ids = lineage()
    files = {"lineage.json": put(base / "lineage.json", ids)}
    info = dict(mode="gap2", metric="direction", rows=19968, channels=[0, 32, 38])
    source = put(base / "summary.json", dict(info, files=files))
    x = np.zeros(s.SHAPE)
    x[..., :2] = 0.96
    x[..., 14:] = 0.75
    data = s.matrix(x)
    fields = ("scores", "valid", "alert", "p", "threshold")
    archive = endpoints / "endpoints.npz"
    np.savez_compressed(archive, **{"32_direction__" + k: data[k] for k in fields})
    put(
        endpoints / "analysis.json",
        dict(
            info,
            source_digest=source,
            numeric_digest=s.sha(archive.read_bytes()),
            tables={"32_direction": s.summary(data)},
        ),
    )
    ids.pop("parallel_parity")
    return ids, data


def encoded(q):
    payload = BytesIO()
    np.savez_compressed(payload, q=q)
    return payload.getvalue()


def receipt(root):
    reference(root)
    path = root / "independent"
    path.mkdir()
    specific = s.SPECIFIC[:-1]
    dev = dict(
        noise_seed=939201,
        start_seed=413706,
        source_ids=list(range(8)),
        radius_levels=20,
        iterations=6,
        step_levels=5,
        d0=None,
        d1=None,
        rule=None,
        reason="nonfinite_gradient",
        status="failed",
    )
    files = {
        "lineage.json": put(path / "lineage.json", lineage()),
        "development_rule.json": put(path / "development_rule.json", dev),
    }
    array = np.zeros((16, 5, 3, 128, 128), np.uint8)
    raw = encoded(array)
    qsha, asha = s.sha(array.tobytes()), s.sha(array[::2].tobytes())
    for job in s.jobs(specific):
        n, mode, _ = job
        stem = s.job_stem(*job)
        row = loader(stem + ".json")
        seed = 87001 + 17 * n
        info = row["query"].setdefault("metadata", {})
        if mode == "natural":
            info["second_seed"] = seed
        elif mode in ("mixed", "dispersion"):
            info["seed"] = seed
        elif mode == "masks":
            design = np.ones((16, 9), np.uint8)
            design[1:10] = np.eye(9, dtype=np.uint8)
            info.update(seed=seed, masks=design.tolist(), index=0)
        row["query"].update(query=qsha, anchor=asha, input_seed=190636 + 43 * n)
        row["reference"] = {f"f{h}t{i}": "3" * 64 for i in row["owners"] for h in (0, 1)}
        for block in row["records"].values():
            block["hashes"] = row["reference"]
        files[stem + ".json"] = put(path / (stem + ".json"), row)
        files[stem + ".npz"] = s.sha(raw)
        (path / (stem + ".npz")).write_bytes(raw)
    put(
        path / "summary.json",
        dict(files=files, specific=specific, shared=s.SHARED, channels=[0, 32, 38], rows=99840),
    )
    return path


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = patch.object(s, "KINDEX", INDEX)
        p.start()
        cls.addClassCleanup(p.stop)
        cls.blobs, cls.diag = s.extract(s.SPECIFIC, loader)

    def test_full_alignment_and_distinct_keys(self):
        self.assertEqual(len(self.blobs), 42)
        self.assertEqual(len(self.diag["seconds"]), 240)
        data = self.blobs["32_natural_nfard"]
        self.assertEqual(data["scores"].shape, (16, 4, 2, 52))
        for n in range(16):
            for i in range(4):
                for h in range(2):
                    tails = (i, 28 + i, *range(16, 28), *range(100, 138))
                    np.testing.assert_array_equal(
                        data["scores"][n, i, h], [score(i, n, h, j) for j in tails]
                    )
        self.assertFalse(
            np.array_equal(self.blobs["32_natural_sac"]["scores"], self.blobs["32_mixed_sac"]["scores"])
        )
        self.assertIn("0_dispersion_modeldiff", self.blobs)
        self.assertNotIn("0_masks_scale", self.blobs)
        self.assertIn("0_masks_zest_ridge", self.blobs)
        self.assertEqual(self.diag["amplitude"]["masks"]["panels"], 16)
        self.assertEqual(self.diag["amplitude"]["bits"]["panels"], 64)

    def test_thresholds_ties_and_front_specific_errors(self):
        data = self.blobs["32_natural_nfard"]
        self.assertTrue((data["threshold"] == 0.61).all())
        np.testing.assert_array_equal(data["alert"], data["scores"][..., :14] > 0.61)
        table = s.summary(data)
        self.assertEqual(table["010"]["tpr"], 1.0)
        self.assertEqual(table["010"]["win"], 1.0)
        self.assertEqual(table["010"]["fpr"], 0.0)
        self.assertEqual(table["011"]["fpr"], 1.0)
        self.assertEqual(table["011"]["win"], 0.0)
        self.assertEqual(table["111"]["tpr"], 0.0)
        const = self.blobs["32_bits_score"]
        self.assertFalse(const["alert"].any())
        self.assertTrue((const["scores"] == 0.5).all())
        tie = s.summary(const)["010"]
        self.assertEqual(tie["win"], 0.5)
        self.assertEqual(tie["tie"], 1.0)
        self.assertAlmostEqual(tie["top"], 1 / 13)
        self.assertEqual(tie["coverage"], 1.0)
        self.assertEqual(s.calibration(const, "32_bits_score")["unavailable_calibrators"], 128)

    def test_fit_initial_registration_not_confused_with_returned_bits(self):
        fit = self.diag["fit"]["adjusted"]
        self.assertEqual(fit["registration"]["perfect_words"], 64)
        self.assertEqual(fit["registration"]["mean"]["positive_l2"], 2.0)
        self.assertEqual(fit["registration"]["mean"]["negative_l2"], 8.0)
        self.assertEqual(fit["registration"]["mean"]["l2_auc"], 1.0)
        returned = fit["registration"]["records"][0]["returned_owner"]
        self.assertEqual(returned["32"]["1"]["bits"], [1] * 8)
        self.assertTrue(returned["0"]["0"]["constant_word"])
        report = fit["observations"]["38"]["1"]
        self.assertEqual(report["exact"]["perfect_words"], 0)
        self.assertEqual(report["exact"]["constant_words"], 64)
        self.assertEqual(report["negative"]["constant_words"], 64 * 12)
        self.assertEqual(report["calibration"]["unavailable"], 64)
        self.assertEqual(report["calibration"]["missing_bits"], 64 * 8)
        self.assertEqual(s.score_row(bits(False), "bits"), {"score": (0.5, False)})

    def test_undefined_relative_zest(self):
        data = self.blobs["32_masks_relative"]
        self.assertFalse(data["valid"][0, 1].any())
        self.assertFalse(data["null_valid"][0, 1].any())
        self.assertFalse(data["alert"][0, 1].any())
        self.assertEqual(self.diag["zest"]["both_undefined_count"], 1)
        self.assertTrue(self.blobs["32_masks_zest"]["valid"].all())
        self.assertFalse(s.calibration(data, "32_masks_relative")["available"])
        one = [dict(zest=0.6, zest_ridge=0.7, relative=None), dict(zest=0.7, zest_ridge=0.4, relative=-1)]
        self.assertEqual(s.score_row(one, "masks")["relative"], (-1, True))

    def test_pair_sign_and_real_20k_intervals(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            check, data = reference(root)
            primary, meta = s.baseline(root / "holdout", root / "endpoints", check)
            self.assertEqual(meta["label"], "32_direction")
            np.testing.assert_array_equal(primary["scores"], data["scores"])
            note = s.summarize(self.blobs, primary, self.diag, dict(reason=None))
            self.assertEqual(note["paired"]["n_boot"], 20000)
            swapped = note["intervals"]["32_011"]
            d = swapped["paired_win"]["natural_nfard"]["overall"]
            self.assertEqual([d[k] for k in ("estimate", "low", "high")], [1.0, 1.0, 1.0])
            self.assertEqual(swapped["paired_fpr"]["natural_nfard"]["overall"]["estimate"], -1.0)
            self.assertEqual(swapped["paired_win"]["bits_score"]["overall"]["estimate"], 0.5)
            self.assertNotIn("masks_relative", swapped["paired_win"])
            self.assertNotIn("32_masks_relative", note["tables"])
            self.assertIn("32_masks_relative", note["unavailable"])
            self.assertEqual(len(note["tables"]), 39)
            self.assertEqual(len(note["intervals"]), 8)
            s.save(root / "comparison", note, self.blobs)
            saved = json.loads((root / "comparison" / "analysis.json").read_text())
            path = root / "comparison" / "endpoints.npz"
            self.assertEqual(saved["numeric_digest"], s.sha(path.read_bytes()))
            with np.load(path, allow_pickle=False) as z:
                for field in ("scores", "valid", "threshold", "alert", "p", "null_valid", "counts"):
                    np.testing.assert_array_equal(
                        z["32_natural_nfard__" + field], self.blobs["32_natural_nfard"][field]
                    )
            with self.assertRaises(ValueError):
                s.save(root / "comparison", note, self.blobs)

    def test_failed_calibration_no_adjusted_output(self):
        blobs, diag = s.extract(("dispersion", "bits"), loader)
        self.assertFalse(diag["fit"]["adjusted"]["available"])
        self.assertTrue(diag["fit"]["bits"]["available"])
        self.assertEqual(len(diag["seconds"]), 176)
        self.assertFalse(any("_adjusted_" in key for key in blobs))
        with patch.object(s, "intervals", return_value={}):
            memo = s.summarize(blobs, None, diag, dict(reason="unseparated"))
        self.assertEqual(memo["unavailable"]["32_adjusted_score"], "unseparated")

    def test_cross_run_binding(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            expected, _ = reference(root)
            a, b = root / "holdout", root / "endpoints"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                s.baseline(a, b, dict(expected, calibration="c" * 64))
            (b / "endpoints.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "chain"):
                s.baseline(a, b, expected)
            (a / "lineage.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                s.baseline(a, b, expected)

    def test_query_digest_bounds_and_target_word(self):
        q = np.full((16, 5, 3, 128, 128), 100, np.uint8)
        registration = sample_query(0, "bits")
        registration.update(input_seed=190636, anchor=s.sha(q[::2].tobytes()))
        trace = dict(group=0, name="bits", query=registration)

        def run():
            registration["query"] = s.sha(q.tobytes())
            s.check_query(encoded(q), trace, {})

        run()
        q[1, 4, 0, 1, 1] = 121
        with self.assertRaisesRegex(ValueError, "bounds"):
            run()
        q[1, 4, 0, 1, 1] = 120
        registration["metadata"]["target"][0] *= -1
        with self.assertRaisesRegex(ValueError, "Bit registration"):
            run()

    def test_cli_roundtrip_and_changed_inputs(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            root = Path(folder)
            path = receipt(root)
            out = root / "comparison"
            args = [
                "--independent",
                str(path),
                "--holdout",
                str(root / "holdout"),
                "--endpoints",
                str(root / "endpoints"),
                "--out",
                str(out),
            ]
            for ext in ("json", "npz"):
                suspect = path / ("g0_natural_all." + ext)
                before = suspect.read_bytes()
                suspect.write_bytes(before + b" ")
                self.assertEqual(s.main(args), 2)
                self.assertFalse(out.exists())
                suspect.write_bytes(before)
            self.assertEqual(s.main(args), 0)
            report = out / "analysis.json"
            raw = report.read_bytes()
            memo = json.loads(raw)
            self.assertEqual(memo["unavailable"]["32_adjusted_score"], "nonfinite_gradient")
            self.assertEqual(memo["rows"], 99840)
            self.assertEqual(memo["panel_count"], 176)
            self.assertEqual(memo["source_digest"], s.sha((path / "summary.json").read_bytes()))
            self.assertEqual(
                memo["reference"]["source_digest"],
                s.sha((root / "holdout" / "summary.json").read_bytes()),
            )
            self.assertEqual(memo["numeric_digest"], s.sha((out / "endpoints.npz").read_bytes()))
            self.assertEqual(s.main(args), 2)
            self.assertEqual(report.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
