"""Small examples that distinguish aggregation conventions."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rank import (EXTERNAL, MODES, READOUTS, VALIDATION_VIDEOS, _read, _slots,
                  check_measurements, check_order, check_validation, compare_cascade,
                  compare_video, match, summarize, value)


def measurements(n=6, cascade=False):
    """Small scalar fixtures with the same axes as the measured video responses."""
    base = dict(score=[1.] * n, matched=[1.] * n, transfer=[0.] * n,
                ref2=[1] * n, test2=[1] * n, dot=[1] * n, neg_l1=0.,
                matched_l1=0., early=0, changed=1)
    controls = {k: 0.5 for k in READOUTS}
    full = dict(base, rawread=controls.copy(), matchedread=controls.copy())
    models = EXTERNAL if cascade else [f"b{j}t{i}" for j in (0, 1) for i in range(20)] + ["s0", "s1"]
    result = {"quality": {key: [30.] * n for key in ("input", *models)}}
    if n == 8:
        result["videos"] = list(VALIDATION_VIDEOS)
    for mode in (MODES[:-1] if cascade else (*MODES, "zest", "zestedge")):
        masked = mode.startswith("zest")
        bank = "external" if cascade else ("masked" if masked else "standard")
        use_full = not cascade and mode in ("far", "refresh")
        qps = ("0", "32", "38", "-32") if use_full and n == 8 else ("0", "32", "38")
        for i in (("AA", "BB") if cascade else range(4)):
            ids = EXTERNAL if cascade else _slots(i)
            row = [0.1, 0.2] if masked else (full if use_full else base)
            result.setdefault(bank, {})[f"{mode}_{i}"] = {q: dict.fromkeys(ids, row) for q in qps}
    return result


def headers():
    # Independent public sequence names. Excluded entries retain their original offsets.
    groups = (
        ("DAVIS-test", 8, "golf guitar-violin gym helicopter horsejump-stick hoverboard lock "
         "man-bike monkeys-trees mtb-race orchid people-sunset planes-crossing rollercoaster "
         "salsa seasnake skate-jump slackline subway tandem tennis-vest tractor"),
        ("REDS4", 0, "000 011 015 020"),
        ("Set8", 0, "hypersmooth motorbike park_joy rafting snowboard sunflower touchdown tractor"),
        ("UDM10", 0, "archpeople auditorium archwall band caffe camera clap lake photography polyflow"),
        ("Vid4", 0, "calendar city foliage walk"),
    )
    result = []
    for dataset, offset, names in groups:
        for j, name in enumerate(sorted(names.split()), offset):
            if name == "park_joy":
                continue
            result.append(dict(dataset=dataset, video=name, first_index=j * 6, seed=39143 + 101 * len(result)))
    return result


class TestScores(unittest.TestCase):
    def test_ties(self):
        a = match(0.7, [0.7, 0.6, 0.7])
        self.assertAlmostEqual(a["pair"], 2 / 3)
        self.assertAlmostEqual(a["top1"], 1 / 3)
        self.assertEqual(a["margin"], 0.0)
        self.assertEqual(match(0.7, [0.71])["top1"], 0)
        with self.assertRaises(ValueError):
            match(1, [math.nan])

    def test_concatenated_norm(self):
        row = {"ref2": [1, 9] * 3, "test2": [1, 9] * 3, "dot": [1, -9] * 3, "score": [1, -1] * 3}
        self.assertAlmostEqual(value(row, "pooled"), -0.8)
        self.assertAlmostEqual(value(row, "score"), 0)

    def test_window_mean_before_comparison(self):
        obs = {"standard": {}}
        for i in range(4):
            slots = {f"b0t{j}": {"score": [0.4, 0.5] * 3} for j in range(8, 16)}
            slots[f"b1t{i}"] = {"score": [0.6, 0.2] * 3}
            slots[f"b1t{16+i}"] = {"score": [0.6, 0.6] * 3}
            obs["standard"][f"far_{i}"] = {"32": slots}
        self.assertEqual(compare_video(obs)["pair"], 0)
        self.assertEqual(compare_video(obs, tuned=True)["pair"], 1)

    def test_cascade(self):
        pairs = {"32": {"BA": {"score": [1] * 6}, "AB": {"score": [-1] * 6}}}
        answers = compare_cascade({"external": {"far_AA": pairs, "far_BB": pairs}})
        self.assertEqual((answers["AA"]["pair"], answers["BB"]["pair"]), (1, 0))

    def test_exact_header_contract(self):
        original = headers()
        check_order(original)
        for idx, key, replacement in [(0, "video", "aerobatics"), (26, "video", "park_joy"),
                                      (0, "first_index", 54), (1, "seed", 39143),
                                      (0, "dataset", "Set8"), (22, "first_index", False)]:
            changed = headers()
            changed[idx][key] = replacement
            with self.assertRaises(ValueError):
                check_order(changed)
        changed = headers()
        changed[0]["video"], changed[1]["video"] = changed[1]["video"], changed[0]["video"]
        with self.assertRaises(ValueError):
            check_order(changed)
        with self.assertRaises(ValueError):
            check_order(original[:-1])

    def test_validation_order_and_width(self):
        case = measurements(8)
        check_validation(case)
        check_measurements(case, validation=True)
        self.assertEqual(compare_video(case)["pair"], 0.5)
        case["videos"].reverse()
        with self.assertRaises(ValueError):
            compare_video(case)
        with self.assertRaises(ValueError):
            check_measurements(measurements(), validation=True)

    def test_every_block_is_checked(self):
        case = measurements()
        check_measurements(case)
        case["masked"]["zestedge_3"]["38"]["s1"] = [0.1]
        with self.assertRaises(ValueError):
            check_measurements(case)
        case = measurements()
        case["standard"]["refresh_1"]["32"]["b0t4"]["matchedread"]["cka"] = math.inf
        with self.assertRaises(ValueError):
            check_measurements(case)
        case = measurements(cascade=True)
        check_measurements(case, cascade=True)
        case["external"]["suffix_BB"]["38"]["AB"]["transfer"] = [0.] * 7
        with self.assertRaises(ValueError):
            check_measurements(case, cascade=True)
        case = measurements()
        case["quality"]["s1"] = [True] * 6
        with self.assertRaises(ValueError):
            check_measurements(case)

    def test_invalid_moments_and_scores(self):
        for key in ("score", "matched", "transfer"):
            for malformed in ([0.1] * 5, [0.1] * 7, [False] * 6, [math.nan] * 6, "42"):
                with self.assertRaises(ValueError):
                    value({key: malformed}, key)
        for key in ("dot", "ref2", "test2"):
            row = dict(dot=[1] * 6, ref2=[1] * 6, test2=[1] * 6)
            for malformed in ([1] * 5, [1.] * 6, [math.nan] * 6):
                with self.assertRaises(ValueError):
                    value(dict(row, **{key: malformed}), "pooled")
        with self.assertRaises(ValueError):
            value(dict(dot=[2] * 6, ref2=[1] * 6, test2=[1] * 6), "pooled")
        with self.assertRaises(ValueError):
            value([0.1, math.nan], "zest.raw")

    def test_invalid_json_record(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            for bad in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e309}', '[]'):
                path.write_text(bad, encoding="utf8")
                with self.assertRaises(ValueError):
                    _read(path)

    def test_complete_five_collection_report(self):
        # Reuse one synthetic measurement block for all videos. The original
        # headers differ and the two videos called tractor are in distinct sets.
        order = headers()
        block = measurements()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i in range(len(order)):
                (root / f"video_{i:03d}.json").touch()

            def synthetic(path):
                return {**order[int(path.stem[-3:])], **block}

            with patch("rank._read", side_effect=synthetic):
                args = (root, "far", 32, "score", False, 0, False)
                result = summarize(*args)
                self.assertEqual(result["macro"]["controlled"]["pair"], 0.5)
                self.assertAlmostEqual(result["macro"]["controlled"]["top1"], 1 / 9)
                order[26]["video"] = "park_joy"
                with self.assertRaisesRegex(ValueError, "membership"):
                    summarize(*args)
