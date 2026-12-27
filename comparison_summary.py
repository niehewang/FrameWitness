"""Compare the independently generated video probes to the fixed holdout.

    python -B comparison_summary.py --independent independent --holdout holdout --endpoints endpoints --out comparison

The signed differences use the primary direction score minus the independent
method. The analysis uses local JSON and NumPy outputs alone. It verifies the
registered query bytes and the shared video and model identities before pairing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np

from crossed_uncertainty import crossed_interval, SEED
from holdout_results import matrix, episode, summary
from rank import _number, _unique
import target_bits as tb

OWNERS = tuple(range(4))
NEG = tuple(range(16, 28))
CAL = tuple(range(100, 138))
SHARED = ("natural", "mixed", "masks")
SPECIFIC = ("dispersion", "bits", "adjusted")
CHANNELS = ("0", "32", "38")
KINDEX = "ad9625ed755b9c3bec5391aa45d26c2a0a9bc20e2491c37855aacc86a5d84069"
ROWS = "75dd393f509386c28e59b954f69092bab0fb8170667180a6fe1423f47693dff6"
SHAPE = (16, 4, 2, 52)

BIT = ("bits", "adjusted")
COLUMNS = dict(
    natural=("nfard", "sac", "cka", "mae", "cosine"),
    mixed=("sac", "mae"),
    masks=("zest", "zest_ridge", "relative"),
    dispersion=("modeldiff", "mae"),
    bits=("score",),
    adjusted=("score",),
)
SECTIONS = {
    "exact": slice(0, 1),
    "continued": slice(1, 2),
    "negative": slice(2, 14),
    "calibration": slice(14, 52),
}
BIT_STATS = (
    "score",
    "ber",
    "hit_fraction",
    "positive_hit_fraction",
    "negative_hit_fraction",
    "margin_fraction",
    "positive_margin_fraction",
    "negative_margin_fraction",
    "negative_distance_gate_fraction",
    "valid_count",
    "undefined_count",
    "unchanged_count",
    "constant_word",
    "all_positive",
    "all_negative",
    "any_undefined",
    "all_undefined",
)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def keys(obj, names, message):
    require(isinstance(obj, dict) and obj.keys() == set(names), message)


def sha(data):
    return sha256(data).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), "Expected a regular file " + path.name)
    return path.read_bytes()


def parse(data):
    result = json.loads(
        data, object_pairs_hook=_unique, parse_constant=_number, parse_float=lambda x: _number(float(x))
    )
    require(isinstance(result, dict), "Expected a JSON object")
    return result


def checked(path, name, files):
    data = read(path / name)
    require(sha(data) == files[name], "Changed file " + name)
    return data


def job_stem(n, mode, i):
    return f"g{n}_{mode}_{i if i is not None else 'all'}"


def jobs(specific):
    return [(n, m, None) for n in range(16) for m in SHARED] + [
        (n, m, i) for i in OWNERS for n in range(16) for m in specific
    ]


def identity(path, files):
    row = parse(checked(path, "lineage.json", files))
    selected = [*range(8), *range(16, 32), *CAL]
    require(
        row["selected"] == selected and row["parallel_parity"] is True,
        "Unexpected model roles or codec parity",
    )
    keys(row["digests"], map(str, selected), "Invalid model identities")
    digests = list(row["digests"].values())
    require(
        len(set(digests)) == len(selected)
        and all(re.fullmatch("[a-f0-9]{64}", h) for h in (*digests, row["training"], row["calibration"])),
        "Invalid model digest",
    )
    require(
        row["index"] == KINDEX == sha(json.dumps(row["panels"]).encode()) and row["rows_sha256"] == ROWS,
        "Unexpected video group order",
    )
    # Codec worker counts and timing do not determine the experimental pairing.
    return {
        k: row[k]
        for k in (
            "selected",
            "digests",
            "training",
            "calibration",
            "index",
            "panels",
            "rows_sha256",
            "device",
            "numpy",
            "torch",
        )
    }


def baseline(holdout, endpoints, expected):
    """Bind reference observations to their score tables and the same model and video identities."""
    raw = read(holdout / "summary.json")
    meta = parse(raw)
    require(
        (meta["mode"], meta["metric"], meta["rows"], meta["channels"])
        == ("gap2", "direction", 19968, [0, 32, 38]),
        "Unexpected reference protocol",
    )
    require(identity(holdout, meta["files"]) == expected, "Reference panel or model mismatch")
    memo = read(endpoints / "analysis.json")
    analysis = parse(memo)
    archive = read(endpoints / "endpoints.npz")
    require(
        analysis["source_digest"] == sha(raw)
        and analysis["numeric_digest"] == sha(archive)
        and analysis["mode"] == "gap2"
        and analysis["metric"] == "direction"
        and analysis["rows"] == 19968,
        "Broken reference endpoint chain",
    )
    key = "32_direction"
    with np.load(BytesIO(archive), allow_pickle=False) as z:
        get = lambda name: z[key + "__" + name]
        scores, valid = get("scores"), get("valid")
        require(
            scores.shape == SHAPE and valid.shape == SHAPE[:3] + (14,) and valid.dtype == np.bool_,
            "Reference endpoint dimensions",
        )
        all_valid = np.ones(SHAPE, dtype=bool)
        all_valid[..., :14] = valid
        data = matrix(scores, all_valid)
        for name in ("alert", "p", "threshold"):
            require(np.array_equal(data[name], get(name)), "Reference calibration mismatch " + name)
    require(summary(data) == analysis["tables"][key], "Reference table mismatch")

    return data, dict(label=key, source_digest=sha(raw), analysis=sha(memo), numeric_digest=sha(archive))


def collection(path):
    raw = read(path / "summary.json")
    meta = parse(raw)
    specific = tuple(meta["specific"])
    require(
        specific in (SPECIFIC, SPECIFIC[:-1])
        and tuple(meta["shared"]) == SHARED
        and meta["channels"] == [0, 32, 38]
        and meta["rows"] == 19968 * (3 + len(specific)),
        "Unexpected comparison protocol",
    )
    files = meta["files"]
    needed = {"development_rule.json", "lineage.json"}
    needed.update(job_stem(*job) + ext for job in jobs(specific) for ext in (".npz", ".json"))
    keys(files, needed, "Incomplete comparison manifest")
    require(
        {p.name for p in path.iterdir()} == needed | {"summary.json"}, "Unexpected comparison inventory"
    )
    lineage = identity(path, files)
    dev = parse(checked(path, "development_rule.json", files))
    require(
        dev["noise_seed"] == 939201
        and dev["start_seed"] == 413706
        and dev["source_ids"] == list(range(8))
        and dev["radius_levels"] == 20
        and dev["iterations"] == 6
        and dev["step_levels"] == 5,
        "Development setup mismatch",
    )
    if "adjusted" in specific:
        require(
            dev["status"] == "ok"
            and dev["reason"] is None
            and dev["rule"] == asdict(tb.from_development_medians(dev["d0"], dev["d1"])),
            "Incorrect development rule",
        )
    else:
        require(
            dev["status"] == "failed"
            and dev["rule"] is None
            and isinstance(dev["reason"], str)
            and dev["reason"],
            "Missing calibration failure",
        )
    return meta, sha(raw), lineage, dev


def check_query(data, trace, dev):
    """Verify exact RGB8 bytes and ordering before reducing scores across templates."""
    query = trace["query"]
    mode, n = trace["name"], trace["group"]
    require(query["input_seed"] == 190636 + 43 * n, "Invalid anchor seed")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        require(archive.files == ["q"], "Unexpected query arrays")
        q = archive["q"]
    require(
        q.shape == (16, 5, 3, 128, 128) and q.dtype == np.uint8 and sha(q.tobytes()) == query["query"],
        "Query layout or digest mismatch",
    )
    seed = 87001 + 17 * n
    info = query["metadata"]
    if mode == "natural":
        require(info["second_seed"] == seed, "Incorrect second noise seed")
    if mode in ("mixed", "dispersion"):
        require(info["seed"] == seed, "Incorrect design seed")
    if mode in SPECIFIC or mode == "natural":
        require(sha(q[::2].tobytes()) == query["anchor"], "Incorrect anchors")
    if mode in SPECIFIC:
        last = q[::2, 4].astype(np.int16)
        diff = q[1::2, 4].astype(np.int16) - last
        require(
            np.array_equal(q[::2, :4], q[1::2, :4])
            and np.all(np.abs(diff) <= np.minimum(np.minimum(last, 255 - last), 20)),
            "Targeted query bounds",
        )
    if mode in BIT:
        rule = tb.ORIGINAL if mode == "bits" else tb.BitRule(**dev["rule"])
        expected = tb.register(8, target_seed=seed, rule=rule)
        require(
            info["start_seed"] == seed + 1 and all(info[k] == v for k, v in expected.items()),
            "Bit registration mismatch",
        )
    if mode == "masks":
        masks = np.asarray(info["masks"])
        require(
            masks.shape == (16, 9)
            and np.isin(masks, (0, 1)).all()
            and np.all(masks[0] == 1)
            and np.linalg.matrix_rank(np.column_stack([np.ones(16), masks])) == 10
            and seed <= info["seed"] < seed + 32
            and info["index"] == 0,
            "Unidentified mask design",
        )
        grid = np.arange(128) * 3 // 128
        keep = masks[:, grid[:, None] * 3 + grid[None, :]]
        require(
            np.all(q[:, :4] == q[0, :4]) and np.array_equal(q[:, 4], q[0, 4] * keep[:, None]),
            "Incorrect mask application",
        )


def load_panel(path, name, files, dev):
    trace = parse(checked(path, name, files))
    check_query(checked(path, name[:-5] + ".npz", files), trace, dev)
    keys(trace["records"], CHANNELS, "Incomplete delivery channels")
    for channel, block in trace["records"].items():
        for i in trace["owners"]:
            for j in (0, 1):
                f = (i + j) % 2 if trace["name"] in SHARED else j
                k = f"f{f}t{i}"
                if channel == "0":
                    require(trace["reference"][k] == block["hashes"][k], "Local and raw owner mismatch")
    return trace


def score_row(row, mode):
    """Read one precomputed score per front, never mix frames across fronts."""
    if mode in BIT:
        value = row["score"]
        require(
            0 <= value <= 1
            and value == 1.0 - row["ber"]
            and row["valid_count"] + row["undefined_count"] == 8,
            "bit readout",
        )
        # Keep half errors in every rank. All missing bits cannot trigger a claim.
        return {"score": (value, row["valid_count"] > 0)}
    require(isinstance(row, list) and len(row) == 2, "Expected two front hypotheses")
    scores = {}
    for key in COLUMNS[mode]:
        values = [item[key] for item in row]
        if key == "relative":
            values = [v for v in values if v is not None]
        require(all(type(x) in (float, int) and np.isfinite(x) for x in values), "invalid similarity")
        # Both absent implies a panel-wide undefined ratio. Keep a numeric
        # placeholder with false validity. Never publish a table for this case.
        scores[key] = (max(values) if values else 0.0, bool(values))
    return scores


def bit_fields(row):
    extras = dict(
        all_positive=row["constant_word"] and row["constant_valid_bit"] == 1,
        all_negative=row["constant_word"] and row["constant_valid_bit"] == -1,
        any_undefined=row["undefined_count"] > 0,
        all_undefined=row["valid_count"] == 0,
    )
    return [extras[k] if k in extras else row[k] for k in BIT_STATS]


def bit_overview(x):
    """Stratify observations by relative deployment and model role."""
    require(x.shape == SHAPE + (len(BIT_STATS),) and np.isfinite(x).all(), "incomplete bits")

    def describe(z):
        rows = z.reshape(-1, len(BIT_STATS))
        result = dict(zip(BIT_STATS, rows.mean(0).tolist()))
        result.update(
            rows=len(rows),
            constant_words=int(rows[:, BIT_STATS.index("constant_word")].sum()),
            unavailable=int(rows[:, BIT_STATS.index("all_undefined")].sum()),
            missing_bits=int(rows[:, BIT_STATS.index("undefined_count")].sum()),
            perfect_words=int((rows[:, BIT_STATS.index("score")] == 1).sum()),
        )
        return result

    return {str(h): {name: describe(x[:, :, h, sl]) for name, sl in SECTIONS.items()} for h in range(2)}


def registration(n, i, q):
    meta = q["metadata"]
    target = np.array(meta["target"])
    b = meta["rule"]["cos_bias"]
    final = meta["final_cosine"]
    signs = np.array([0 if t is None else 1 if t >= b else -1 for t in final])
    good = signs == target
    undefined = signs == 0
    info = meta["leakage"]
    return dict(
        group=n,
        owner=i,
        anchor=q["anchor"],
        query=q["query"],
        target=target.tolist(),
        target_seed=meta["target_seed"],
        start_seed=meta["start_seed"],
        rule=meta["rule"],
        initial_cosine=meta["initial_cosine"],
        final_cosine=final,
        written=signs.tolist(),
        hit_fraction=float(good.mean()),
        positive_hit_fraction=float(good[target == 1].mean()),
        negative_hit_fraction=float(good[target == -1].mean()),
        margin_fraction=meta["owner_margin_fraction"],
        score=float(good.mean() + 0.5 * undefined.mean()),
        perfect_word=bool(good.all()),
        constant_word=bool(not undefined.any() and np.all(signs == signs[0])),
        missing_bits=int(undefined.sum()),
        mutable_pair_fraction=meta["mutable_pair_fraction"],
        l2_auc=info["l2"]["auc"],
        linf_auc=info["linf"]["auc"],
        zero_pairs=info["zero_pair_count"],
        pair_l2=info["pair_l2"],
        pair_linf=info["pair_linf"],
        returned_owner={},
        positive_l2=float(np.mean(np.asarray(info["pair_l2"])[target == 1])),
        negative_l2=float(np.mean(np.asarray(info["pair_l2"])[target == -1])),
    )


def registration_overview(rows):
    require(
        len(rows) == 64 and len({(r["group"], r["owner"]) for r in rows}) == 64, "bit registration count"
    )
    fields = (
        "hit_fraction",
        "positive_hit_fraction",
        "negative_hit_fraction",
        "margin_fraction",
        "score",
        "mutable_pair_fraction",
        "l2_auc",
        "linf_auc",
        "positive_l2",
        "negative_l2",
    )
    avg = lambda records: {k: float(np.mean([r[k] for r in records])) for k in fields}
    return dict(
        registered=len(rows),
        mean=avg(rows),
        by_owner=[avg([r for r in rows if r["owner"] == i]) for i in range(4)],
        perfect_words=sum(r["perfect_word"] for r in rows),
        constant_words=sum(r["constant_word"] for r in rows),
        missing_bits=sum(r["missing_bits"] for r in rows),
        zero_pairs=sum(r["zero_pairs"] for r in rows),
        records=rows,
    )


def amplitude(rows):
    def field(key):
        a = np.asarray([q[key] for q in rows], float)
        require(np.isfinite(a).all(), "nonfinite amplitude")
        return dict(
            mean=float(a.mean()),
            median=float(np.median(a)),
            maximum=float(a.max()),
            minimum=float(a.min()),
            zeros=int((a == 0).sum()),
            n=int(a.size),
        )

    return {k: field(k) for k in ("l2", "linf", "changed_fraction")}


def extract(specific, loader):
    modes = (*SHARED, *specific)
    labels = [f"{qp}_{m}_{key}" for qp in CHANNELS for m in modes for key in COLUMNS[m]]
    scores = {k: np.full(SHAPE, np.nan) for k in labels}
    states = {k: np.zeros(SHAPE, dtype=bool) for k in labels}
    fit = {mode: [] for mode in BIT if mode in specific}
    observed = {(mode, qp): np.full(SHAPE + (len(BIT_STATS),), np.nan) for mode in fit for qp in CHANNELS}
    probes = {m: [] for m in modes}
    times = []
    scales = np.full((16, 4, 2), np.nan)
    for n, m, i in jobs(specific):
        stem = job_stem(n, m, i)
        trace = loader(stem + ".json")
        owners = list(OWNERS) if i is None else [i]
        require(
            trace["group"] == n and trace["name"] == m and trace["owners"] == owners, stem + " identity"
        )
        q = trace["query"]
        require(q["name"] == m and q["n"] == n, stem + " query")
        probes[m].append(q)
        times.append(dict(panel=stem, **{k: trace[k] for k in ("design_time", "render_time", "total")}))
        if m in BIT:
            fit[m].append(registration(n, i, q))
        for qp in CHANNELS:
            rows = trace["records"][qp]["scores"]
            keys(rows, list(map(str, owners)), stem + " owners")
            for owner in owners:
                tails = (owner, 28 + owner, *NEG, *CAL)
                subject = rows[str(owner)]
                # dispatch already maps physical service IDs to owner-relative
                # IDs for shared queries. A second parity flip would be wrong.
                keys(subject, [f"f{h}t{j}" for h in range(2) for j in tails], stem + " heads")
                for h in (0, 1):
                    for col, j in enumerate(tails):
                        idx = n, owner, h, col
                        row = subject[f"f{h}t{j}"]
                        if m in BIT:
                            observed[m, qp][idx] = bit_fields(row)
                            if col == 0:
                                # Distinguish continuous enrollment from actual
                                # decoded owner responses at both deployments.
                                fields = (
                                    "bits",
                                    "valid_count",
                                    "constant_word",
                                    "score",
                                    "hit_fraction",
                                    "margin_fraction",
                                    "undefined_count",
                                )
                                fit[m][-1]["returned_owner"].setdefault(qp, {})[str(h)] = {
                                    key: row[key] for key in fields
                                }
                        if m == "masks" and qp == "0" and h == col == 0:
                            scales[n, owner] = [r["scale"] for r in row]
                        for key, (s, ok) in score_row(row, m).items():
                            label = f"{qp}_{m}_{key}"
                            scores[label][idx], states[label][idx] = s, ok
    blobs = {k: matrix(x, states[k]) for k, x in scores.items()}
    require(np.isfinite(scales).all(), "missing Zest scale")
    fit_note = {}
    for mode in BIT:
        if mode not in fit:
            fit_note[mode] = dict(available=False, reason="development_rule_unavailable")
        else:
            fit_note[mode] = dict(
                available=True,
                registration=registration_overview(fit[mode]),
                observations={qp: bit_overview(observed[mode, qp]) for qp in CHANNELS},
            )
    amp = {
        m: dict(
            panels=len(qs),
            from_anchor=amplitude([q["amplitude"] for q in qs]),
            paired=amplitude([q["paired"] for q in qs]),
        )
        for m, qs in probes.items()
    }
    z = scales <= 1e-12
    diagnostics = dict(
        seconds=times,
        fit=fit_note,
        amplitude=amp,
        zest=dict(
            main="zest",
            ridge=0,
            masks_per_clip=16,
            clips_per_panel=1,
            scale=scales.tolist(),
            undefined_reference_count=int(z.sum()),
            both_undefined_count=int(z.all(2).sum()),
        ),
    )
    return blobs, diagnostics


def calibration(data, label):
    """Diagnostics on ties, calibration availability, and strict exceedance."""
    s, threshold = data["scores"], data["threshold"]
    test, null = s[..., :14], s[..., 14:]
    limit = threshold[:, :, None, None]
    valid = data["valid"]
    require(np.array_equal(data["alert"], (test > limit) & valid), "operating rule")
    have = np.concatenate([valid, data["null_valid"]], axis=-1)
    available = bool(have.all()) if label.endswith("_masks_relative") else True
    if label.endswith("_masks_relative"):
        # Availability depends only on each owner's uncompressed control fit.
        require(np.all(have == have[:, :, :1, :1]), "partial relative-Zest panel")
    ties = (null == limit).sum(axis=(2, 3))
    return dict(
        available=available,
        reason=None if available else "missing_both_zest_scales",
        threshold_mean=float(threshold.mean()) if available else None,
        threshold_range=[float(threshold.min()), float(threshold.max())] if available else None,
        threshold=threshold.tolist() if available else None,
        panels_with_tied_maximum=int((ties > 1).sum()),
        panels_with_constant_null=int((null.min(axis=(2, 3)) == threshold).sum()),
        total_owner_panels=int(threshold.size),
        test_at_threshold=int((test == limit).sum()),
        full_score_panels_constant=int((np.ptp(s, axis=(2, 3)) == 0).sum()),
        unavailable_tests=int((~valid).sum()),
        unavailable_calibrators=int((~data["null_valid"]).sum()),
        all_tests=int(valid.size),
        all_calibrators=int(data["null_valid"].size),
    )


def intervals(blobs, reference, available):
    """Difference = holdout direction minus independent readout.

    The primary/secondary model ordering is fixed throughout. A given TPR
    does not depend on the negative deployment and a given FPR does not
    depend on the positive. Cache identical paired inputs without pooling.
    """
    results, cache = {}, {}
    for t in (0, 1):
        for h in (0, 1):
            for b in (0, 1):
                key = f"32_{t}{h}{b}"
                main = episode(reference, t, h, b)
                entry = results[key] = {}
                for stat in ("win", "tpr", "fpr"):
                    entry["paired_" + stat] = {}
                    entry["baseline_" + stat] = {}
                for name, data in blobs.items():
                    if not name.startswith("32_") or not available[name]["available"]:
                        continue
                    method = name[3:]
                    comparison = episode(data, t, h, b)
                    for stat in ("win", "tpr", "fpr"):
                        x, y = main[stat], comparison[stat]
                        k = (x.shape, x.tobytes(), y.tobytes())
                        if k not in cache:
                            cache[k] = crossed_interval(x, y, n_boot=20_000, seed=SEED)
                        pair = cache[k]
                        entry[stat] = pair["primary"]
                        entry["paired_" + stat][method] = pair["difference"]
                        entry["baseline_" + stat][method] = pair["baseline"]
    return results


def summarize(blobs, reference, diagnostics, dev):
    cal = {k: calibration(v, k) for k, v in blobs.items()}
    tables = {k: summary(v) for k, v in blobs.items() if cal[k]["available"]}
    unavailable = {k: v["reason"] for k, v in cal.items() if not v["available"]}
    if not diagnostics["fit"]["adjusted"]["available"]:
        unavailable.update({q + "_adjusted_score": dev["reason"] for q in CHANNELS})
    return dict(
        **diagnostics,
        development=dev,
        tables=tables,
        calibration=cal,
        unavailable=unavailable,
        intervals=intervals(blobs, reference, cal),
        paired=dict(
            reference="32_direction",
            sign="holdout direction minus independent readout",
            channel="32",
            n_boot=20000,
            seed=SEED,
            level=0.95,
            panels=16,
            fixed_owners=list(range(4)),
            negatives=list(NEG),
            stratified_by="training front",
            limits="Pointwise descriptive intervals conditional on owners, registration and calibration. "
            "TPR draws panels only. Wins and FPR cross panels with reserved models.",
        ),
        design=dict(
            shape=list(SHAPE),
            axes=["group", "owner", "relative_deployment", "candidate"],
            candidates=["exact", "continued", *NEG, *CAL],
            installation=["original", "exchanged"],
            channels=list(CHANNELS),
            table_indices=["exact 0 / continued 1", "positive installation", "negative installation"],
            queries_per_candidate=16,
            direction="larger is closer",
            readout="Maximum over two whole-panel templates, or one registered 1-BER for bit protocols.",
            ranking="Each positive faces 12 negatives. Ties count half. Tied first places split credit.",
            operating="Strictly exceed the maximum of all 38 calibration models under both deployments. "
            "P is (1 + largest stratum exceedance count including ties) / 20.",
            fit="All eight bits remain in the denominator. Missing bits count half wrong. "
            "An entirely undefined response keeps this rank score but cannot trigger. "
            "Constant words remain visible. Registration uses continuous outputs, observations use RGB8.",
            zest="Use raw OLS cosine as primary. Ridge and relative OLS are sensitivities. "
            "Scale is the control distance used in normalization. A missing scale is omitted. "
            "When both are missing the ratio gets a zero placeholder with false availability. "
            "Such an endpoint has no aggregate table or paired interval.",
            amplitude="RGB code levels across all five frames. Mixed and natural pairs do not hold "
            "the center fixed. Mask pairs belong to one neighborhood.",
        ),
    )


def save(path, note, blobs):
    require(not path.exists() and not path.is_symlink(), "Use a new output directory")
    fields = ("scores", "valid", "null_valid", "alert", "p", "threshold", "counts")
    arrays = {label + "__" + k: box[k] for label, box in blobs.items() for k in fields}
    payload = BytesIO()
    np.savez_compressed(payload, **arrays)
    raw = payload.getvalue()
    note["numeric_digest"] = sha(raw)
    text = json.dumps(note, allow_nan=False, indent=1) + "\n"
    path.mkdir(parents=True, exist_ok=False)
    archive = path / "endpoints.npz"
    output = path / "analysis.json"
    require(
        all(not p.exists() and not p.is_symlink() for p in (archive, output)), "output already exists"
    )
    with archive.open("xb") as stream:
        stream.write(raw)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text)


def analyze(path, holdout, endpoints, out):
    require(not out.exists() and not out.is_symlink(), "Use a new output directory")
    meta, source, identity_row, dev = collection(path)
    reference, origin = baseline(holdout, endpoints, identity_row)
    specific = tuple(meta["specific"])
    blobs, diagnostics = extract(specific, lambda name: load_panel(path, name, meta["files"], dev))
    note = summarize(blobs, reference, diagnostics, dev)
    note.update(
        source_digest=source,
        reference=origin,
        shared=list(SHARED),
        specific=list(specific),
        panel_count=len(jobs(specific)),
        rows=meta["rows"],
    )
    save(out, note, blobs)
    return note


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        note = analyze(args.independent, args.holdout, args.endpoints, args.out)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, IndexError, BadZipFile) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(
        json.dumps(
            dict(
                rows=note["rows"],
                tables=len(note["tables"]),
                unavailable=note["unavailable"],
                numeric_digest=note["numeric_digest"],
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
