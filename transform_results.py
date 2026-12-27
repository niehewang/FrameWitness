"""Reconstruct original thresholds and report paired intervention effects.

Both sets of projected scores are replayed from signed integer tiles.
The original calibration bank remains fixed throughout. Inference is
conditional on the same owners and calibration as in the holdout study.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from crossed_uncertainty import crossed_interval
from holdout_results import episode, file_digest, matrix, score_row, stats, verified_panel
from rank import _read
from tile_replay import audit

VERSIONS = ("p10", "p30", "q8", "q4")
CHANNELS = ("0", "32", "38")
NEG = tuple(range(16, 28))
TRAINED = (*range(8), *range(16, 32))
KINDEX = "ad9625ed755b9c3bec5391aa45d26c2a0a9bc20e2491c37855aacc86a5d84069"


def subjects(i):
    if type(i) is not int or i not in range(4):
        raise ValueError("Invalid owner")
    return [f"f{f}_{k}_{j}" for f in (0, 1) for k in VERSIONS for j in (i, *NEG)]


def collection(path, transformed=False):
    """Bind all requested artifacts to the completed local experiment."""
    meta = _read(path/"summary.json")
    if ((meta["mode"], meta["metric"], meta["rows"], meta["channels"])
            != ("gap2", "direction", 19968, [0, 32, 38])):
        raise ValueError("Expected the fixed probe experiment")
    names = {f"g{n}_gap2_{i}.{ext}" for i in range(4) for n in range(16) for ext in ("json", "npz")}
    names.add("lineage.json")
    selected = list(TRAINED)
    if transformed:
        names.update(("transform.json", "utility.json"))
        if tuple(meta["versions"]) != VERSIONS:
            raise ValueError("Intervention order changed")
    else:
        selected.extend(range(100, 138))
    files = meta["files"]
    if set(files) != names:
        raise ValueError("Incomplete manifest")
    for name in sorted(names):
        if file_digest(path/name) != files[name]:
            raise ValueError("Changed experiment file "+name)
    lineage = _read(path/"lineage.json")
    hashes = lineage["digests"]
    if (lineage["selected"] != selected or list(hashes) != list(map(str, selected))
            or len(set(hashes.values())) != len(selected)
            or not all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values())
            or lineage["index"] != KINDEX or sha256(json.dumps(lineage["panels"]).encode()).hexdigest() != KINDEX
            or lineage["parallel_parity"] is not True):
        raise ValueError("Wrong model identities or panel order")
    return lineage, files


def check_registration(trace, original, n, i):
    """Compare unmodified query, carrier, references and both phase geometries."""
    if (trace["group"], trace["owner"], trace["mode"], trace["seed"]) != (n, i, "gap2", 190636+43*n):
        raise ValueError("Wrong query condition")
    for key in ("group", "mode", "owner", "seed", "query", "reference", "geometry"):
        if trace[key] != original[key]:
            raise ValueError("Different registration "+key)
    names = [f"f{h}t{j}" for h in (0, 1) for j in (i, 4, 5, 6, 7)]
    if list(trace["reference"]) != names:
        raise ValueError("Wrong reference order")
    for key in ("q", "carrier", *("r_"+k for k in names)):
        if trace["arrays"][key] != original["arrays"][key]:
            raise ValueError("Different query or template "+key)


def verified_transform(path, original, n, i, side=128):
    stem = f"g{n}_gap2_{i}"
    trace = _read(path/(stem+".json"))
    check_registration(trace, original, n, i)
    if tuple(trace["records"]) != CHANNELS:
        raise ValueError("Wrong channel order")
    names = subjects(i)
    required = {"r_"+k for k in trace["reference"]}
    for qp, block in trace["records"].items():
        if list(block["scores"]) != names:
            raise ValueError("Transformed candidates out of order")
        for k, row in block["scores"].items():
            if (len(row["change"]) != 5 or row["change"][0] != 0 or "matched" in row
                    or any(set(v) != {"direction", "early", "paired", "paired_tile", "phase"}
                           for v in row["values"])):
                raise ValueError("Unexpected probe support or score fields")
            required.add(f"c{qp}_{k}")
    with np.load(path/(stem+".npz"), allow_pickle=False) as archive:
        if set(archive.files) != required | {"q", "carrier"} or len(archive.files) != len(required)+2:
            raise ValueError("Unexpected tile inventory")
        arrays = {k: archive[k] for k in archive.files}
    if (arrays["q"].shape != (16, 5, side, side, 3) or arrays["q"].dtype != np.uint8
            or arrays["carrier"].shape != (8, 3, side, side) or arrays["carrier"].dtype != np.float32
            or any(arrays[k].shape != (8, 2, side//8, side//8) for k in required)):
        raise ValueError("Wrong array dimensions")
    # The original verified panel checks the byte grid and carrier. Here
    # audit checks every array against its digest and recomputes both phases.
    audit(trace, arrays, "direction")
    check_registration(trace, original, n, i)
    return trace


def check_transformations(records, old, changed):
    keys = {f"{k}_{j}" for j in (*range(4), *NEG) for k in VERSIONS}
    if (set(records) != keys or changed["training"] != old["training"]
            or changed["device"] != old["device"] or changed["panels"] != old["panels"]
            or any(changed["digests"][str(j)] != old["digests"][str(j)] for j in TRAINED)):
        raise ValueError("Wrong source models or video assignment")
    seen = set(old["digests"].values())
    for name, row in records.items():
        key, j = name.split("_")
        report = row["report"]
        policy = report["policy"]
        pruning = key.startswith("p")
        groups = report["groups"]
        if (row["ancestor"] != old["digests"][j] or row["front"] != changed["fronts"][int(j) % 2]
                or row["result"] in seen or not re.fullmatch(r"[0-9a-f]{64}", row["result"])
                or report["source_unchanged"] is not True or report["independent_storage"] is not True
                or report["scope"] != "temp2.Conv2d.weight" or not report["totals"]["changed"]
                or policy["method"] != ("prune" if pruning else "quantize")
                or policy["percent" if pruning else "bits"] != int(key[1:])
                or groups["fusion"]["sha256_before"] != row["ancestor"]
                or groups["fusion"]["sha256_after"] != row["result"]
                or groups["front"]["sha256_before"] != row["front"]):
            raise ValueError("Inconsistent transformation "+name)
        for group in ("front", "bias", "bn", "protected"):
            desc = groups[group]
            if desc["unchanged"] is not True or desc["sha256_before"] != desc["sha256_after"]:
                raise ValueError("Modified protected tensors")
        seen.add(row["result"])


def scores(row, geometry):
    """Keep the stored floating-point scores for ties after replay validation."""
    norms = np.asarray([t["w2"] for t in geometry], float)[:, :, 1].sum(-1)
    energy = np.asarray(row["y2"], float)[:, 1].sum()
    wy = np.asarray([t["wy"] for t in row["replay"]], float)[:, :, 1].sum(-1)
    den = np.sqrt(norms*energy)
    u = np.divide(wy, den, out=np.zeros_like(wy), where=den > 0)
    observed = [v["direction"] for v in row["values"]]
    if not np.allclose(observed, u, atol=2e-8, rtol=0):
        raise ValueError("Center cosine mismatch")
    return max(observed), bool((den > 0).any())


def quality(data):
    """Index utility by the model's training front, independently of the claimant."""
    def table(z):
        return dict(mean=float(np.mean(z)), median=float(np.median(z)),
                    minimum=float(np.min(z)), maximum=float(np.max(z)),
                    by_model=np.mean(z, axis=(1, 2)).tolist())

    expected = {f"{k}_{j}_{f}" for k in ("original", *VERSIONS)
                for j in (*range(4), *NEG, *(range(28, 32) if k == "original" else ())) for f in (0, 1)}
    if set(data) != expected:
        raise ValueError("Incomplete PSNR measurements")
    noisy, front = {}, {}

    def array(method, j, f, field):
        x = np.asarray([t[field] for t in data[f"{method}_{j}_{f}"]], float)
        if x.shape != (16, 8) or not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Invalid PSNR")
        if field == "input" and not np.array_equal(noisy.setdefault(0, x), x):
            raise ValueError("Noise draw changed")
        if field == "front" and not np.array_equal(front.setdefault(f, x), x):
            raise ValueError("Physical front changed")
        return x

    details = {}
    for name in ("original", "continued", *VERSIONS):
        for role, ids in (("owner", range(4)), ("negative", NEG)):
            if name == "continued" and role == "negative":
                continue
            for relative in (0, 1):
                values = []
                for j in ids:
                    f = (j+relative) % 2
                    ref = array("original", j, f, "fusion")
                    k = j+28 if name == "continued" else j
                    method = "original" if name == "continued" else name
                    y = array(method, k, f, "fusion")
                    values.append([y, y-ref, y-array(method, k, f, "front"), y-array(method, k, f, "input")])
                arr = np.asarray(values)
                details[f"{name}_{role}_{relative}"] = {
                    metric: table(arr[:, r]) for r, metric in enumerate(("psnr", "delta", "vs_front", "vs_noisy"))
                }
    return details


def outcomes(s, v, threshold, original, f, b):
    """Use strict exceedance of the unchanged original threshold in every cell."""
    if (s.shape != (16, 4, 2, 13) or v.shape != s.shape or threshold.shape != (16, 4)
            or not np.array_equal(threshold, original["threshold"])):
        raise ValueError("Score dimensions or threshold mismatch")
    if not np.isfinite(s).all() or not np.isfinite(threshold).all() or v.dtype != bool:
        raise ValueError("Invalid score or coverage")
    a, neg = s[:, :, f, 0], s[:, :, b, 1:]
    leaders = a >= neg.max(-1)
    tied = a[..., None] == neg
    flags = (s > threshold[:, :, None, None]) & v
    change = dict(win=(a[..., None] > neg)+.5*tied, tie=tied.astype(float),
                  top=leaders/(1+tied.sum(-1)), gap=a-neg.max(-1), mean=a,
                  tpr=flags[:, :, f, 0].astype(float), fpr=flags[:, :, b, 1:].astype(float),
                  coverage=v[:, :, f, 0].astype(float), ncoverage=v[:, :, b, 1:].astype(float))
    prior = episode(original, 0, f, b)
    intervals = {k: crossed_interval(change[k], prior[k]) for k in ("win", "tpr", "fpr")}
    return stats(change), intervals


def extract(holdout, transforms):
    """Replay both ledgers without a separately exported analysis archive."""
    original = {q: np.full((16, 4, 2, 52), np.nan) for q in CHANNELS}
    before = {k: np.zeros_like(x, bool) for k, x in original.items()}
    values = {q+"_"+v: np.full((16, 4, 2, 13), np.nan) for q in CHANNELS for v in VERSIONS}
    valid = {k: np.zeros_like(x, bool) for k, x in values.items()}
    for n in range(16):
        for i in range(4):
            base = verified_panel(holdout, n, i)
            trace = verified_transform(transforms, base, n, i)
            for q in CHANNELS:
                previous = base["records"][q]["scores"]
                block = trace["records"][q]["scores"]
                for f in (0, 1):
                    for r, j in enumerate((i, i+28, *NEG, *range(100, 138))):
                        endpoint = score_row(previous[f"f{f}t{j}"], base["geometry"], "direction", f)
                        original[q][n, i, f, r], before[q][n, i, f, r] = endpoint["direction"]
                    for m in VERSIONS:
                        key = q+"_"+m
                        for r, j in enumerate((i, *NEG)):
                            entry = block[f"f{f}_{m}_{j}"]
                            values[key][n, i, f, r], valid[key][n, i, f, r] = scores(entry, trace["geometry"])
    return {k: matrix(x, before[k]) for k, x in original.items()}, values, valid


def analyze(holdout, transforms, out):
    if out.exists() or out.is_symlink():
        raise ValueError("Use a new output directory")
    old, _ = collection(holdout)
    changed, _ = collection(transforms, transformed=True)
    original_digest = file_digest(holdout/"summary.json")
    if changed["prior"] != original_digest:
        raise ValueError("Different original experiment")
    check_transformations(_read(transforms/"transform.json"), old, changed)
    utility = quality(_read(transforms/"utility.json"))
    base, values, valid = extract(holdout, transforms)
    tables, intervals = {}, {}
    for k, s in values.items():
        q = k.split("_")[0]
        tables[k], intervals[k] = {}, {}
        for f in (0, 1):
            for b in (0, 1):
                label = f"{f}{b}"
                tables[k][label], intervals[k][label] = outcomes(s, valid[k], base[q]["threshold"], base[q], f, b)
    out.mkdir(parents=True, exist_ok=False)
    destination = out/"endpoints.npz"
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **{k+"__scores": s for k, s in values.items()},
                            **{k+"__valid": v for k, v in valid.items()})
    report = dict(source_digest=file_digest(transforms/"summary.json"), numeric_digest=file_digest(destination),
                  original=original_digest, tables=tables, intervals=intervals, utility=utility,
                  limits="Empirical stress test with original thresholds. Differences are transformed minus "
                         "original. Utility fronts are relative to the fitted module.")
    with (out/"analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=1)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("holdout", "transforms", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args(argv)
    analyze(args.holdout, args.transforms, args.out)


if __name__ == "__main__":
    main()
