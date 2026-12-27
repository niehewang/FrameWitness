"""Summarize directional, masked or full-output comparisons.

All methods use larger scores for a closer match. Compare models within
each owner and video. Resolve ties fractionally. Report the macro average
across corpora separately from the number of comparisons.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


VALIDATION_VIDEOS = (
    "aerobatics", "car-race", "carousel", "cats-car", "chamaleon", "deer", "giant-slalom", "girl-dog",
)
# SHA-256 of an ordered JSON array of [collection, video, first window index,
# query seed]. Original indices are retained when a video is excluded.
BENCHMARK_SHA256 = "3b2d77cfea2a53a65e442af719c887091b060b2c857c69ea7eb576f87ab93226"
READOUTS = ("modeldiff", "sac", "nfard", "cka", "mae", "cosine")
MASKED = ("zest.raw", "zest.matched")
MODES = ("far", "refresh", "random", "suffix", "both")
EXTERNAL = ("AA", "AB", "BA", "BB")


def check_order(headers):
    if len(headers) != 47:
        raise ValueError("Expected 47 registered videos")
    identity = []
    for i, row in enumerate(headers):
        dataset, video = row.get("dataset"), row.get("video")
        start, seed = row.get("first_index"), row.get("seed")
        if (not isinstance(dataset, str) or not isinstance(video, str)
                or type(start) is not int or start < 0 or start % 6
                or type(seed) is not int or seed != 39143 + 101 * i):
            raise ValueError(f"Invalid video header at position {i}")
        identity.append([dataset, video, start, seed])
    data = json.dumps(identity, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if hashlib.sha256(data).hexdigest() != BENCHMARK_SHA256:
        raise ValueError("Registered video order, membership or first window index changed")


def check_validation(entry):
    if entry.get("videos") != list(VALIDATION_VIDEOS):
        raise ValueError("Expected the ordered eight-video validation split")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _number(x):
    if type(x) not in (int, float) or not -math.inf < x < math.inf:
        raise ValueError("Expected a finite number")
    return x


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular result file")
    entry = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique,
                       parse_constant=_number, parse_float=lambda x: _number(float(x)))
    if not isinstance(entry, dict):
        raise ValueError("Expected a result object")
    return entry


def _vector(values, n, *, bounded=False, integer=False):
    if not isinstance(values, list) or len(values) != n:
        raise ValueError(f"Expected a vector of length {n}")
    for x in values:
        _number(x)
        if (bounded and abs(x) > 1) or (integer and type(x) is not int):
            raise ValueError("Invalid score or integer moment")
    return values


def _moments(row, n):
    ref = _vector(row["ref2"], n, integer=True)
    test = _vector(row["test2"], n, integer=True)
    dot = _vector(row["dot"], n, integer=True)
    limit = 3 * 128 * 128 * 255**2
    for a, b, d in zip(ref, test, dot):
        if not (0 <= a <= limit and 0 <= b <= limit and d * d <= a * b):
            raise ValueError("Impossible RGB response moments")
    return ref, test, dot


def _keys(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError("Missing or unexpected result fields")


def _slots(i):
    return [f"b0t{i}", f"b1t{i}", f"b0t{16+i}", f"b1t{16+i}",
            *(f"b0t{j}" for j in range(4, 16)), *(f"b1t{j}" for j in range(8, 16)), "s0", "s1"]


def _check_row(row, n, baseline):
    fields = ["score", "matched", "transfer", "ref2", "test2", "dot",
              "neg_l1", "matched_l1", "early", "changed"]
    readers = ("rawread", "matchedread") if baseline else ()
    _keys(row, [*fields, *readers])
    for name in ("score", "matched", "transfer"):
        _vector(row[name], n, bounded=name != "transfer")
    _moments(row, n)
    for name in ("neg_l1", "matched_l1"):
        _number(row[name])
    for name in ("early", "changed"):
        if type(row[name]) is not int or row[name] < 0:
            raise ValueError("Expected a nonnegative change count")
    for name in readers:
        _keys(row[name], READOUTS)
        for scalar in row[name].values():
            _number(scalar)


def check_measurements(entry, *, validation=False, cascade=False):
    """Check all recorded slots, including controls and channels outside the chosen readout."""
    n = 8 if validation else 6
    blocks = (("external", MODES[:-1], ("AA", "BB")), ) if cascade else (
        ("standard", MODES, range(4)), ("masked", ("zest", "zestedge"), range(4)))
    quality = entry.get("quality")
    expected = set(EXTERNAL) if cascade else {
        "s0", "s1", *(f"b{base}t{i}" for base in (0, 1) for i in range(20))}
    if not isinstance(quality, dict) or not (expected | {"input"}) <= set(quality):
        raise ValueError("Missing quality measurements")
    for vector in quality.values():
        _vector(vector, n)
    for section, modes, owners in blocks:
        bank = entry.get(section)
        _keys(bank, [f"{mode}_{i}" for mode in modes for i in owners])
        for mode in modes:
            baseline = not cascade and mode in ("far", "refresh")
            channels = ("0", "32", "38", "-32") if validation and baseline else ("0", "32", "38")
            for i in owners:
                measurements = bank[f"{mode}_{i}"]
                _keys(measurements, channels)
                for slots in measurements.values():
                    _keys(slots, EXTERNAL if cascade else _slots(i))
                    for row in slots.values():
                        if section == "masked":
                            _vector(row, 2, bounded=True)
                        else:
                            _check_row(row, n, baseline)


def mean(values):
    if not values:
        raise ValueError("Empty score list")
    return sum(values) / len(values)


def value(row, field, n=6):
    if field in MASKED:
        return _vector(row, 2, bounded=True)[int(field == "zest.matched")]
    if "." in field:
        group, method = field.split(".")
        if group not in ("rawread", "matchedread") or method not in READOUTS:
            raise ValueError("Unknown output readout")
        return _number(row[group][method])
    if field == "pooled":
        ref, test, dot = _moments(row, n)
        norm = math.sqrt(sum(ref)) * math.sqrt(sum(test))
        return max(-1.0, min(1.0, sum(dot) / norm)) if norm else 0.0
    if field in ("score", "matched", "transfer"):
        return mean(_vector(row[field], n, bounded=field != "transfer"))
    if field in ("neg_l1", "matched_l1"):
        return _number(row[field])
    raise ValueError("Unknown comparison field")


def match(positive, negatives):
    if not negatives or not all(math.isfinite(x) for x in [positive, *negatives]):
        raise ValueError("Missing or nonfinite comparison")
    ties = sum(positive == x for x in negatives)
    higher = sum(positive > x for x in negatives)
    return {"pair": (higher + .5 * ties) / len(negatives),
            "top1": 1.0 / (1 + ties) if max(negatives) <= positive else 0.0,
            "margin": positive - max(negatives)}


def average(items):
    return {k: mean([sample[k] for sample in items]) for k in ("pair", "top1", "margin")}


def compare_video(obs, mode="far", channel=32, field="score", tuned=False, base=0):
    n = 8 if "videos" in obs else 6
    if n == 8:
        check_validation(obs)
    if channel not in (0, 32, 38) and not (channel == -32 and n == 8 and mode in ("far", "refresh")):
        raise ValueError("Channel is unavailable for this mode")
    if mode in ("zest", "zestedge"):
        if field not in MASKED:
            raise ValueError("Select zest.raw or zest.matched for masked comparisons")
        readings = obs["masked"]
    else:
        if mode not in MODES or field in MASKED or ("." in field and mode not in ("far", "refresh")):
            raise ValueError("Comparison field is unavailable for this probe")
        readings = obs["standard"]
    rows = []
    for i in range(4):
        scores = readings[f"{mode}_{i}"][str(channel)]
        pos = value(scores[f"b1t{i + 16 * tuned}"], field, n)
        neg = [value(scores[f"b{base}t{j}"], field, n) for j in range(8, 16)]
        rows.append(match(pos, neg))
    return average(rows)


def compare_cascade(obs, mode="far", channel=32, field="score"):
    # A positive contrast favors the same second-stage module.
    if mode not in MODES[:-1] or channel not in (0, 32, 38) or "." in field:
        raise ValueError("Unavailable two-stage comparison")
    rows = {}
    for ref, tail, front in (("AA", "BA", "AB"), ("BB", "AB", "BA")):
        a = obs["external"][f"{mode}_{ref}"][str(channel)]
        rows[ref] = match(value(a[tail], field), [value(a[front], field)])
    return rows


def summarize(folder, mode, channel, field, tuned, base, cascade):
    paths = sorted(folder.glob("video_*.json"))
    validation = folder / "validation.json"
    if validation.exists():
        if paths or cascade:
            raise ValueError("Use the validation directory alone")
        entry = _read(validation)
        check_validation(entry)
        check_measurements(entry, validation=True)
        return {"aggregate_over_eight_videos": compare_video(entry, mode, channel, field, tuned, base)}
    if [p.name for p in paths] != [f"video_{i:03d}.json" for i in range(47)]:
        raise ValueError("The five-corpus score requires all 47 video files")
    buckets = {}
    headers = []
    for path in paths:
        entry = _read(path)
        if "videos" in entry:
            raise ValueError("Unexpected validation split in benchmark")
        headers.append({k: entry.get(k) for k in ("dataset", "video", "first_index", "seed")})
        check_measurements(entry, cascade=cascade)
        label = entry["dataset"]
        if cascade:
            sample = compare_cascade(entry, mode, channel, field)
        else:
            sample = {"controlled": compare_video(entry, mode, channel, field, tuned, base)}
        buckets.setdefault(label, []).append(sample)
    check_order(headers)
    if {k: len(v) for k, v in buckets.items()} != {
            "DAVIS-test": 22, "Set8": 7, "Vid4": 4, "REDS4": 4, "UDM10": 10}:
        raise ValueError("Incorrect corpus counts")
    ids = ["AA", "BB"] if cascade else ["controlled"]
    per_corpus = {k: {r: average([s[r] for s in v]) for r in ids} for k, v in buckets.items()}
    macro = {r: average([v[r] for v in per_corpus.values()]) for r in ids}
    return {"per_corpus": per_corpus, "macro": macro}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--mode", default="far")
    ap.add_argument("--channel", type=int, choices=(0, 32, 38, -32), default=32)
    ap.add_argument("--field", default="score")
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--base", type=int, choices=(0, 1), default=0)
    ap.add_argument("--cascade", action="store_true")
    cfg = ap.parse_args()
    if cfg.cascade and (cfg.tuned or cfg.base):
        ap.error("The two-stage comparison does not use --base or --tuned")
    print(json.dumps(summarize(**vars(cfg)), indent=2, allow_nan=False))
