"""Recover transfer rankings and matched input contrasts from local evaluation results.

Pixel projections are reconstructed from integer Gram and cross moments.
Every projected tile score is independently recomputed before ranking.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

import crossed_uncertainty as cu
from holdout_results import episode, file_digest, matrix, summary
from rank import _read, _number, _unique

CORPORA = ("ucf", "live", "reds")
MODES = ("gap10", "oneside", "random2", "far_gap", "refresh")
METRICS = ("direction", "tile")
CHANNELS = (0, 32, 38)
NEG = tuple(range(16, 28))
TILE = (8, 16, 16)
TOL = 2e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(obj, fields, label):
    require(isinstance(obj, dict) and set(obj) == set(fields), label)


def array(raw, shape, tag, lo, hi, integer=False):
    x = np.asarray(raw)
    require(x.shape == shape and x.dtype.kind in ("iu" if integer else "iuf"), tag)
    require(np.isfinite(x).all() and x.min() >= lo and x.max() <= hi, tag)
    return x.astype(float)


def replay(ref, response):
    """Independent, per-window SVD of exact integer tile sums.

    ref [10,8,16,16] is grouped by front then owner and controls 4..7.
    response [channels,28,8,16,16] is ordered as in labels(). Results
    carry both reference hypotheses on the last axis until group pooling.
    """
    for t in (ref, response):
        require(
            t.dtype == np.int32 and t.min() >= -16_320_000 and t.max() <= 16_320_000, "tile range or dtype"
        )
    require(
        ref.shape == (10, *TILE) and response.shape in ((1, 28, *TILE), (3, 28, *TILE)), "tile dimensions"
    )
    z = ref.reshape(2, 5, 8, -1).astype(np.float64) / 64000
    a = z[:, 0]
    controls = z[:, 1:].transpose(0, 2, 3, 1)
    u, s, _ = np.linalg.svd(controls, full_matrices=False)
    active = s > 1e-6 * s[..., :1]
    u = u * active[..., None, :]
    w = a - (u @ (u.swapaxes(-1, -2) @ a[..., None]))[..., 0]
    residual = (w * w).sum(-1)
    w[residual < 1e-8] = 0.0
    y = response.reshape(*response.shape[:2], -1).astype(np.float64) / 64000
    y2 = (y * y).sum(-1)
    out = {}
    for metric, template in (("direction", w), ("tile", a)):
        t = template.reshape(2, -1)
        norm = np.sqrt(y2[..., None] * (t * t).sum(-1))
        product = np.einsum("cjk,hk->cjh", y, t)
        cos = np.divide(product, norm, out=np.zeros_like(product), where=norm > 0.0)
        require(np.all(np.abs(cos) <= 1 + 1e-12), "invalid replayed cosine")
        out[metric] = (cos, norm > 0.0)
    return out, active.sum(-1), int(np.count_nonzero(residual < 1e-8))


CAP = 128 * 128 * 255_000**2  # Exactly representable in binary64.
SHAPE = (16, 4, 2, 14)
READOUTS = {
    # resolution, projection, aggregation
    "exclusive": ("pixel", True, "mean"),
    "luma": ("pixel", False, "mean"),
    "tile_exclusive": ("tile", True, "mean"),
    "blocks": ("tile", False, "mean"),
    "pooled_exclusive": ("pixel", True, "pooled"),
    "pooled_luma": ("pixel", False, "pooled"),
    "direction": ("tile", True, "pooled"),
    "tile": ("tile", False, "pooled"),
}
SAVED = ("exclusive", "luma")
PAIRS = tuple(combinations(range(4), 2))


def project(gram, cross):
    """One window. Return ||w||^2 and Y w, in squared milli-luma units.

    R contains four control columns and c=R' a. In the retained eigenspace
    beta=(R'R)^+ c, w'w=a'a-c'beta, Yw=Ya-YR beta. A binary64 subtraction
    can lose the *entire* result near the norm cutoff. Diagonalize just the
    integer 4x4 control Gram by high-precision symmetric Jacobi rotations,
    and round to binary64 only after subtracting. No direct pixel inputs.
    """
    with localcontext() as ctx:
        ctx.prec = 80
        g = [[Decimal(x) for x in row[1:]] for row in gram.tolist()[1:]]
        v = [[Decimal(int(i == j)) for j in range(4)] for i in range(4)]
        for _ in range(96):
            i, j = max(PAIRS, key=lambda ij: abs(g[ij[0]][ij[1]]))
            b = g[i][j]
            if abs(b) < Decimal("1e-54"):
                break
            tau = (g[j][j] - g[i][i]) / (2 * b)
            t = (1 if tau >= 0 else -1) / (abs(tau) + (1 + tau * tau).sqrt())
            c = 1 / (1 + t * t).sqrt()
            s = t * c
            g[i][i] -= t * b
            g[j][j] += t * b
            g[i][j] = g[j][i] = Decimal(0)
            for k in range(4):
                if k != i and k != j:
                    x, y = g[k][i], g[k][j]
                    g[k][i] = g[i][k] = c * x - s * y
                    g[k][j] = g[j][k] = s * x + c * y
                x, y = v[k][i], v[k][j]
                v[k][i], v[k][j] = c * x - s * y, s * x + c * y
        else:
            raise ValueError("control eigensolver did not converge")
        lam = [g[k][k] for k in range(4)]
        require(min(lam) >= -Decimal("1e-48"), "indefinite control Gram")
        # pinv(R,rcond=1e-6) truncates singular values, not eigenvalues.
        cutoff = max(lam) * Decimal("1e-12")
        active = [j for j in range(4) if lam[j] > cutoff + Decimal("1e-48")]
        target = gram[0].tolist()
        beta = [Decimal(0)] * 4
        for j in active:
            alpha = sum(v[k][j] * target[k + 1] for k in range(4)) / lam[j]
            for k in range(4):
                beta[k] += v[k][j] * alpha

        def residual(row):
            return row[0] - sum(x * y for x, y in zip(row[1:], beta))

        norm2 = residual(target)
        require(norm2 >= -Decimal("1e-28"), "negative residual energy")
        # ||w|| < 1e-6 in luma = ||1000 w||^2 < 1e-6.
        if norm2 < Decimal("1e-6") - Decimal("1e-28"):
            return 0.0, np.zeros(len(cross)), len(active)
        dots = np.array([float(residual(row)) for row in cross.tolist()])
        return float(norm2), dots, len(active)


def compatible(gram, cross, y2, rt, yt):
    """Necessary compatibility of integer energies, cross moments and tiles.

    rt [2,8,5,256], yt [28,8,256] are sums rather than averages.
    For the six fields (owner, four controls, candidate), 64 H - S S'
    is the scaled Gram after subtracting each field's 8x8 block means.
    All integer products and sums here are below 2**58 in magnitude.
    """
    require(np.array_equal(gram, gram.swapaxes(-1, -2)), "asymmetric Gram")
    for sums, norms in ((rt, gram.diagonal(axis1=-2, axis2=-1)), (yt, y2)):
        q, rem = np.divmod(sums, 64)
        # Minimum integer energy at fixed block sum, attained by q and q+1.
        lower = (64 * q * q + (2 * q + 1) * rem).sum(-1)
        require(
            np.all(norms >= lower) and not ((norms - lower) % 2).any(),
            "incompatible integer energy or parity",
        )
    centered = np.empty((28, 2, 8, 6, 6), dtype=np.int64)
    centered[..., :5, :5] = 64 * gram - rt @ rt.swapaxes(-1, -2)
    xy = 64 * cross - np.einsum("hwkd,jwd->jhwk", rt, yt)
    centered[..., :5, 5] = xy
    centered[..., 5, :5] = xy
    centered[..., 5, 5] = (64 * y2 - (yt * yt).sum(-1))[:, None, :]
    scale = np.abs(centered).max(axis=(-2, -1))
    require(
        np.all(np.linalg.eigvalsh(centered)[..., 0] >= -64 * np.finfo(float).eps * scale),
        "pixel Gram incompatible with tile sums",
    )


def cosine(dot, norm2, energy):
    scale = np.sqrt(norm2 * energy)
    z = np.divide(dot, scale, out=np.zeros_like(scale), where=scale > 0.0)
    require(np.all(np.abs(z) <= 1 + 1e-11), "invalid cosine")
    return z.clip(-1.0, 1.0)


def aggregate(dot, norm2, energy):
    """[candidate,front,window] moments. Never maximize across fronts per window."""
    energy = energy[:, None, :].astype(float)
    norm2, dot = norm2.astype(float), dot.astype(float)
    avg = cosine(dot, norm2, energy).mean(-1)
    pooled = cosine(dot.sum(-1), norm2.sum(-1), energy.sum(-1))
    return (avg, ((norm2 > 0) & (energy > 0)).any(-1)), (pooled, (norm2.sum(-1) * energy.sum(-1)) > 0)


def full_resolution(gram, cross, y2):
    norm2 = np.empty((2, 8))
    dots = np.empty((28, 2, 8))
    ranks = np.empty((2, 8), dtype=int)
    for h, w in product(range(2), range(8)):
        norm2[h, w], dots[:, h, w], ranks[h, w] = project(gram[h, w], cross[:, h, w])
    out = {}
    out["exclusive"], out["pooled_exclusive"] = aggregate(dots, norm2, y2)
    out["luma"], out["pooled_luma"] = aggregate(cross[..., 0], gram[..., 0, 0], y2)
    return out, ranks, int((norm2 == 0).sum())


def tile_means(rt, yt):
    """Like holdout exclusive and luma, with pixel values replaced by block means."""
    x = rt.astype(float) / 64_000
    y = yt.astype(float) / 64_000
    z = x[:, :, 0]
    u, s, _ = np.linalg.svd(x[:, :, 1:].swapaxes(-1, -2), full_matrices=False)
    u *= (s > s[..., :1] * 1e-6)[..., None, :]
    w = z - (u @ (u.swapaxes(-1, -2) @ z[..., None]))[..., 0]
    power = np.sum(w * w, axis=-1)
    w[power < 1e-12] = 0.0
    out = {}
    for k, ref in (("blocks", z), ("tile_exclusive", w)):
        dots = np.einsum("hwd,jwd->jhw", ref, y)
        out[k] = aggregate(dots, (ref * ref).sum(-1), (y * y).sum(-1))[0]
    return out, int((power < 1e-12).sum()), int(((power >= 1e-12) & (power < 1e-8)).sum())


def panel(obj, ref, response, tag):
    """Check all 28x2 branch scores before any maximum or ranking."""
    px = obj["pixel"]
    keys(px, ("gram", "cross", "y2", *SAVED), tag + " moments")
    gram = array(px["gram"], (2, 8, 5, 5), tag + " Gram", -CAP, CAP, True).astype(np.int64)
    cross = array(px["cross"], (28, 2, 8, 5), tag + " cross", -CAP, CAP, True).astype(np.int64)
    y2 = array(px["y2"], (28, 8), tag + " y2", 0, CAP, True).astype(np.int64)
    tiles, tile_ranks, tile_drop = replay(ref, response)
    rt = ref.reshape(2, 5, 8, 256).transpose(0, 2, 1, 3).astype(np.int64)
    yt = response.reshape(28, 8, 256).astype(np.int64)
    compatible(gram, cross, y2, rt, yt)
    count = array(obj["checks"], (1, 28, 5), tag + " checks", 0, 8 * (128 * 128 * 3), True)[0, :, 2]
    require(
        np.all(y2.sum(-1) <= (299**2 + 587**2 + 114**2) * 255**2 * count),
        tag + " energy exceeds RGB change count",
    )
    out, ranks, dropped = full_resolution(gram, cross, y2)
    means, mean_drop, different = tile_means(rt, yt)
    require(tile_drop == mean_drop + different, tag + " inconsistent tile cutoffs")
    out.update(means)
    for k in METRICS:
        scores, valid = tiles[k]
        out[k] = scores[0], valid[0]
    errors = {}
    for k in (*SAVED, "direction"):
        saved = (
            array(px[k], (28, 2), tag + " " + k, -1.0, 1.0)
            if k in SAVED
            else array(obj["scores"], (1, 28, 2), tag + " direction", -1.0 - 1e-12, 1.0 + 1e-12)[0]
        )
        scores, valid = out[k]
        errors[k] = float(np.abs(saved - scores).max())
        require(
            errors[k] <= TOL and not saved[~valid].any(),
            f"{tag} {k} branch mismatch, max absolute error {errors[k]}",
        )
        # Use independently checked recorded values to preserve holdout exact ties.
        out[k] = saved, valid
    seen = {}
    for j, digest in enumerate(obj["output"][0]):
        row = [px[k][j] for k in ("cross", "y2", *SAVED)]
        require(seen.setdefault(digest, row) == row, tag + " duplicate RGB with different moments")
    stats = dict(
        pixel_rank=np.bincount(ranks.ravel(), minlength=5),
        tile_rank=np.bincount(tile_ranks.ravel(), minlength=5),
        pixel_drop=dropped,
        tile_mean_drop=mean_drop,
        tile_pool_drop=tile_drop,
        different_tile_cutoff=different,
        zero_y_windows=int((y2 == 0).sum()),
    )
    return out, errors, stats


def labels(owner):
    refs = [f"f{h}t{j}" for h in (0, 1) for j in (owner, 4, 5, 6, 7)]
    ids = [f"f{h}t{j}" for h in (0, 1) for j in (owner, 28 + owner, *NEG)]
    return refs, ids


def jobs():
    return [(k, "gap2", (32,)) for k in CORPORA] + [("konvid", m, CHANNELS) for m in MODES]


def baseline(folder):
    """Verify all recorded files before reading the matched control scores."""
    meta = _read(folder / "summary.json")
    names = {f"{k}_{mode}_{i}.{ext}" for k, mode, _ in jobs() for i in range(4) for ext in ("json", "npz")}
    names.update(("lineage.json", "baseline.npz"))
    files = meta["files"]
    require(
        meta["rows"] == 32256 and set(files) in (names, names | {"illustrations.npz"}), "Incomplete study"
    )
    for name, h in files.items():
        require(file_digest(folder / name) == h, "Changed file " + name)
    source = _read(folder / "lineage.json")
    require(set(source["panels"]) == set(CORPORA), "Missing video corpus")
    with np.load(folder / "baseline.npz", allow_pickle=False) as b:
        expected = {f"{q}_{m}" for q in CHANNELS for m in METRICS}
        require(set(b.files) == expected and len(b.files) == len(expected), "Missing control readout")
        return {k: matrix(array(b[k], SHAPE, k, -1.0 - TOL, 1.0 + TOL)) for k in b.files}


def control_scores(obj, ref, response, tag):
    """Read all three channels without dropping zero-norm windows."""
    out, _, _ = replay(ref, response)
    saved = array(obj["scores"], (3, 28, 2), tag, -1.0 - TOL, 1.0 + TOL)
    values, valid = out["direction"]
    require(
        np.max(np.abs(saved - values)) <= TOL and not saved[~valid].any(),
        tag + " inconsistent projected tile score",
    )
    out["direction"] = (saved, valid)
    return out


def put(store, key, n, i, s, v):
    require(s.shape == v.shape == (28, 2), "Missing branch")
    if key not in store:
        store[key] = {"scores": np.full(SHAPE, np.nan), "valid": np.zeros(SHAPE, dtype=bool)}
    store[key]["scores"][n, i] = s.max(-1).reshape(2, 14)
    store[key]["valid"][n, i] = v.any(-1).reshape(2, 14)


def collect(folder):
    values, diagnostics = {}, {}
    anchors = {}
    for corpus, mode, channels in jobs():
        totals = {}
        for i in range(4):
            stem = f"{corpus}_{mode}_{i}"
            refs, ids = labels(i)
            rows = json.loads(
                (folder / (stem + ".json")).read_bytes(),
                object_pairs_hook=_unique,
                parse_constant=_number,
                parse_float=lambda z: _number(float(z)),
            )
            require(isinstance(rows, list) and len(rows) == 16, "Incomplete records " + stem)
            with np.load(folder / (stem + ".npz"), allow_pickle=False) as z:
                require(len(z.files) == 2 and set(z.files) == {"templates", "responses"}, "Tile fields")
                ref, response = z["templates"], z["responses"]
                require(
                    ref.shape == (16, 10, *TILE) and response.shape == (16, len(channels), 28, *TILE),
                    "Tile shapes",
                )
            for n, obj in enumerate(rows):
                tag = f"{stem}.{n}"
                require(
                    (
                        obj["owner"],
                        obj["n"],
                        obj["mode"],
                        obj["channels"],
                        obj["seed"],
                        obj["references"],
                        obj["candidates"],
                    )
                    == (i, n, mode, list(channels), 190636 + 43 * n, refs, ids),
                    tag + " wrong panel",
                )
                pair = obj["anchor"], obj["w"]
                require(anchors.setdefault((corpus, n), pair) == pair, tag + " changed input or carrier")
                changed = array(obj["checks"], (len(channels), 28, 5), tag, 0, 8 * 128 * 128 * 3, True)
                cut = 0 if mode == "refresh" else (2 if mode == "far_gap" else 1)
                require(not changed[..., :cut].any(), tag + " early response")
                if corpus == "konvid":
                    scores = control_scores(obj, ref[n], response[n], tag)
                    for name, (s, v) in scores.items():
                        for q, channel in enumerate(channels):
                            put(values, f"{corpus}_{mode}_{channel}_{name}", n, i, s[q], v[q])
                else:
                    result, _, stats = panel(obj, ref[n], response[n], tag)
                    for name, (s, v) in result.items():
                        put(values, f"{corpus}_{mode}_32_{name}", n, i, s, v)
                    for key, w in stats.items():
                        totals[key] = totals.get(key, 0) + w
        if totals:
            diagnostics[corpus] = {k: np.asarray(v).tolist() for k, v in totals.items()}
    require(
        len(values) == 54 and all(np.isfinite(x["scores"]).all() for x in values.values()),
        "Incomplete transfer scores",
    )
    return values, diagnostics


def analyze(values, base):
    """Pair KoNViD controls to original probes. Compare resolutions only within a corpus."""
    groups, heads = cu.resample_counts()

    def interval(v):
        return cu._summarize(v, groups, heads)

    tables, intervals, counts = {}, {}, {}
    samples = {k: matrix(d["scores"], d["valid"]) for k, d in values.items()}
    for k, sample in samples.items():
        tables[k] = summary(sample)
        counts[k] = values[k]["valid"].sum((0, 1)).tolist()
        intervals[k] = {}
        control = k.startswith("konvid_")
        if control:
            compare = base["_".join(k.split("_")[-2:])]
        else:
            corpus, metric = k.split("_gap2_32_")
            factors = READOUTS[metric]
            others = {
                m: samples[corpus + "_gap2_32_" + m]
                for m, f in READOUTS.items()
                if m in METRICS or sum(x != y for x, y in zip(factors, f)) == 1
            }
        for cell in tables[k]:
            t, f, b = map(int, cell)
            if control and f == 0:
                continue
            win = episode(sample, t, f, b)["win"]
            if control:
                delta = interval(episode(compare, t, f, b)["win"] - win)
            else:
                delta = {m: interval(win - episode(d, t, f, b)["win"]) for m, d in others.items()}
            intervals[k][cell] = dict(win=interval(win), paired_win=delta)
    return dict(
        tables=tables,
        intervals=intervals,
        valid_counts=counts,
        design=dict(
            readouts=READOUTS,
            head_order=["exact", "continued", *NEG],
            score_axes=["group", "owner", "relative_front", "head"],
            cells="Target type, target front, rival front. One means continued or exchanged.",
            paired_win="KoNViD original minus alternative. Else current readout minus comparator.",
            n_boot=cu.N_BOOT,
            seed=cu.SEED,
            level=0.95,
            owners_fixed=True,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    base = baseline(args.transfer)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        values, diagnostics = collect(args.transfer)
        report = analyze(values, base)
    args.out.mkdir(parents=True, exist_ok=False)
    fields = {k + "__" + m: v for k, row in values.items() for m, v in row.items()}
    with (args.out / "endpoints.npz").open("xb") as f:
        np.savez_compressed(f, **fields)
    report.update(
        rows=32256,
        diagnostics=diagnostics,
        source=file_digest(args.transfer / "summary.json"),
        endpoints=file_digest(args.out / "endpoints.npz"),
    )
    with (args.out / "analysis.json").open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=1)
    print("Summarized", len(values), "conditions")


if __name__ == "__main__":
    main()
