"""One cohort outcome per video panel, protected module and independent null.

Positive and negative front arguments are relative to the owner. Zero is the
native front and 1 its alternative. Do not pool installations as new weights.
"""

from __future__ import annotations
import numpy as np
from crossed_uncertainty import crossed_interval
from rank import _read
from tile_replay import audit
from pathlib import Path
import hashlib
import json
import argparse


def matrix(scores, valid=None):
    """scores[panel,owner,relative_front,head] with head order exact, continued,
    12 reserved (16..27), optionally 38 calibration (29000..29037).
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.shape not in ((16, 4, 2, 14), (16, 4, 2, 52)) or not np.isfinite(s).all():
        raise ValueError("invalid scores")
    v = np.ones_like(s, dtype=bool) if valid is None else np.asarray(valid)
    if v.shape != s.shape or v.dtype != np.bool_:
        raise ValueError("invalid observable flags")
    data = {}
    if s.shape[-1] == 52:
        # The maximum is taken over four counts. Relabel relative to physical
        # installation in each owner's row before storing stratum diagnostics.
        c = s[:, :, :, 14:].reshape(16, 4, 2, 19, 2).copy()
        c[:, 1::2] = c[:, 1::2, ::-1].copy()
        c = c.transpose(0, 1, 3, 4, 2)
        thresholds = c.max(axis=(2, 3, 4))
        test = s[:, :, :, :14]
        # [panel,owner,deployed,case,draw,train,installation]
        ge = (c[:, :, None, None] >= test[..., None, None, None]).sum(axis=-3)
        p = np.where(v[:, :, :, :14], (1 + ge.max(axis=(-2, -1))) / 20, 1.0)
        flags = p <= 0.05
        if not np.array_equal(flags, (test > thresholds[:, :, None, None]) & v[:, :, :, :14]):
            raise ValueError("inconsistent rank decision")
        data.update(
            threshold=thresholds,
            p=p,
            alert=flags,
            counts=ge,
            valid=v[:, :, :, :14],
            null_valid=v[:, :, :, 14:],
        )
    data["scores"] = s
    return data


def episode(data, positive=0, installation=1, opponents=0):
    if positive not in (0, 1) or installation not in (0, 1) or opponents not in (0, 1):
        raise ValueError("invalid episode")
    s = data["scores"]
    a = s[:, :, installation, positive]
    b = s[:, :, opponents, 2:14]
    ties = a[..., None] == b
    wins = (a[..., None] > b) + 0.5 * ties
    top = (a >= b.max(-1)) / (1 + ties.sum(-1))
    row = dict(win=wins, tie=ties.astype(float), top=top, gap=a - b.max(-1), mean=a)
    if "alert" in data:
        f = data["alert"]
        v = data["valid"]
        row.update(
            tpr=f[:, :, installation, positive].astype(float),
            fpr=f[:, :, opponents, 2:14].astype(float),
            coverage=v[:, :, installation, positive].astype(float),
            ncoverage=v[:, :, opponents, 2:14].astype(float),
        )
    return row


def stats(z):
    out = {key: float(v.mean()) for key, v in z.items()}
    out["by_owner"] = [{k: float(v[:, i].mean()) for k, v in z.items()} for i in range(4)]
    if "fpr" in z:
        out["by_negative"] = z["fpr"].mean((0, 1)).tolist()
    return out


def summary(data):
    table = {}
    for t in (0, 1):
        for f in (0, 1):
            for b in (0, 1):
                table[f"{t}{f}{b}"] = stats(episode(data, t, f, b))
    return table


def score_row(row, geometry, metric, front):
    if metric not in ("paired", "direction") or front not in (0, 1):
        raise ValueError("readout")
    v = row["values"]
    ctl = row["replay"]
    if len(v) != 2 or set(v[0]) != set(v[1]) or len(ctl) != 2:
        raise ValueError("references")
    h = 0 if metric == "paired" else 1
    y = np.asarray(row["y2"], float)
    w = np.array([m["w2"] for m in geometry], float)
    dot = np.array([m["wy"] for m in ctl], float)
    if (
        y.shape != (8, 2)
        or w.shape != (2, 8, 2)
        or dot.shape != w.shape
        or np.any(w < 0)
        or np.any(y < 0)
    ):
        raise ValueError("moments")
    values = {k: (max(t[k] for t in v), True) for k in v[0] if k != "center_l1"}
    for k in ("1", "2", "raw", "subtract"):
        values["ctrl_" + k] = (max(t["controls"][k] for t in ctl), True)
    if "matched" in row:
        for k in (metric, "mae"):
            values["codec_" + k] = (max(t[k] for t in row["matched"]), True)
    for n in (1, 2, 4, 8):
        norm = np.sqrt(w[:, :n, h:].sum((1, 2)) * y[:n, h:].sum())
        u = dot[:, :n, h:].sum((1, 2))
        z = np.divide(u, norm, out=np.zeros_like(u), where=norm > 0)
        if np.max(np.abs(z)) > 1.0000001:
            raise ValueError("direction")
        if n < 8:
            values["calls" + str(2 * n)] = (float(z.max()), bool((norm > 0).any()))
        else:
            if not np.allclose(z, [r[metric] for r in v], atol=2e-8, rtol=0):
                raise ValueError("prefix audit")
            values["native"] = (v[0][metric], bool(norm[0] > 0))
            values["oracle"] = (v[front][metric], bool(norm[front] > 0))
            values[metric] = (values[metric][0], bool((norm > 0).any()))
    return values


def file_digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_panel(path, n, i, side=128):
    """Recompute the reference projections and both observed temporal phases."""
    stem = f"g{n}_gap2_{i}"
    trace = _read(path / (stem + ".json"))
    if (trace["owner"] != i or trace["group"] != n or trace["mode"] != "gap2"
            or trace["seed"] != 190636 + 43*n or set(trace["records"]) != {"0", "32", "38"}):
        raise ValueError("Wrong probe identity")
    refs = [f"f{f}t{t}" for f in (0, 1) for t in (i, 4, 5, 6, 7)]
    services = [f"f{f}t{t}" for f in (0, 1) for t in (i, 28+i, *range(16, 28), *range(100, 138))]
    if list(trace["reference"]) != refs:
        raise ValueError("Wrong reference order")
    needed = {f"{p}_{k}" for p in ("r", "m32", "m38") for k in refs}
    for qp, block in trace["records"].items():
        if list(block["scores"]) != services:
            raise ValueError("Wrong candidate order")
        for k, row in block["scores"].items():
            if len(row["change"]) != 5 or row["change"][0] or ("matched" in row) != (qp != "0"):
                raise ValueError("Wrong prefix or matched condition")
            needed.add(f"c{qp}_{k}")
    with np.load(path / (stem + ".npz"), allow_pickle=False) as data:
        if set(data.files) != needed | {"q", "carrier"} or len(data.files) != len(needed)+2:
            raise ValueError("Incomplete arrays")
        arrays = {k: data[k] for k in data.files}
    q, carrier = arrays["q"], arrays["carrier"]
    if (q.shape != (16, 5, side, side, 3) or q.dtype != np.uint8
            or hashlib.sha256(q.tobytes()).hexdigest() != trace["query"]):
        raise ValueError("Invalid query bytes")
    diff = q[::2].astype(np.int16)-q[1::2]
    if diff[:, :3].any() or np.abs(diff).max() > 40 or (diff % 2).any():
        raise ValueError("Unexpected query support, amplitude or midpoint")
    if carrier.shape != (8, 3, side, side) or carrier.dtype != np.float32:
        raise ValueError("Unexpected carrier layout")
    signs = np.sign(carrier[:, :1, ::8, ::8])
    target = signs.repeat(8, axis=2).repeat(8, axis=3)*np.array([.299, .587, .114], np.float32)[None,:,None,None]
    if (not np.all(np.abs(signs) == 1) or signs.sum((1, 2, 3)).any()
            or not np.array_equal(target, carrier)):
        raise ValueError("Invalid carrier")
    if any(arrays[k].shape != (8, 2, side//8, side//8) for k in needed):
        raise ValueError("Unexpected tile dimensions")
    for qp in ("0", "32", "38"):
        prefix = "r" if qp == "0" else "m"+qp
        for f in (0, 1):
            label = f"f{f}t{i}"
            if not np.array_equal(arrays[f"{prefix}_{label}"], arrays[f"c{qp}_{label}"]):
                raise ValueError("Owner tile alignment mismatch")
    return audit(trace, arrays, "direction")


def extract(path, mode, metric):
    scores = {}
    states = {}
    perf = []
    for n in range(16):
        for i in range(4):
            trace = verified_panel(path, n, i)
            if trace["owner"] != i or trace["group"] != n or trace["mode"] != mode:
                raise ValueError("identity")
            perf.append([trace[k] for k in ("design_time", "render_time", "total")])
            for channel in ("0", "32", "38"):
                block = trace["records"][channel]["scores"]
                for f in (0, 1):
                    for j, t in enumerate((i, i + 28, *range(16, 28), *range(100, 138))):
                        entry = block[f"f{f}t{t}"]
                        for k, (s, v) in score_row(entry, trace["geometry"], metric, f).items():
                            label = channel + "_" + k
                            if label not in scores:
                                scores[label] = np.full((16, 4, 2, 52), np.nan)
                                states[label] = np.zeros((16, 4, 2, 52), bool)
                            scores[label][n, i, f, j] = s
                            states[label][n, i, f, j] = v
    return {k: matrix(x, states[k]) for k, x in scores.items()}, np.asarray(perf)


def decision(tables, metric):
    main = tables["32_" + metric]
    stress = tables["38_" + metric]
    rgb = tables["32_rgb"]

    def vals(d, p, m):
        return [d[p + f][m] for f in "01"]

    diff = (sum(vals(main, "01", "win")) - sum(vals(rgb, "01", "win"))) / 2
    tests = dict(
        exact=min(vals(main, "01", "win")) >= 0.85,
        tune=min(vals(main, "11", "win")) >= 0.75,
        top=min(vals(main, "01", "top")) >= 0.6,
        delta=diff >= 0.05,
        stress=min(vals(stress, "01", "win")) >= 0.75,
    )
    operate = dict(tpr=main["010"]["tpr"] >= 0.6, fpr=max(vals(main, "01", "fpr")) <= 0.05)
    return dict(
        tests=tests,
        gain=diff,
        ranking=all(tests.values()),
        operating_tests=operate,
        operating=all(operate.values()),
    )


def intervals(blobs, metric):
    report = {}
    for q in ("0", "32", "38"):
        key = q + "_" + metric
        for t in (0, 1):
            for b in (0, 1):
                stem = f"{q}_{t}1{b}"
                m = episode(blobs[key], t, 1, b)
                report[stem] = {k: crossed_interval(m[k])["primary"] for k in ("win", "fpr", "tpr")}
                if q == "32":
                    report[stem]["paired_win"] = {}
                    for comp in [
                        "rgb",
                        "ctrl_raw",
                        "native",
                        "modeldiff",
                        "sac",
                        "nfard",
                        "mae",
                        "cosine",
                        "ctrl_subtract",
                        "exclusive",
                        "ctrl_1",
                        "ctrl_2",
                    ]:
                        z = episode(blobs[q + "_" + comp], t, 1, b)
                        report[stem]["paired_win"][comp] = crossed_interval(m["win"], z["win"])[
                            "difference"
                        ]
    return report


def analyze(path, out):
    """Validate the fixed collection, replay scores and compute conditional summaries."""
    if out.exists() or out.is_symlink():
        raise ValueError("Use a new output directory")
    meta = _read(path/"summary.json")
    if (meta["mode"], meta["metric"], meta["rows"], meta["channels"]) != (
            "gap2", "direction", 19968, [0, 32, 38]):
        raise ValueError("Expected the complete fixed experiment")
    expected = {f"g{n}_gap2_{i}.{e}" for n in range(16) for i in range(4) for e in ("npz", "json")}
    expected.add("lineage.json")
    if set(meta["files"]) != expected:
        raise ValueError("Incomplete holdout file list")
    for name in sorted(expected):
        if file_digest(path/name) != meta["files"][name]:
            raise ValueError("Changed holdout file " + name)
    lineage = _read(path/"lineage.json")
    selected = [*range(8), *range(16, 32), *range(100, 138)]
    panel_hash = hashlib.sha256(json.dumps(lineage["panels"]).encode()).hexdigest()
    if (lineage["selected"] != selected or list(lineage["digests"]) != list(map(str, selected))
            or len(set(lineage["digests"].values())) != len(selected)
            or panel_hash != "ad9625ed755b9c3bec5391aa45d26c2a0a9bc20e2491c37855aacc86a5d84069"
            or lineage["index"] != panel_hash or lineage["parallel_parity"] is not True):
        raise ValueError("Unexpected video groups or model identities")
    data, times = extract(path, "gap2", "direction")
    tables = {k: summary(v) for k, v in data.items()}
    report = dict(mode="gap2", metric="direction", rows=meta["rows"], tables=tables,
                  criteria=decision(tables, "direction"), intervals=intervals(data, "direction"),
                  seconds=times.tolist(), source_digest=file_digest(path/"summary.json"))
    arrays = {key+"__"+field: x for key, row in data.items() for field, x in row.items()
              if field in ("scores", "valid", "alert", "p", "threshold")}
    out.mkdir(parents=True, exist_ok=False)
    with (out/"endpoints.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    report["numeric_digest"] = file_digest(out/"endpoints.npz")
    with (out/"analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=1)
    return report["criteria"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay the fixed holdout and summarize model-level ranks.")
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(analyze(args.holdout, args.out))


if __name__ == "__main__":
    main()
