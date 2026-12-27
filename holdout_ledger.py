"""Record two-frame probes and independently verify every projected score."""

from __future__ import annotations
import hashlib
from temporal_support import pulse, audit_input, audit_prefix, PairedReadout, delivered
from library_experiment import register
from framewitness.restorer import render
from experiment import save as write_json
from tile_replay import audit
import time
import torch
import numpy as np


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def per_group(n):
    if type(n) is not int or not 0 <= n < 16:
        raise ValueError("Invalid panel index")
    return 190636 + 43 * n


def grains(x):
    """Exact signed 8x8 luminance sums in thousandths of an RGB level."""
    if (
        x.dtype != np.uint8
        or x.ndim != 5
        or x.shape[1] != 5
        or x.shape[-1] != 3
        or len(x) % 2
        or any(d % 8 for d in x.shape[2:4])
    ):
        raise ValueError("five-frame RGB8 pairs required")
    _, _, h, w, _ = x.shape
    d = x[::2, 1:3].astype(np.int32) - x[1::2, 1:3]
    return (
        (d @ np.array([299, 587, 114], np.int32))
        .reshape(len(d), 2, h // 8, 8, w // 8, 8)
        .sum((3, 5), dtype=np.int32)
    )


def readings(y, pair, lib, mode):
    obs = pair.score(y)
    if lib is not None:
        full = lib.score(y[:, 2])
        for f, r in enumerate(full["hypotheses"]):
            u = obs["hypotheses"][f]["scores"]
            if not abs(r["scores"]["direction"] - u["direction"]) < 1e-13:
                raise ArithmeticError("Center estimates disagree")
            u.update(r["scores"])
    return dict(
        change=audit_prefix(y, mode), observed=digest(y), values=[r["scores"] for r in obs["hypotheses"]]
    )


def byte_query(q):
    return (q * 255).round().byte().permute(0, 1, 3, 4, 2).contiguous().cpu().numpy()


def one(n, i, dev, group, directory, workers=4):
    """Render the raw candidates once. Use identical queries for every codec."""
    mode, metric, qps = "gap2", "direction", (0, 32, 38)
    if len(dev) != 8 or type(i) is not int or i not in range(4):
        raise ValueError("Expected eight clips and one of four owners")
    start = time.monotonic()
    seed = per_group(n)
    refs, bref, bservice = group
    q, t = pulse(dev, refs, seed, mode)
    audit_input(q, mode)
    if q.is_cuda:
        torch.cuda.synchronize(q.device)
    design_time = time.monotonic() - start
    a = bref.render(q)
    pair = PairedReadout(i, a)
    lib = register(i, a, compare=True)
    for f in (0, 1):
        if not np.array_equal(a[f"f{f}t{i}"], render(refs[f][0], q)):
            raise ArithmeticError("Shared and isolated renderers disagree")
    bnow = time.monotonic()
    raw = bservice.render(q)
    render_time = time.monotonic() - bnow
    for f in (0, 1):
        k = f"f{f}t{i}"
        if not np.array_equal(a[k], raw[k]):
            raise ArithmeticError("Raw owner copies disagree")
    name = f"g{n}_{mode}_{i}"
    keep = {f"r_{k}": grains(y) for k, y in a.items()}
    keep["q"] = byte_query(q)
    keep["carrier"] = t.cpu().numpy()
    receipts = {}
    for qp in qps:
        t0 = time.monotonic()
        v = delivered(raw, qp, workers)
        time_channel = time.monotonic() - t0
        outrow = {}
        if qp:
            local = delivered(a, qp, workers)
            alt = PairedReadout(i, local)
            for k, y in local.items():
                keep[f"m{qp}_{k}"] = grains(y)
                if k in v and not np.array_equal(y, v[k]):
                    raise ArithmeticError("Codec owner copies disagree")
        for k, y in v.items():
            obs = readings(y, pair, lib, mode)
            if qp:
                obs["matched"] = [
                    dict(
                        direction=r["scores"]["direction"],
                        paired=r["scores"]["paired"],
                        mae=-float(np.abs(local[f"f{f}t{i}"][:, 2].astype(np.int16) - y[:, 2]).mean()),
                    )
                    for f, r in enumerate(alt.score(y)["hypotheses"])
                ]
            outrow[k] = obs
            keep[f"c{qp}_{k}"] = grains(y)
        receipts[qp] = dict(scores=outrow, channel=time_channel, total=time.monotonic() - t0)
        del v
    trace = dict(
        group=n,
        mode=mode,
        owner=i,
        seed=seed,
        design_time=design_time,
        render_time=render_time,
        query=digest(keep["q"]),
        reference={k: digest(y) for k, y in a.items()},
        records=receipts,
        arrays={k: digest(y) for k, y in keep.items()},
    )
    audit(trace, keep, metric)
    if directory is not None:
        with (directory / (name + ".npz")).open("xb") as f:
            np.savez(f, **keep)
        trace["total"] = time.monotonic() - start
        write_json(directory / (name + ".json"), trace)
    return trace, keep
