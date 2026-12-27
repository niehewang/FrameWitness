"""Measure video content transfer at QP 32 and five matched controls on KoNViD.

Each panel uses two enrollment hypotheses, fourteen heads per installation,
and eight pairs of five-frame queries per service. The same four enrolled
owners and twelve independent heads appear on each corpus.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from calibration_experiment import previous
from experiment import digest as file_digest, save
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure, make_pairs
from fusion_experiment import prepare, restore, synthetic
from fusion_family import _state_hash, swap_front
from fusion_render import Bank
from holdout_experiment import KINDEX, NEG, TRAINED, MODE, QPS, content
from holdout_ledger import per_group, digest, grains, byte_query
from holdout_results import verified_panel
from profile_response import Registration, readout
from support_ablation import MODES, probes, audit_prefix as check_control
from temporal_support import pulse, audit_input, audit_prefix, delivered, parity
from transform_results import collection


PANELS = {
    "ucf": "51ea8322e2990e753c1b31dd1fbe698ed0fc9e27dfa9b5ca4cdb03869ab98633",
    "live": "f33495fd6e184f79e375318a7f0cb0b577f5b15e00bbfba4b41b01d9cfb67b59",
    "reds": "c5caf2c64c78292c1ed088f8cc47e6f14475cfafef208701840e677fc22fe142",
}


def panels(folder):
    """Bind video selection, group order, decoding and cropping to the RGB arrays."""
    result = {}
    for code, signature in PANELS.items():
        path = folder / (code + ".npy")
        if path.is_symlink() or not path.is_file() or file_digest(path) != signature:
            raise ValueError("Prepared clips differ for " + code)
        x = np.load(path, allow_pickle=False)
        if x.shape != (128, 5, 128, 128, 3) or x.dtype != np.uint8:
            raise ValueError("Expected 128 five-frame RGB8 clips")
        result[code] = torch.from_numpy(x).permute(0, 1, 4, 2, 3).contiguous().split(8)
    return result


def copies(i, heads, fronts):
    """Isolate the reference and service models and preserve the front-major order."""
    if i not in range(4) or tuple(heads) != TRAINED or len(fronts) != 2:
        raise ValueError("Wrong owner or fusion bank")
    local, services = {}, {}
    for f in (0, 1):
        origin = fronts[(i + f) % 2]
        for j in (i, 4, 5, 6, 7):
            local[f"f{f}t{j}"] = swap_front(heads[j], origin)
        for j in (i, 28 + i, *NEG):
            services[f"f{f}t{j}"] = swap_front(heads[j], origin)
    refs = [[local[f"f{f}t{j}"] for j in (i, 4, 5, 6, 7)] for f in (0, 1)]
    return refs, Bank(local, {k: k[1] for k in local}), Bank(services, {k: k[1] for k in services})


def full_resolution(i, registered, service):
    """Preserve integer sufficient statistics for a separate exploratory comparison."""
    from library import Library

    def counts(batch):
        pair = batch[::2, 2].astype(np.int32) - batch[1::2, 2]
        return (pair @ np.array([299, 587, 114], np.int32)).astype(np.float64).reshape(8, -1)

    order = [f"f{h}t{j}" for h in (0, 1) for j in (i, 4, 5, 6, 7)]
    ref = np.stack([counts(registered[k]) for k in order]).reshape(2, 5, 8, -1).transpose(0, 2, 1, 3)
    a2 = ref @ ref.swapaxes(-2, -1)
    y = np.stack([counts(v) for v in service.values()])
    cross = np.einsum("nwd,hwkd->nhwk", y, ref)
    y2 = (y * y).sum(-1)

    # At 128x128 the absolute inner products stay below 2**53.
    def integral(x):
        if (np.abs(x) > 128 * 128 * 255000**2).any() or (x != np.rint(x)).any():
            raise ValueError("moments")
        return x.astype(np.int64).tolist()

    lib = Library(
        [registered[f"f{h}t{i}"][:, 2] for h in (0, 1)],
        [[registered[f"f{h}t{j}"][:, 2] for j in (4, 5, 6, 7)] for h in (0, 1)],
        compare=False,
    )
    rows = [lib.score(v[:, 2])["hypotheses"] for v in service.values()]
    results = {name: [[p["scores"][name] for p in row] for row in rows] for name in ("exclusive", "luma")}
    return dict(gram=integral(a2), cross=integral(cross), y2=integral(y2), **results)


def observe(x, i, n, mode, model, channels, workers, example=None):
    refs, local, candidates = model
    seed = per_group(n)
    if mode == "gap2":
        q, w = pulse(x, refs, seed, mode)
        audit_input(q, mode)
        check = audit_prefix
    else:
        q, w = probes(x, refs, seed, mode)
        check = check_control
    u = byte_query(q)
    anchor, _ = make_pairs(x, None, "refresh", seed)
    anchors = byte_query(anchor)[::2]
    if mode == "oneside":
        aligned = np.array_equal(u[1::2], anchors)
    elif mode == "refresh":
        aligned = np.array_equal(u[::2], anchors)
    else:
        aligned = np.array_equal(u[::2].astype(np.int16) + u[1::2], 2 * anchors.astype(np.int16))
    if not aligned:
        raise ValueError("Probe center changed")
    diff = u[::2].astype(np.float64) - u[1::2]
    stats = dict(
        rms=np.sqrt((diff**2).mean((0, 2, 3, 4))).tolist(), linf=np.abs(diff).max((0, 2, 3, 4)).tolist()
    )
    a = local.render(q)
    readers = []
    for f in (0, 1):
        readers.append(Registration(a[f"f{f}t{i}"][:, 2], [a[f"f{f}t{j}"][:, 2] for j in (4, 5, 6, 7)]))
    raw = candidates.render(q)
    if any(not np.array_equal(raw[k], a[k]) for k in (f"f{f}t{i}" for f in (0, 1))):
        raise ValueError("installation mismatch")
    labels = list(raw)
    regnames = list(a)
    reg = np.stack([grains(a[k])[:, 1] for k in regnames])
    calls = []
    dirs = []
    checks = []
    bytehash = []
    secondary = {}
    for qp in channels:
        z = delivered(raw, qp, workers)
        if list(z) != labels:
            raise ValueError("order")
        checks.append([check(y, mode) for y in z.values()])
        if mode == "gap2" and qp == 32:
            secondary["pixel"] = full_resolution(i, a, z)
        if mode == "gap2" and i == 0 and n == 0 and qp == 32 and example is not None:
            subset = {k: z[k] for k in ("f0t0", "f0t16", "f1t0", "f1t28", "f1t16")}
            with example.open("xb") as stream:
                np.savez_compressed(stream, q=u, **subset)
        calls.append(np.stack([grains(y)[:, 1] for y in z.values()]))
        dirs.append(
            [[readout(r.record(), r.moments(y[:, 2]))["direction"] for r in readers] for y in z.values()]
        )
        bytehash.append([digest(y) for y in z.values()])
        del z
    return (
        dict(
            owner=i,
            n=n,
            seed=seed,
            mode=mode,
            q=digest(u),
            w=digest(w.cpu().numpy()),
            anchor=digest(anchors),
            channels=list(channels),
            amplitude=stats,
            candidates=labels,
            references=regnames,
            query_shape=list(u.shape),
            checks=checks,
            output=bytehash,
            scores=dirs,
            registration=[digest(a[k]) for k in regnames],
            **secondary,
        ),
        reg,
        np.stack(calls),
    )


def matching_baseline(holdout):
    """Check query midpoints and save the two KoNViD readouts used in matched contrasts."""
    anchors = {}
    base = {f"{q}_{m}": np.full((16, 4, 2, 14), np.nan) for q in QPS for m in ("direction", "tile")}
    for i in range(4):
        for n in range(16):
            row = verified_panel(holdout, n, i)
            with np.load(holdout / f"g{n}_gap2_{i}.npz", allow_pickle=False) as values:
                q = values["q"].astype(np.int16)
                s = q[::2] + q[1::2]
                if np.any(s % 2):
                    raise ValueError("Nonintegral holdout midpoint")
                anchors[i, n] = digest((s // 2).astype(np.uint8)), digest(values["carrier"])
            for qp, channel in row["records"].items():
                for f in (0, 1):
                    for j, head in enumerate((i, i + 28, *NEG)):
                        pair = channel["scores"][f"f{f}t{head}"]["values"]
                        for m in ("direction", "tile"):
                            base[f"{qp}_{m}"][n, i, f, j] = max(v[m] for v in pair)
    if any(not np.isfinite(x).all() for x in base.values()):
        raise ValueError("Incomplete baseline")
    return base, anchors


def evaluate(primary, extra, heads, fronts, holdout, out, device, workers, training, example):
    start = time.monotonic()
    old, _ = collection(holdout)
    hashes = {str(j): _state_hash(heads[j].temp2) for j in TRAINED}
    if (
        list(extra) != list(PANELS)
        or len(primary) != 16
        or [g for g, _ in primary] != old["panels"]
        or old["index"] != KINDEX
        or old["training"] != training
        or old["device"] != device
        or any(old["digests"][k] != h for k, h in hashes.items())
    ):
        raise ValueError("Different panel or model history")
    base, anchors = matching_baseline(holdout)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "baseline.npz").open("xb") as f:
        np.savez_compressed(f, **base)
    save(
        out / "lineage.json",
        dict(
            training=training,
            digests=hashes,
            panels=PANELS,
            index=KINDEX,
            prior=file_digest(holdout / "summary.json"),
            device=device,
            workers=workers,
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    files = {name: file_digest(out / name) for name in ("lineage.json", "baseline.npz")}
    jobs = [(k, MODE, x, (32,)) for k, x in extra.items()]
    jobs.extend(("konvid", m, [x for _, x in primary], QPS) for m in MODES)
    count = 0
    for i in range(4):
        model = copies(i, heads, fronts)
        for k, m, vol, qp in jobs:
            records = []
            templates = []
            arrays = []
            stem = f"{k}_{m}_{i}"
            for n, x in enumerate(vol):
                path = out / "illustrations.npz" if example and k == "reds" else None
                meta, ref, data = observe(x.to(device).float() / 255, i, n, m, model, qp, workers, path)
                if k == "konvid" and (meta["anchor"], meta["w"]) != anchors[i, n]:
                    raise ValueError("Mismatched carrier or anchor")
                count += len(meta["candidates"]) * len(qp)
                records.append(meta)
                templates.append(ref)
                arrays.append(data)
            if len(records) != 16:
                raise ValueError("Incomplete corpus")
            save(out / (stem + ".json"), records)
            with (out / (stem + ".npz")).open("xb") as f:
                np.savez_compressed(f, templates=np.stack(templates), responses=np.stack(arrays))
            for ext in (".npz", ".json"):
                files[stem + ext] = file_digest(out / (stem + ext))
            print("Completed", k, m, i, count, flush=True)
        del model
    if count != 32256:
        raise ValueError("Unexpected number of observations")
    if example:
        files["illustrations.npz"] = file_digest(out / "illustrations.npz")
    save(
        out / "summary.json",
        dict(
            rows=count,
            files=files,
            duration=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clips", "models", "fusion", "holdout", "panels", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--example", action="store_true", help="Keep a local REDS visualization sample")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    configure()
    extra = panels(args.panels)
    clips, dev, videos = prepare(args.clips, args.device)
    del clips, dev
    preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    synthetic(fronts, args.device)
    parity(args.workers)
    primary = content(args.clips)
    previous(args.fusion, fronts, videos, args.device)
    heads = restore(args.fusion, fronts, TRAINED, args.device)
    evaluate(
        primary,
        extra,
        heads,
        fronts,
        args.holdout,
        args.out,
        args.device,
        args.workers,
        file_digest(args.fusion / "training.json"),
        args.example,
    )


if __name__ == "__main__":
    main()
