"""Compare two-frame interventions on three groups of eight development videos.

Use a complete independent fusion run and the five benchmark collections.
Only development heads are loaded. This experiment uses previously examined
content and model identities. The selection table is a development diagnostic.

    python -B support_experiment.py --clips clips --models fastdvdnet --fusion fusion --out support
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiment import CORPORA, EXPECTED, save
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure, render
from fusion_experiment import prepare, synthetic
from inputs import load
from library import READOUTS
from library_experiment import (FRONTS, NEGATIVES, QP, SELECTED, assemble, compare_scores,
                                register, retrieve)
from rank import _read, check_order
from temporal_support import (MODES, TEMPORAL, PairedReadout, audit_input, audit_prefix,
                              delivered, parity, pulse)


FULL = ("suffix", "twin", "refresh")
COST = {"suffix": 1, "joint2": 2, "twin": 4, "gap2": 10, "twinres": 20}


def metrics(mode):
    centers = READOUTS if mode in FULL else READOUTS[:9]
    return (*TEMPORAL, *(k for k in centers if k != "direction"))


def panels(directory, device):
    """Retain window 3 of each eligible source before constructing fixed groups."""
    groups, headers, seen = {}, [], set()
    for name, expected in zip(CORPORA, EXPECTED):
        x, rows = load(directory, name)
        hashes = {h for r in rows for h in r["hashes"]}
        if seen & hashes:
            raise ValueError("Repeated source frames across collections")
        seen.update(hashes)
        group = groups[name] = []
        for first in range(0, len(rows), 6):
            video = rows[first]["video"]
            if ((name == "DAVIS-test" and first < 48)
                    or (name == "Set8" and video == "park_joy")):
                continue
            headers.append(dict(dataset=name, video=video, first_index=first, seed=39143+101*len(headers)))
            crop = x[first+2, :, 32:160, 32:160].copy()
            frame = torch.from_numpy(crop).permute(0, 3, 1, 2).contiguous()
            group.append(([name, video, first+2], frame))
        if len(group) != expected:
            raise ValueError("Unexpected eligible video count")
        del x
    check_order(headers)
    selected = (groups["DAVIS-test"][:8], groups["REDS4"]+groups["Vid4"],
                groups["Set8"][:4]+groups["UDM10"][:4])
    return [([name for name, _ in group], torch.stack([v for _, v in group]).to(device).float()/255)
            for group in selected]


def one(panel, i, mode, group, dev, directory, workers=4):
    """Collect paired moments, baseline scores, counts and the actual RGB arrays."""
    seed = 92800+panel*41
    refs, local_bank, service_bank = group
    start = time.monotonic()
    q, _ = pulse(dev, refs, seed, mode)
    audit_input(q, mode)
    if q.is_cuda:
        torch.cuda.synchronize(q.device)
    elapsed = time.monotonic()-start
    local, raw = local_bank.render(q), service_bank.render(q)
    if tuple(raw) != tuple(f"{f}t{j}" for f in FRONTS for j in (i, 28+i, *NEGATIVES)):
        raise ValueError("Unexpected candidate partition")
    standard = register(i, local, compare=mode in FULL)
    pair = PairedReadout(i, local)
    for f in (0, 1):
        label = f"f{f}t{i}"
        if not np.array_equal(local[label], raw[label]):
            raise ArithmeticError("Independent owner copies disagree")
        if mode == "suffix" and not np.array_equal(local[label], render(refs[f][0], q)):
            raise ArithmeticError("Shared-front and independent rendering disagree")
    records, comparisons = {}, {}
    keep = {"q": (q*255).round().byte().permute(0, 1, 3, 4, 2).cpu().numpy()}
    keep.update({"r_"+k: y[:, 1:3] for k, y in local.items()})
    for qp in QP:
        scores = {}
        for k, y in delivered(raw, qp, workers).items():
            obs, center = pair.score(y), standard.score(y[:, 2])
            if abs(obs["scores"]["direction"]-center["scores"]["direction"]) >= 1e-13:
                raise ArithmeticError("Inconsistent center direction")
            obs["scores"].update(center["scores"])
            if tuple(obs["scores"]) != metrics(mode):
                raise ValueError("Incomplete readouts")
            obs["change"] = audit_prefix(y, mode)
            obs["other"] = [r["scores"] for r in center["hypotheses"]]
            scores[k] = obs
            keep[f"q{qp}_{k}"] = y[:, 1:3]
        records[qp] = scores
        comparisons[qp] = compare_scores(i, scores)
    stem = f"p{panel}_{mode}_{i}"
    with (directory / (stem+".npz")).open("xb") as stream:
        np.savez_compressed(stream, **keep)
    save(directory / (stem+".json"), dict(panel=panel, owner=i, mode=mode, seed=seed,
         reference=pair.record, records=records, register=elapsed, total=time.monotonic()-start))
    return comparisons


def summarize(rows):
    wins, first, margins = zip(*rows)
    return dict(win_rate=math.fsum(wins)/len(rows), top1=math.fsum(first)/len(rows),
                margin=math.fsum(margins)/len(rows), margins=margins, worst_margin=min(margins))


def aggregate(bank):
    """Give each of three video groups and each of four owners equal weight."""
    results = {}
    for qp in QP:
        by_mode = results[qp] = {}
        for mode in MODES:
            by_metric = by_mode[mode] = {}
            for metric in metrics(mode):
                by_kind = by_metric[metric] = {}
                for label, shift in (("exact", 0), ("tune", 28)):
                    by_front = by_kind[label] = {}
                    for front in FRONTS:
                        by_side = by_front[front] = {}
                        for side, neg in enumerate(FRONTS):
                            groups, combined = {}, []
                            for n in range(3):
                                rows = [bank[f"p{n}_{mode}_{i}"][qp][f"{front}t{i+shift}_b{side}"][metric]
                                        for i in range(4)]
                                groups[n] = dict(summarize(rows), owners=rows)
                                combined.extend(rows)
                            by_side[neg] = dict(summarize(combined), groups=groups)
    return results


def selection(results):
    """Keep the primary result distinct from the ten eligible design choices."""
    def stats(mode, metric):
        def values(qp, key, k=metric):
            items = [results[qp][mode][k][kind]["f1"][side][key]
                     for kind in ("exact", "tune") for side in FRONTS]
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in items):
                raise ValueError("Invalid rate")
            return items

        a, b, top = values(32, "win_rate"), values(38, "win_rate"), values(32, "top1")
        delta = .5*(sum(a[:2])-sum(values(32, "win_rate", "rgb")[:2]))
        passed = min(a[:2]) >= .85 and min(a[2:]) >= .75 and min(top[:2]) >= .60 and delta >= .05
        return dict(mode=mode, metric=metric, p32=a, p38=b, top=top, exact_delta=delta,
                    passed=passed, stress=min(b[:2]) >= .75,
                    order=(-min(a), -sum(b), -sum(top), COST.get(mode, 99), mode, metric))

    rows = sorted((stats(mode, k) for mode in MODES for k in metrics(mode)), key=lambda r: r["order"])
    eligible = [r for r in rows if r["mode"] in COST and r["metric"] in ("direction", "paired")]
    chosen = next((r for r in eligible if r["passed"] and r["stress"]), None)
    return dict(primary=stats("suffix", "direction"), advanced=chosen, tested=eligible, all=rows)


def evaluate(groups, heads, fronts, directory, workers=4):
    if tuple(heads) != SELECTED or len(groups) != 3:
        raise ValueError("Use three groups and only the ordered development heads")
    comparisons = {}
    for i in range(4):
        group = assemble(i, heads, fronts)
        for n, (_, x) in enumerate(groups):
            for mode in MODES:
                key = f"p{n}_{mode}_{i}"
                comparisons[key] = one(n, i, mode, group, x, directory, workers)
                print("Completed", key, flush=True)
        del group
    rows = sum(map(len, comparisons.values())) * 2*(len(NEGATIVES)+2)
    if rows != 5040:
        raise ValueError("Incomplete development comparison")
    results = aggregate(comparisons)
    save(directory / "summary.json", dict(rows=rows, modes=MODES, channels=QP, workers=workers,
         statistics=["win_rate", "top1", "margin"], results=results, selection=selection(results)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Upstream FastDVDnet directory")
    parser.add_argument("--fusion", type=Path, required=True, help="Completed fusion training output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4, help="Concurrent codec jobs")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    if _read(args.fusion / "summary.json")["decision"] != "development":
        parser.error("The fusion run did not reach development")
    configure()
    clips, dev, videos = prepare(args.clips, args.device)
    del clips, dev
    diagnostic = preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    checks = synthetic(fronts, args.device)
    parity(args.workers)
    groups = panels(args.clips, args.device)
    heads, history = retrieve(fronts, args.fusion, args.device)
    if history["videos"] != videos or _read(args.fusion / "configuration.json")["device"] != args.device:
        raise ValueError("Fusion development input or device mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "lineage.json", dict(history, panels=[g[0] for g in groups],
         diagnostic=diagnostic, synthetic=checks, parallel_parity=True, device=args.device))
    evaluate(groups, heads, fronts, args.out, args.workers)


if __name__ == "__main__":
    main()
