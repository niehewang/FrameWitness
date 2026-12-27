"""Evaluate a two-front reference library on eight DAVIS development windows.

Run from the distribution root. Use the local clips and verified upstream
assets described in README.md and THIRD_PARTY.md. The fusion directory
must contain a completed run of fusion_experiment.py. An early utility
stop has no development bank. Use the same models and computation device.

    python -B library_experiment.py --clips clips --models fastdvdnet --fusion fusion --out library_results

Each owner has a native front f0 and a replacement f1. The library scores
the entire observation set against both hypotheses and returns their
maximum separately for each of 15 readouts. Only the subsequent ranking
uses front or candidate labels. No reserved head is loaded. No network
access is needed. Keep the resulting local query and frame archives under
the applicable dataset and model terms.

In summary.json, index results by channel, query mode, metric, exact or
tune, positive front and negative front. The owner list gives pairwise win
fraction, fractional first place and margin over the strongest negative.
The four owners share the same eight videos and negative heads.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiment import digest, save
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure, render
from fusion_experiment import channels, prefix, prepare, restore, synthetic
from fusion_family import _state_hash, swap_front
from fusion_render import Bank
from library import Library, READOUTS, design, recognition
from rank import _read, check_validation


MODES = ("far", "profile", "refresh", "random", "both", "suffix", "joint", "difference", "power")
LAST_ONLY = ("far", "power", "joint", "difference", "profile", "random")
QP = (0, 32, 38)
SEED = 91921
NEGATIVES = tuple(range(8, 16))
SELECTED = (*range(16), 28, 29, 30, 31)
FRONTS = ("f0", "f1")


def retrieve(fronts, folder, device):
    """Verify the training configuration before loading the 20 development heads."""
    folder = Path(folder)
    config = _read(folder / "configuration.json")
    check_validation(config)
    if (config["fronts"] != [_state_hash(f.temp1) for f in fronts]
            or config["public_fusion"] != [_state_hash(f.temp2) for f in fronts]):
        raise ValueError("Expected the original upstream front and fusion order")
    if config["n_train"] != 444 or config["query_seed"] != SEED or config["quality_seed"] != 90763:
        raise ValueError("Incorrect fusion training configuration")
    heads = restore(folder, fronts, SELECTED, device)
    if tuple(heads) != SELECTED:
        raise ValueError("Incorrect development roles")
    states = {j: _state_hash(v.temp2) for j, v in heads.items()}
    if len(set(states.values())) != len(SELECTED):
        raise ValueError("Duplicate fusion state")
    return heads, dict(selected=SELECTED, digests=states, fronts=config["fronts"],
                       videos=config["videos"], training_sha256=digest(folder / "training.json"))


def assemble(i, heads, fronts, negatives=NEGATIVES):
    """Build disjoint local reference and candidate objects in front-major order."""
    negatives = tuple(negatives)
    if (type(i) is not int or i not in range(4) or len(fronts) != 2 or not negatives
            or any(type(j) is not int or j not in range(8, 28) for j in negatives)
            or len(set(negatives)) != len(negatives)):
        raise ValueError("Invalid partition")
    refs, services = {}, {}
    for f in range(2):
        front = fronts[(i+f)%2]
        for j in (i, 4, 5, 6, 7):
            refs[f"f{f}t{j}"] = swap_front(heads[j], front)
        for j in (i, 28+i, *negatives):
            services[f"f{f}t{j}"] = swap_front(heads[j], front)
    bank = [[refs[f"f{f}t{j}"] for j in (i, 4, 5, 6, 7)] for f in range(2)]
    return bank, Bank(refs, {k: k[1] for k in refs}), Bank(services, {k: k[1] for k in services})


def register(i, raw, compare=True):
    """Register local raw centers for both hypotheses using identical queries."""
    return Library([raw[f"f{f}t{i}"][:, 2] for f in range(2)],
                   [[raw[f"f{f}t{j}"][:, 2] for j in (4, 5, 6, 7)] for f in range(2)], compare)


def compare_scores(i, scores, negatives=NEGATIVES):
    """Apply the evaluation labels to whole-query scores, after both hypotheses."""
    compare = {}
    for j in (i, 28+i):
        for front in range(2):
            pos = f"f{front}t{j}"
            for side in range(2):
                ids = [f"f{side}t{m}" for m in negatives]
                compare[pos+f"_b{side}"] = recognition(scores, pos, ids)
    return compare


def panel(i, mode, data, group, seed, directory):
    """Evaluate one registered development design and preserve all observations."""
    if mode not in MODES or type(i) is not int or i not in range(4):
        raise ValueError("Unknown design or owner")
    refs, reference_bank, service_bank = group
    start = time.monotonic()
    q, _, trace = design(data, refs, seed, mode)
    if data.is_cuda:
        torch.cuda.synchronize(data.device)
    designed = time.monotonic()-start
    local = reference_bank.render(q)
    reg = register(i, local)
    raw = service_bank.render(q)
    expected = tuple(f"{front}t{j}" for front in FRONTS for j in (i, 28+i, *NEGATIVES))
    if tuple(raw) != expected:
        raise ValueError("Incorrect development model order")
    for f in range(2):
        key = f"f{f}t{i}"
        if not np.array_equal(local[key], raw[key]):
            raise ArithmeticError("Inconsistent independent owner copies")
        if mode == "power" and not np.array_equal(local[key], render(refs[f][0], q)):
            raise ArithmeticError("Single-model and shared-front rendering differ")
    if mode in LAST_ONLY and (not torch.equal(q[::2, :4], q[1::2, :4])
                              or any(prefix(y) for y in local.values())):
        raise ArithmeticError("Mismatched last-frame probe")
    records = {}
    keep = {"q": (q*255).round().byte().permute(0, 1, 3, 4, 2).cpu().numpy()}
    keep.update({"r_"+k: v[:, 2] for k, v in local.items()})
    for qp, outputs in channels(raw, QP):
        scores = {}
        for k, y in outputs.items():
            obs = reg.score(y[:, 2])
            if tuple(obs["scores"]) != READOUTS:
                raise ValueError("Incomplete readouts")
            obs["early"] = prefix(y)
            if mode in LAST_ONLY and obs["early"]:
                raise ArithmeticError("Mismatched delivered prefix")
            scores[k] = obs
            keep[f"q{qp}_{k}"] = y[:, 2]
        records[qp] = dict(scores=scores, compare=compare_scores(i, scores))
    stem = f"{mode}_{i}"
    with (directory / (stem+".npz")).open("xb") as stream:
        np.savez_compressed(stream, **keep)
    save(directory / (stem+".json"), dict(owner=i, mode=mode, seed=seed, reference=reg.record,
         trace=trace, records=records, register=designed, total=time.monotonic()-start))
    return {qp: block["compare"] for qp, block in records.items()}


def aggregate(panels):
    """Equal-weight owner summaries with both sides of the transfer explicit."""
    results = {}
    for qp in QP:
        by_mode = results[qp] = {}
        for mode in MODES:
            by_metric = by_mode[mode] = {}
            for metric in READOUTS:
                by_kind = by_metric[metric] = {}
                for label, shift in (("exact", 0), ("tune", 28)):
                    by_positive = by_kind[label] = {}
                    for pos in FRONTS:
                        by_negative = by_positive[pos] = {}
                        for side, neg in enumerate(FRONTS):
                            rows = [panels[f"{mode}_{i}"][qp][f"{pos}t{i+shift}_b{side}"][metric]
                                    for i in range(4)]
                            pair, first, margins = zip(*rows)
                            by_negative[neg] = dict(owners=rows, win_rate=math.fsum(pair)/4,
                                                     top1=math.fsum(first)/4, margin=math.fsum(margins)/4,
                                                     margins=list(margins))
    return results


def evaluate(dev, heads, fronts, directory):
    if tuple(heads) != SELECTED:
        raise ValueError("Use only the ordered development models")
    panels = {}
    for i in range(4):
        group = assemble(i, heads, fronts)
        for mode in MODES:
            key = f"{mode}_{i}"
            panels[key] = panel(i, mode, dev, group, SEED, directory)
            print("Completed", key, flush=True)
        del group
    total = sum(len(v) for v in panels.values()) * len(FRONTS) * (len(NEGATIVES)+2)
    if total != 2160:
        raise ValueError("Incomplete library evaluation")
    save(directory / "summary.json", dict(modes=MODES, channels=QP, seed=SEED, rows=total,
         statistics=["win_rate", "top1", "margin"], results=aggregate(panels)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Upstream FastDVDnet directory")
    parser.add_argument("--fusion", type=Path, required=True, help="Completed fusion training output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    if _read(args.fusion / "summary.json")["decision"] != "development":
        parser.error("The fusion run did not reach development")
    configure()
    clips, dev, videos = prepare(args.clips, args.device)
    del clips
    diagnostic = preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    checks = synthetic(fronts, args.device)
    heads, lineage = retrieve(fronts, args.fusion, args.device)
    if videos != lineage["videos"]:
        raise ValueError("Validation order differs from training")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "lineage.json", dict(lineage, diagnostic=diagnostic, synthetic=checks))
    evaluate(dev, heads, fronts, args.out)


if __name__ == "__main__":
    main()
