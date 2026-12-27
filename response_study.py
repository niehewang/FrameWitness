"""Recompute the seven differential readouts on the eight validation videos.

Use the controlled inference environment described in README.md. Supply
prepared DAVIS-train and DAVIS-test clips. Run from the distribution root
with a new output directory for each command. Reuse existing training and
validation outputs by skipping the corresponding commands.

    python -B experiment.py train --clips clips --out models
    python -B experiment.py validation --clips clips --models models --out validation
    python -B response_study.py --clips clips --models models --validation validation --out responses

The validation file contains scalar measurements. This program regenerates
the center frames locally, checks the RGB moments and original cosines, and
computes all seven readouts on the same signed frame differences. Use the
same device, model files, inputs, numerical libraries and codec across runs.
The default device is CUDA. No data or parameters are downloaded.

evidence.json contains one vector of eight scores per readout and model.
Index summary.json by results, probe, channel, readout and condition.
For example, results/far/32/robust/exact_0 compares a transferred original
correction to independent corrections on spatial model 0. continued_1 uses
its continued copy and independent corrections on spatial model 1. Each
owner row reports pairwise win fraction, fractional first place and margin
over the highest negative. The macro vector averages the four owner rows.
These are development comparisons on shared videos and models.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import rank
from local_response import READOUTS, readouts


MODES = ("far", "both", "random", "refresh", "suffix")
CHANNELS = (0, 32, 38)
SEED = 19001


def difference(frames):
    """Subtract interleaved positive and negative center RGB frames safely."""
    frames = np.asarray(frames)
    if frames.shape != (16, 128, 128, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected sixteen 128-by-128 RGB centers in uint8")
    return frames[::2].astype(np.int16) - frames[1::2].astype(np.int16)


def measure(reference, candidate, baseline):
    """Check each regenerated RGB contrast against the validation file."""
    scores = readouts(reference, candidate)
    expected = rank._vector(baseline["score"], 8, bounded=True)
    if not np.allclose(scores["plain"], expected, rtol=0, atol=1e-12):
        raise ValueError("Regenerated RGB similarity differs from validation")
    ref2, test2, dot = rank._moments(baseline, 8)
    for x, y, old in ((reference, reference, ref2), (candidate, candidate, test2),
                      (reference, candidate, dot)):
        products = np.multiply(x, y, dtype=np.int64).sum(axis=(1, 2, 3))
        if not np.array_equal(products, old):
            raise ValueError("Regenerated integer RGB moments differ from validation")
    return {k: v.tolist() for k, v in scores.items()}


def regenerate(clips, models, baseline):
    """Render once per owner and design. Use one codec invocation per model."""
    from comparisons import candidates, check_controls, deliver
    from framewitness.restorer import make_pairs

    evidence = {}
    for mode in MODES:
        for i in range(4):
            name, owner = f"{mode}_{i}", f"b0t{i}"
            query, _ = make_pairs(clips, models[owner], mode, SEED)
            slots = candidates(i)
            panel = evidence[name] = {}
            for qp, raw, served in deliver(models, slots, query, CHANNELS, validation_protocol=True):
                check_controls(served, qp, mode)
                reference = difference(raw[owner][:, 2])
                saved = baseline["standard"][name][str(qp)]
                scores = panel[str(qp)] = {}
                for key in slots:
                    try:
                        scores[key] = measure(reference, difference(served[key][:, 2]), saved[key])
                    except ValueError as exc:
                        raise ValueError(f"{name}, channel {qp}, model {key}: {exc}") from exc
            print("Completed", name, flush=True)
    return evidence


def summarize(evidence):
    """Average windows before ranking, then average owners with equal weight."""
    rank._keys(evidence, (f"{m}_{i}" for m in MODES for i in range(4)))
    results = {}
    count = 0
    for mode in MODES:
        panels = [evidence[f"{mode}_{i}"] for i in range(4)]
        for panel in panels:
            rank._keys(panel, map(str, CHANNELS))
        by_channel = results[mode] = {}
        for channel in map(str, CHANNELS):
            means = []
            for i, panel in enumerate(panels):
                slots = panel[channel]
                rank._keys(slots, rank._slots(i))
                averages = {}
                for key, row in slots.items():
                    rank._keys(row, READOUTS)
                    averages[key] = {k: float(np.mean(rank._vector(row[k], 8, bounded=True),
                                                        dtype=np.float64)) for k in READOUTS}
                    count += 1
                means.append(averages)
            methods = by_channel[channel] = {}
            for metric in READOUTS:
                conditions = methods[metric] = {}
                for tag, offset in (("exact", 0), ("continued", 16)):
                    for base in (0, 1):
                        owners = []
                        for i, bank in enumerate(means):
                            pos = bank[f"b1t{offset+i}"][metric]
                            neg = [bank[f"b{base}t{j}"][metric] for j in range(8, 16)]
                            comp = rank.match(pos, neg)
                            owners.append([comp[k] for k in ("pair", "top1", "margin")])
                        conditions[f"{tag}_{base}"] = dict(
                            owner=owners, macro=np.mean(owners, axis=0).tolist())
    return dict(rows=count, results=results, videos=list(rank.VALIDATION_VIDEOS),
                statistic_order=["pair", "top1", "margin"], query_seed=SEED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the two JSON outputs")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    validation = rank._read(args.validation / "validation.json")
    rank.check_validation(validation)
    rank.check_measurements(validation, validation=True)

    from experiment import assemble, read_data, save, tensor
    from framewitness.restorer import configure

    configure()
    clips, rows = read_data(args.clips / "DAVIS-test")
    indices = [6*i+2 for i in range(8)]
    rank.check_validation({"videos": [rows[i]["video"] for i in indices]})
    x = tensor(clips[indices], args.device)
    models = assemble(args.models, args.device)
    evidence = regenerate(x, models, validation)
    summary = summarize(evidence)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "evidence.json", evidence)
    save(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
