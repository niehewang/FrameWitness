"""Train a controlled denoiser family or evaluate a known directory of checkpoints.

The registry contains two spatial models, sixteen independently initialized
temporal corrections, and four continued copies. Each temporal correction is
trained with the same frozen spatial model. Evaluation also connects every
correction to the second spatial model without retraining.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from inputs import load as read_inputs, training_indices
from framewitness.restorer import Local, Denoise, train
from framewitness.fastdvd_adapter import load_pair, build_cross
from comparisons import evaluate, evaluate_external, validation

CORPORA = ("DAVIS-test", "REDS4", "Set8", "UDM10", "Vid4")
EXPECTED = (22, 4, 7, 10, 4)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))


def read_data(path):
    return read_inputs(path.parent, path.name)


def fit(path, destination, device):
    x, rows = read_data(path / "DAVIS-train")
    ids = list(training_indices(rows))
    if len(ids) != 444 or len(set(rows[i]["video"] for i in ids)) != 74:
        raise ValueError("Incorrect training split")
    frames = torch.from_numpy(x[ids]).to(device).permute(0, 2, 3, 1, 4).contiguous()
    traces = {}

    def report(stage, **values):
        print(stage, values, flush=True)

    def learn(seed, n, base=None, init=None):
        model, history = train(frames, seed, n, base, report, destination, init)
        traces[str(seed)] = history
        return model

    base = learn(11001, 3000)
    learn(11002, 3000)
    temporal = [learn(seed, 2500, base) for seed in range(12001, 12017)]
    for idx in range(4):
        learn(13001 + idx, 500, base, temporal[idx])
    save(destination / "training.json", traces)
    save(destination / "digests.json", {p.name: digest(p) for p in destination.glob("*.pt")})


def assemble(folder, device):
    checksums = json.loads((folder / "digests.json").read_text(encoding="utf-8"))

    def load(seed, channels):
        src = folder / f"w{seed}.pt"
        if digest(src) != checksums[src.name]:
            raise ValueError(f"Unexpected weights for seed {seed}")
        net = Local(channels)
        net.load_state_dict(torch.load(src, weights_only=True, map_location="cpu"), strict=True)
        return net.to(device).eval().requires_grad_(False)

    bases = [load(k, 3) for k in (11001, 11002)]
    temporal = [load(k, 18) for k in (*range(12001, 12017), *range(13001, 13005))]
    networks = {f"b{j}t{i}": Denoise(base, t) for j, base in enumerate(bases)
                for i, t in enumerate(temporal)}
    networks.update({f"s{j}": Denoise(base) for j, base in enumerate(bases)})
    return networks


def external(folder, device):
    pair = dict(zip("AB", load_pair(folder, device)))
    return {p + q: build_cross(pair[p], pair[q]).requires_grad_(False)
            for p in pair for q in pair}


def tensor(a, device):
    return torch.from_numpy(a[:, :, 32:160, 32:160].copy()).to(
        device).permute(0, 1, 4, 2, 3).contiguous().float() / 255


def test_set(root, device):
    index = 0
    for name, n in zip(CORPORA, EXPECTED):
        clips, records = read_data(root / name)
        count = 0
        for first in range(0, len(records), 6):
            sequence = records[first]["video"]
            if name == "DAVIS-test" and first < 48:
                continue
            if name == "Set8" and sequence == "park_joy":
                continue
            batch = records[first:first + 6]
            if len(batch) != 6 or any(r["video"] != sequence for r in batch):
                raise ValueError("Unexpected window grouping")
            info = dict(dataset=name, video=sequence, first_index=first, seed=39143 + 101 * index)
            yield index, info, tensor(clips[first:first + 6], device)
            index += 1
            count += 1
        if count != n:
            raise ValueError(f"{name} has {count} eligible videos, expected {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["train", "validation", "benchmark", "cascade"])
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, help="Training output or official FastDVDnet directory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index", type=int, choices=range(47), metavar="0..46",
                    help="Evaluate one video without changing its assigned seed")
    args = ap.parse_args()
    if args.action != "train" and args.models is None:
        ap.error("Supply --models for evaluation")
    if args.index is not None and args.action not in ("benchmark", "cascade"):
        ap.error("--index is only available for per-video comparisons")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "train":
        fit(args.clips, args.out, args.device)
        return
    if args.action == "cascade":
        models = external(args.models, args.device)
        compare = evaluate_external
    else:
        models = assemble(args.models, args.device)
        compare = evaluate
    if args.action == "validation":
        a, rows = read_data(args.clips / "DAVIS-test")
        indices = [6 * i + 2 for i in range(8)]
        x = tensor(a[indices], args.device)
        result = validation(x, models)
        result["videos"] = [rows[i]["video"] for i in indices]
        save(args.out / "validation.json", result)
        return
    for idx, info, x in test_set(args.clips, args.device):
        if args.index is not None and args.index != idx:
            continue
        print(idx, info["dataset"], info["video"], flush=True)
        result = compare(x, info["seed"], models)
        save(args.out / f"video_{idx:03d}.json", {**info, **result})


if __name__ == "__main__":
    main()
