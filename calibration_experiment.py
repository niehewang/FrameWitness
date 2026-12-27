"""Train 19 fresh calibration heads on each public triplet estimator.

    python -B calibration_experiment.py --clips clips --models fastdvdnet --fusion fusion --out calibration

Only metadata is read from the previous fusion run. Development videos
are checked for split consistency and discarded before training. There is
no performance filter, threshold fit, scoring step or reserved-model query.
All checkpoints and histories stay in the requested output directory.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiment import digest, save
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure
from fusion_experiment import STEPS, prepare, specification as development_spec, synthetic
from fusion_family import TrainConfig, _state_hash, load_checkpoint, train
from rank import _read, check_validation


COUNT, FIRST = 38, 29000


def specification(i):
    if type(i) is not int or i not in range(COUNT):
        raise ValueError("Unknown calibration head")
    config = TrainConfig(FIRST+i, STEPS, zero_last=True, record_every=20)
    return config, f"fusion-{config.seed}-{config.steps}.pt"


def previous(folder, fronts, videos, device):
    """Check disjoint identities using the prior training history alone."""
    folder = Path(folder)
    config, summary = (_read(folder / name) for name in ("configuration.json", "summary.json"))
    check_validation(config)
    public = [_state_hash(f.temp2) for f in fronts]
    original = [_state_hash(f.temp1) for f in fronts]
    if (config["videos"] != videos or config["n_train"] != 444 or config["device"] != device
            or config["fronts"] != original or config["public_fusion"] != public
            or len(set(original+public)) != 4):
        raise ValueError("Development configuration mismatch")
    if summary["decision"] != "development" or summary["training"] != 32 or summary["rows"] != 1728:
        raise ValueError("Expected a complete fusion experiment")
    records = _read(folder / "training.json")["records"]
    if set(records) != {str(i) for i in range(32)}:
        raise ValueError("Incomplete development roles")
    states, files = set(original+public), set()
    for j in range(32):
        index, cfg, filename = development_spec(j)
        rec = records[str(j)]
        history = rec["history"]
        if (rec["j"] != j or rec["index"] != index or rec["seed"] != cfg.seed
                or rec["name"] != filename or rec["front"] != index%2
                or len(history) != 1+int(j >= 28)):
            raise ValueError("Inconsistent prior model")
        entry = history[-1]
        start, end = entry["initial_fusion_hash"], entry["fusion_hash"]
        if (entry["config"] != asdict(cfg) or entry["front_hash"] != original[index%2]
                or entry["steps"] != cfg.steps or rec["checksum"] in files
                or not all(re.fullmatch("[a-f0-9]{64}", h) for h in (start, end, rec["checksum"]))):
            raise ValueError("Inconsistent prior training or digest")
        if j >= 28:
            if history[:1] != records[str(index)]["history"] or start != history[0]["fusion_hash"]:
                raise ValueError("Wrong prior continuation")
        elif start in states:
            raise ValueError("Reused initial state")
        states.add(start)
        if end in states:
            raise ValueError("Reused trained state")
        states.add(end)
        files.add(rec["checksum"])
    return states, files


def record_step(stage, **kw):
    if kw["iteration"] % 500 == 0:
        print(stage, kw, flush=True)


def fit(clips, fronts, directory, prior):
    """Train every seed, reload each checkpoint, and retain every sampled loss."""
    states, files = map(set, prior)
    records = []
    start = time.monotonic()
    for i in range(COUNT):
        cfg, name = specification(i)
        ref = fronts[i%2]
        model, _ = train(clips, ref, cfg, directory=directory, progress=record_step)
        path = directory / name
        checksum = digest(path)
        restored = load_checkpoint(ref, path, checksum)
        if len(model.history) != 1 or model.history != restored.history:
            raise ArithmeticError("Incorrect calibration history")
        entry = model.history[0]
        initial, final = entry["initial_fusion_hash"], _state_hash(restored.temp2)
        if (entry["front_hash"] != _state_hash(ref.temp1) or entry["fusion_hash"] != final
                or entry["config"] != asdict(cfg) or entry["steps"] != cfg.steps):
            raise ArithmeticError("Inconsistent restored calibration model")
        if initial == final or {initial, final} & states or checksum in files:
            raise ArithmeticError("Reused initial state, trained state or checkpoint")
        states.update((initial, final))
        files.add(checksum)
        records.append(dict(index=i, front=i%2, stratum_draw=i//2, filename=name,
                            sha256=checksum, record=entry))
        print("Trained calibration head", i+1, "of", COUNT, flush=True)
        del model, restored
    save(directory / "calibration.json", records)
    summary = dict(n=len(records), updates=STEPS*len(records), duration=time.monotonic()-start,
                   peak=torch.cuda.max_memory_allocated(clips.device) if clips.is_cuda else None,
                   by_front=[sum(row["front"] == f for row in records) for f in (0, 1)],
                   scores=0, records_sha256=digest(directory / "calibration.json"))
    save(directory / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Upstream FastDVDnet directory")
    parser.add_argument("--fusion", type=Path, required=True, help="Completed fusion training output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    if _read(args.fusion / "summary.json")["decision"] != "development":
        parser.error("The fusion run did not reach development")
    configure()
    clips, dev, videos = prepare(args.clips, args.device)
    del dev
    diagnostic = preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    checks = synthetic(fronts, args.device)
    prior = previous(args.fusion, fronts, videos, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "configuration.json", dict(
        videos=videos, n_train=len(clips), device=args.device, torch=torch.__version__, numpy=np.__version__,
        diagnostic=diagnostic, synthetic=checks, fronts=[_state_hash(f.temp1) for f in fronts],
        public_fusion=[_state_hash(f.temp2) for f in fronts], first_seed=FIRST, count=COUNT,
        training_sha256=digest(args.fusion / "training.json")))
    print(fit(clips, fronts, args.out, prior))


if __name__ == "__main__":
    main()
