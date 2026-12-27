"""Evaluate the fixed gap2 probe and center-direction readout on KoNViD.

    python -B holdout_experiment.py --clips clips --models fastdvdnet --fusion fusion --calibration calibration --out holdout

Every video supplies its third five-frame window to one of sixteen groups.
Each group uses eight query pairs per candidate. The source collections,
trained models and calibration checkpoints must be prepared locally.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time
import torch
import numpy as np

from calibration_experiment import previous, specification
from experiment import digest, save
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure
from fusion_experiment import prepare, synthetic, restore
from fusion_family import swap_front, load_checkpoint, _state_hash
from fusion_render import Bank
from inputs import load, CONTRACTS
from holdout_ledger import one
from rank import _read, _unique, _number
from temporal_support import parity

TRAINED = (*range(8), *range(16, 32))
NEG = tuple(range(16, 28))
CAL = tuple(range(100, 138))
KINDEX = "ad9625ed755b9c3bec5391aa45d26c2a0a9bc20e2491c37855aacc86a5d84069"
MODE, METRIC = "gap2", "direction"
QPS = (0, 32, 38)


def groups(rows):
    """Third precomputed window from each source, sorted by public deterministic seed."""
    if len(rows) != 128 * 6:
        raise ValueError("expected six windows for each of 128 available videos")
    seen, chosen = set(), []
    for start in range(0, len(rows), 6):
        pack = rows[start : start + 6]
        vid = pack[0]["video"]
        if not isinstance(vid, str) or not vid.isascii() or not vid.isdecimal() or vid in seen:
            raise ValueError("invalid or repeated video ID")
        if any(x["video"] != vid for x in pack) or len({x["start"] for x in pack}) != 6:
            raise ValueError("inconsistent six-window source")
        seen.add(vid)
        chosen.append((sha256(("video-panel-v1/" + vid).encode("ascii")).hexdigest(), start + 2))
    take = [i for _, i in sorted(chosen)]
    return [take[i : i + 8] for i in range(0, 128, 8)]


def content(directory):
    x, rows = load(directory, "KoNViD-128")
    panels = groups(rows)
    if sha256(json.dumps(panels).encode()).hexdigest() != KINDEX:
        raise ValueError("Unexpected video grouping")
    return [
        (g, torch.from_numpy(x[g, :, 32:160, 32:160]).permute(0, 1, 4, 2, 3).contiguous()) for g in panels
    ]


def bank(fronts, fusion, calibration, videos, device):
    """Validate all histories. Development negatives are excluded before loading."""
    fusion, calibration = Path(fusion), Path(calibration)
    states, files = previous(fusion, fronts, videos, device)
    settings = _read(calibration / "configuration.json")
    summary = _read(calibration / "summary.json")
    if (
        settings["training_sha256"] != digest(fusion / "training.json")
        or settings["videos"] != videos
        or settings["device"] != device
        or settings["fronts"] != [_state_hash(m.temp1) for m in fronts]
        or settings["public_fusion"] != [_state_hash(m.temp2) for m in fronts]
        or settings["count"] != 38
        or settings["first_seed"] != 29000
        or settings["n_train"] != 444
        or summary["n"] != 38
        or summary["updates"] != sum(specification(j)[0].steps for j in range(len(CAL)))
        or summary["scores"] != 0
        or summary["by_front"] != [19, 19]
    ):
        raise ValueError("Mismatched calibration bank")
    path = calibration / "calibration.json"
    if path.is_symlink() or not path.is_file() or digest(path) != summary["records_sha256"]:
        raise ValueError("Invalid calibration records")
    rows = json.loads(
        path.read_bytes(),
        object_pairs_hook=_unique,
        parse_constant=_number,
        parse_float=lambda v: _number(float(v)),
    )
    if not isinstance(rows, list) or len(rows) != len(CAL):
        raise ValueError("Incomplete calibration set")
    heads = restore(fusion, fronts, TRAINED, device)
    for j, item in enumerate(rows):
        cfg, name = specification(j)
        path = calibration / name
        if (
            item["filename"] != name
            or type(item["index"]) is not int
            or item["index"] != j
            or type(item["stratum_draw"]) is not int
            or item["stratum_draw"] != j // 2
            or type(item["front"]) is not int
            or item["front"] != j % 2
            or path.is_symlink()
            or not path.is_file()
            or item["sha256"] in files
        ):
            raise ValueError("Invalid calibration identity")
        m = load_checkpoint(fronts[j % 2], path, item["sha256"])
        entry = item["record"]
        start, end = entry["initial_fusion_hash"], entry["fusion_hash"]
        if (
            m.history != (entry,)
            or entry["front_hash"] != settings["fronts"][j % 2]
            or entry["config"] != asdict(cfg)
            or entry["steps"] != cfg.steps
            or m.origin_seed != cfg.seed
            or not m.zero_last
            or _state_hash(m.temp2) != end
            or start == end
            or {start, end} & states
        ):
            raise ValueError("Invalid calibration history or duplicate fusion")
        states.update((start, end))
        files.add(item["sha256"])
        heads[100 + j] = m.to(device).eval().requires_grad_(False)
    digests = {j: _state_hash(m.temp2) for j, m in heads.items()}
    if tuple(heads) != TRAINED + CAL or len(set(digests.values())) != len(heads):
        raise ValueError("Wrong bank composition")
    return heads, digests


def copies(i, heads, fronts):
    """Use isolated service copies and keep both banks in front-major order."""
    if type(i) is not int or i not in range(4) or set(TRAINED + CAL) != heads.keys():
        raise ValueError("invalid partition")
    ids = (i, 28 + i, *NEG) + CAL
    a, b = {}, {}
    for f in (0, 1):
        origin = fronts[(i + f) % 2]
        for j in (i, 4, 5, 6, 7):
            a[f"f{f}t{j}"] = swap_front(heads[j], origin)
        for j in ids:
            b[f"f{f}t{j}"] = swap_front(heads[j], origin)
    refs = [[a[f"f{f}t{j}"] for j in (i, 4, 5, 6, 7)] for f in (0, 1)]
    return refs, Bank(a, {k: k[1] for k in a}), Bank(b, {k: k[1] for k in b})


def evaluate(panels, heads, fronts, out, device, workers):
    if len(panels) != 16 or tuple(heads) != TRAINED + CAL:
        raise ValueError("Missing panels or model identities")
    start = time.monotonic()
    rows = 0
    manifest = {"lineage.json": digest(out / "lineage.json")}
    for i in range(4):
        group = copies(i, heads, fronts)
        for n, (_, x) in enumerate(panels):
            trace, arrays = one(n, i, x.to(device).float() / 255, group, out, workers)
            expected = [f"f{f}t{j}" for f in (0, 1) for j in (i, 28 + i, *NEG, *CAL)]
            if tuple(trace["records"]) != QPS or any(
                list(v["scores"]) != expected for v in trace["records"].values()
            ):
                raise ValueError("Candidate order mismatch")
            rows += sum(len(t["scores"]) for t in trace["records"].values())
            for suffix in ("json", "npz"):
                filename = f"g{n}_{MODE}_{i}.{suffix}"
                manifest[filename] = digest(out / filename)
            del trace, arrays
            print("Completed", i, n, rows, flush=True)
        del group
    if rows != 19968:
        raise ValueError("Incomplete evaluation")
    save(
        out / "summary.json",
        dict(
            mode=MODE,
            metric=METRIC,
            rows=rows,
            channels=QPS,
            duration=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            files=manifest,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Upstream FastDVDnet directory")
    parser.add_argument("--fusion", type=Path, required=True, help="Completed fusion training")
    parser.add_argument("--calibration", type=Path, required=True, help="Completed calibration training")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    configure()
    clips, dev, videos = prepare(args.clips, args.device)
    del clips, dev
    diagnostic = preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    checks = synthetic(fronts, args.device)
    parity(args.workers)
    panels = content(args.clips)
    heads, digests = bank(fronts, args.fusion, args.calibration, videos, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "lineage.json",
        dict(
            training=digest(args.fusion / "training.json"),
            calibration=digest(args.calibration / "calibration.json"),
            selected=list(heads),
            digests=digests,
            panels=[p for p, _ in panels],
            index=KINDEX,
            rows_sha256=CONTRACTS["KoNViD-128"].rows,
            parallel_parity=True,
            diagnostic=diagnostic,
            synthetic=checks,
            device=args.device,
            workers=args.workers,
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    evaluate(panels, heads, fronts, args.out, args.device, args.workers)


if __name__ == "__main__":
    main()
