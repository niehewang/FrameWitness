"""Probe weight interventions under the original registration and query budget.

Use the same environment and checkpoints as the completed holdout experiment.
The four changes start from each original fusion independently. All comparisons
reuse the frozen owner and control models, including the original probe seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from calibration_experiment import previous
from experiment import digest, save
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure, render
from fusion_experiment import prepare, restore, synthetic
from fusion_family import _state_hash, quality, swap_front
from fusion_render import Bank
from fusion_transforms import prune, quantize
from holdout_experiment import KINDEX, NEG, TRAINED, MODE, METRIC, QPS, content
from holdout_ledger import byte_query, digest as array_digest, grains, per_group, readings
from rank import _read
from temporal_support import PairedReadout, audit_input, delivered, parity, pulse
from tile_replay import audit
from transform_results import VERSIONS, check_registration, collection, subjects


OPERATIONS = {"p10": (prune, .1), "p30": (prune, .3),
              "q8": (quantize, 8), "q4": (quantize, 4)}


def altered(heads):
    """Generate isolated interventions for the four owners and twelve negatives."""
    if tuple(heads) != TRAINED or tuple(OPERATIONS) != VERSIONS:
        raise ValueError("Unexpected training partition or intervention order")
    models, diagnostics = {}, {}
    seen = {_state_hash(m.temp2) for m in heads.values()}
    if len(seen) != len(heads):
        raise ValueError("Repeated training identities")
    for j in (*range(4), *NEG):
        source = heads[j]
        original = _state_hash(source.temp2)
        front = _state_hash(source.temp1)
        for key, (operation, amount) in OPERATIONS.items():
            m, record = operation(source, amount)
            if (_state_hash(m.temp1) != front or _state_hash(source.temp1) != front
                    or _state_hash(source.temp2) != original):
                raise ValueError("Changed protected stage or ancestor")
            result = _state_hash(m.temp2)
            if result in seen:
                raise ValueError("Unchanged or repeated transformed state")
            seen.add(result)
            diagnostics[f"{key}_{j}"] = dict(ancestor=original, front=front, result=result, report=record)
            models[key, j] = m
    return models, diagnostics


def group(i, heads, versions, fronts):
    """Keep the two local hypotheses and deployment copies physically separate."""
    if type(i) is not int or i not in range(4) or len(fronts) != 2:
        raise ValueError("Expected one owner and two fronts")
    if tuple(heads) != TRAINED or set(versions) != {(k, j) for j in (*range(4), *NEG) for k in VERSIONS}:
        raise ValueError("Incomplete original or transformed bank")
    local, services = {}, {}
    for f in (0, 1):
        front = fronts[(i+f) % 2]
        for j in (i, 4, 5, 6, 7):
            local[f"f{f}t{j}"] = swap_front(heads[j], front)
        for key in VERSIONS:
            for j in (i, *NEG):
                services[f"f{f}_{key}_{j}"] = swap_front(versions[key, j], front)
    refs = [[local[f"f{f}t{j}"] for j in (i, 4, 5, 6, 7)] for f in (0, 1)]
    return refs, Bank(local, {k: k[1] for k in local}), Bank(services, {k: k[1] for k in services})


def utility(heads, versions, fronts, panels, device):
    """Per-window PSNR on a separate, shared noise draw, indexed by physical front."""
    raw = {("original", j): heads[j] for j in (*range(4), *NEG, *range(28, 32))}
    values = {}
    for (key, j), model in {**raw, **versions}.items():
        for f, front in enumerate(fronts):
            net = swap_front(model, front)
            record = []
            for n, (_, x) in enumerate(panels):
                result = quality(net, x.to(device).float()/255, 314591+n)
                record.append({k: result[k] for k in ("input", "front", "fusion")})
            values[f"{key}_{j}_{f}"] = record
    return values


def measure(n, i, dev, models, original, directory=None, workers=4):
    """Evaluate the four variants without codec-matched references or extra probes."""
    if len(dev) != 8:
        raise ValueError("Expected eight source clips")
    start = time.monotonic()
    refs, registration, service = models
    seed = per_group(n)
    q, carrier = pulse(dev, refs, seed, MODE)
    audit_input(q, MODE)
    if q.is_cuda:
        torch.cuda.synchronize(q.device)
    design = time.monotonic()-start
    local = registration.render(q)
    pair = PairedReadout(i, local)
    for f in (0, 1):
        if not np.array_equal(local[f"f{f}t{i}"], render(refs[f][0], q)):
            raise ArithmeticError("Shared and isolated renderers disagree")
    keep = {f"r_{k}": grains(y) for k, y in local.items()}
    keep.update(q=byte_query(q), carrier=carrier.cpu().numpy())
    reference = {k: array_digest(y) for k, y in local.items()}
    if reference != original["reference"] or array_digest(keep["q"]) != original["query"]:
        raise ValueError("Different probe or reference responses")
    before = time.monotonic()
    raw = service.render(q)
    elapsed = time.monotonic()-before
    if list(raw) != subjects(i):
        raise ValueError("Wrong transformed candidate order")
    records = {}
    for qp in QPS:
        before = time.monotonic()
        batch = delivered(raw, qp, workers)
        channel = time.monotonic()-before
        if list(batch) != list(raw):
            raise ValueError("Delivery order changed")
        scores = {}
        for key, y in batch.items():
            scores[key] = readings(y, pair, None, MODE)
            keep[f"c{qp}_{key}"] = grains(y)
        records[qp] = dict(scores=scores, channel=channel, total=time.monotonic()-before)
        del batch
    trace = dict(group=n, mode=MODE, owner=i, seed=seed, design_time=design, render_time=elapsed,
                 query=array_digest(keep["q"]), reference=reference, records=records,
                 arrays={k: array_digest(x) for k, x in keep.items()})
    audit(trace, keep, METRIC)
    check_registration(trace, original, n, i)
    if directory is not None:
        stem = f"g{n}_{MODE}_{i}"
        with (directory/(stem+".npz")).open("xb") as stream:
            np.savez(stream, **keep)
        trace["total"] = time.monotonic()-start
        save(directory/(stem+".json"), trace)
    return trace, keep


def evaluate(panels, heads, fronts, holdout, out, device, workers, lineage):
    start = time.monotonic()
    old, files = collection(holdout)
    hashes = {str(j): _state_hash(heads[j].temp2) for j in TRAINED}
    if (len(panels) != 16 or [g for g, _ in panels] != old["panels"] or old["index"] != KINDEX
            or old["training"] != lineage["training"] or old["device"] != device
            or any(old["digests"][k] != h for k, h in hashes.items())):
        raise ValueError("Holdout and model histories do not correspond")
    versions, diagnostics = altered(heads)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"lineage.json", dict(lineage, selected=list(heads), digests=hashes, panels=old["panels"],
                                  prior=digest(holdout/"summary.json"), index=KINDEX,
                                  fronts=[_state_hash(m.temp1) for m in fronts],
                                  device=device, workers=workers, parallel_parity=True))
    save(out/"transform.json", diagnostics)
    save(out/"utility.json", utility(heads, versions, fronts, panels, device))
    manifest = {k: digest(out/k) for k in ("lineage.json", "transform.json", "utility.json")}
    rows = 0
    for i in range(4):
        models = group(i, heads, versions, fronts)
        for n, (_, x) in enumerate(panels):
            stem = f"g{n}_{MODE}_{i}"
            path = holdout/(stem+".json")
            if digest(path) != files[path.name]:
                raise ValueError("Original panel changed")
            trace, arrays = measure(n, i, x.to(device).float()/255, models, _read(path), out, workers)
            rows += sum(len(record["scores"]) for record in trace["records"].values())
            for ext in (".json", ".npz"):
                manifest[stem+ext] = digest(out/(stem+ext))
            del trace, arrays
            print("Completed", i, n, rows, flush=True)
        del models
    if rows != 19968:
        raise ValueError("Incomplete experiment")
    save(out/"summary.json", dict(mode=MODE, metric=METRIC, rows=rows, channels=QPS, versions=VERSIONS,
                                  duration=time.monotonic()-start, files=manifest,
                                  peak=torch.cuda.max_memory_allocated() if device == "cuda" else None))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clips", "models", "fusion", "holdout", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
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
    previous(args.fusion, fronts, videos, args.device)
    heads = restore(args.fusion, fronts, TRAINED, args.device)
    lineage = dict(training=digest(args.fusion/"training.json"), diagnostic=diagnostic,
                   synthetic=checks, torch=torch.__version__, numpy=np.__version__)
    evaluate(panels, heads, fronts, args.holdout, args.out, args.device, args.workers, lineage)


if __name__ == "__main__":
    main()
