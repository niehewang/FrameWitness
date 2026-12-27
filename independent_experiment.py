"""Generate, register and evaluate the independent video query protocols.

    python -B independent_experiment.py --clips clips --models fastdvdnet --fusion fusion --calibration calibration --out independent

Three owner-independent query collections share service evaluations.
Three targeted designs use the native owner, including one optional
development rule. Service scores never influence probe selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
import numpy as np
from temporal_support import delivered, parity
from holdout_experiment import copies, TRAINED, CAL, NEG, bank, content, KINDEX
from holdout_ledger import digest
from fusion_family import swap_front
from fusion_render import Bank
from independent_queries import SHARED, SPECIFIC, fit_dev, create, finalize
from experiment import save as write_json, digest as file_digest
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure
from fusion_experiment import prepare, synthetic
from inputs import CONTRACTS

QPS = (0, 32, 38)
OWNERS = tuple(range(4))


def shared_bank(heads, fronts):
    """Use physical A,B addresses until each reader receives its native front first."""
    if len(fronts) != 2 or set(heads) != set(TRAINED + CAL):
        raise ValueError("Unexpected model partition")
    ref = {}
    service = {}
    for f, orig in enumerate(fronts):
        for j in range(8):
            ref[f"f{f}t{j}"] = swap_front(heads[j], orig)
        for j in (*OWNERS, *range(28, 32), *NEG, *CAL):
            service[f"f{f}t{j}"] = swap_front(heads[j], orig)
    return Bank(ref, {k: k[1] for k in ref}), Bank(service, {k: k[1] for k in service})


def dispatch(n, name, x, reg, svc, owner_id=None, owner=None, rule=None, *, directory=None, workers=4):
    tic = time.monotonic()
    if name in SPECIFIC:
        if type(owner_id) is not int or owner_id not in OWNERS or owner is None:
            raise ValueError("owner needed")
        targets = (owner_id,)
    elif name in SHARED and owner_id is None and owner is None:
        targets = OWNERS
    else:
        raise ValueError("invalid query dependence")
    q, record = create(name, n, x, owner, rule)
    if q.is_cuda:
        torch.cuda.synchronize(q.device)
    design = time.monotonic() - tic
    key = f"g{n}_{name}_" + ("all" if owner_id is None else str(owner_id))

    def actual(i, f, t):
        return f"f{((i+f)%2 if owner_id is None else f)}t{t}"

    def labels(i):
        return (i, 28 + i, *NEG, *CAL)

    def local(i):
        return [[a[actual(i, f, t)] for t in (i, 4, 5, 6, 7)] for f in range(2)]

    a = reg.render(q)
    expected = {f"f{f}t{j}" for f in (0, 1) for j in (*targets, 4, 5, 6, 7)}
    if a.keys() != expected:
        raise ValueError("Registration roles changed")
    readers = {i: finalize(record, local(i)) for i in targets}
    start = time.monotonic()
    raw = svc.render(q)
    expected = {f"f{f}t{j}" for f in (0, 1) for j in (*targets, *(i + 28 for i in targets), *NEG, *CAL)}
    if raw.keys() != expected:
        raise ValueError("Service partition changed")
    elapsed = time.monotonic() - start
    for i in targets:
        for f in range(2):
            k = actual(i, f, i)
            if not np.array_equal(a[k], raw[k]):
                raise ValueError("owner self agreement")
    records = {}
    for qp in QPS:
        start = time.monotonic()
        v = delivered(raw, qp, workers)
        seconds = time.monotonic() - start
        scores = {}
        for i in targets:
            scores[i] = {f"f{f}t{t}": readers[i](v[actual(i, f, t)]) for f in range(2) for t in labels(i)}
        records[qp] = dict(
            scores=scores,
            hashes={k: digest(y) for k, y in v.items()},
            channel=seconds,
            total=time.monotonic() - start,
        )
        del v
    trace = dict(
        group=n,
        name=name,
        owners=targets,
        query=record,
        reference={k: digest(y) for k, y in a.items()},
        design_time=design,
        render_time=elapsed,
        records=records,
        total=time.monotonic() - tic,
    )
    if directory is not None:
        codes = (q * 255).round().byte().cpu().numpy()
        with (directory / (key + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, q=codes)
        write_json(directory / (key + ".json"), trace)
    return trace


def evaluate(panels, heads, fronts, dev, directory, workers=4):
    """Freeze the optional rule before any evaluation probes and retain every observation."""
    start = time.monotonic()
    if tuple(heads) != TRAINED + CAL or len(panels) != 16 or len(dev) != 8:
        raise ValueError("Unexpected model or video partition")
    rule, diag = fit_dev(dev, heads)
    write_json(directory / "development_rule.json", diag)
    specific = tuple(m for m in SPECIFIC if m != "adjusted" or rule is not None)
    files = {name: file_digest(directory / name) for name in ("development_rule.json", "lineage.json")}
    rows = 0

    def account(trace):
        nonlocal rows
        rows += sum(len(table) for cond in trace["records"].values() for table in cond["scores"].values())
        label = "all" if len(trace["owners"]) == 4 else str(trace["owners"][0])
        stem = f"g{trace['group']}_{trace['name']}_{label}"
        for ext in (".json", ".npz"):
            files[stem + ext] = file_digest(directory / (stem + ext))
        print("Completed", stem, rows, flush=True)

    a, b = shared_bank(heads, fronts)
    for n, (_, x) in enumerate(panels):
        for name in SHARED:
            account(
                dispatch(
                    n, name, x.to(dev.device).float() / 255, a, b, directory=directory, workers=workers
                )
            )
    del a, b
    for i in OWNERS:
        refs, a, b = copies(i, heads, fronts)
        for n, (_, x) in enumerate(panels):
            for name in specific:
                account(
                    dispatch(
                        n,
                        name,
                        x.to(dev.device).float() / 255,
                        a,
                        b,
                        i,
                        refs[0][0],
                        rule,
                        directory=directory,
                        workers=workers,
                    )
                )
        del refs, a, b
    if rows != 19968 * (len(SHARED) + len(specific)):
        raise ValueError("Incomplete comparison")
    write_json(
        directory / "summary.json",
        dict(
            shared=SHARED,
            specific=specific,
            rows=rows,
            channels=QPS,
            duration=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(dev.device) if dev.is_cuda else None,
            files=files,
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
    del clips
    diagnostic = preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    checks = synthetic(fronts, args.device)
    parity(args.workers)
    heads, digests = bank(fronts, args.fusion, args.calibration, videos, args.device)
    panels = content(args.clips)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "lineage.json",
        dict(
            training=file_digest(args.fusion / "training.json"),
            calibration=file_digest(args.calibration / "calibration.json"),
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
    evaluate(panels, heads, fronts, dev, args.out, args.workers)


if __name__ == "__main__":
    main()
