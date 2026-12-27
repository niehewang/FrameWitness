"""Train independent temporal fusion heads and evaluate transfers on DAVIS.

Use the model environment from README.md and local DAVIS-train and DAVIS-test
bundles from inputs. Provide the verified upstream FastDVDnet files described
in THIRD_PARTY.md. Inspect the upstream model definition before running the
loader. This command uses no network access. Choose a new output directory.

    python -B fusion_experiment.py --clips clips --models fastdvdnet --out fusion

The default device is CUDA. CPU checks use a different random stream. Use
FFmpeg with libx264 and FFprobe. Front A is the ordinary-noise checkpoint.
Front B is the clipped-noise checkpoint. All fusion heads are initialized
independently of the upstream second stages. Each fresh head trains on front
j modulo two. The first two heads stop the run if both mean native PSNR
gains over their center triplet estimates are below 0.05 dB. In that case
summary.json records low_utility and there are no recognition results.

On a complete run, training.json holds histories and per-window quality.
Indices 0 through 3 identify owners, 4 through 7 registration controls,
8 through 15 development negatives, and 16 through 27 reserved negatives.
Indices 28 through 31 continue the owners with a new optimizer. Reserved
heads receive neither quality measurements nor development queries.

The 24 probe and owner panels save local query and center arrays in NPZ
files and window measurements in JSON files. Keep these derived inputs
and checkpoints under the original data and model terms. The distribution
does not include them. For each panel, delivery 0 denotes raw RGB and
32 and 38 select closed five-frame H.264 groups without B frames.

In rankings.json, select channel, probe, metric, exact or continued,
then source or other. Both positives use the exchanged front. The last
key selects the front of the eight independent negatives. A source front
matches the owner, while an other front matches the transferred candidate.
The macro statistics average four owner results after pooling eight windows.
Pairwise wins split ties equally, top1 splits credit among co-leaders, and
margin subtracts the largest negative score. The gain metric uses the raw
reference. The matched_gain diagnostic also encodes the reference. Gains
are ratios of summed moments and can exceed one. Inspect the observable
flag and per-window power alongside neutral zero scores.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from experiment import digest, save, tensor
from framewitness.delivery import encode
from framewitness.fastdvd_adapter import load_pair, preflight
from framewitness.restorer import configure, make_pairs, render
from fusion_family import (TrainConfig, _state_hash, fresh, load_checkpoint, quality,
                           swap_front, train)
from fusion_render import Bank
from inputs import load, training_indices
from local_response import READOUTS, readouts
from profile_response import Registration, make_profile, readout
from rank import _read, check_validation, match


STEPS = 3500
EXTRA = 400
FIT_SEED = 17230
EXTRA_SEED = 18330
QUERY_SEED = 91921
QUALITY_SEED = 90763
QUERIES = ("far", "refresh", "random", "both", "profile", "subtract")
CHANNELS = (0, 32, 38)
RESERVED = range(16, 28)
CONTROLS = tuple(f"source{j}" for j in range(4, 8))


def prepare(directory, device):
    train_clips, rows = load(directory, "DAVIS-train")
    idx = list(training_indices(rows))
    if len(idx) != 444 or len({rows[k]["video"] for k in idx}) != 74:
        raise ValueError("Unexpected training split")
    x = torch.from_numpy(train_clips[idx]).to(device).permute(0, 2, 3, 1, 4).contiguous()
    del train_clips
    clips, test = load(directory, "DAVIS-test")
    selected = [6*i+2 for i in range(8)]
    videos = [test[k]["video"] for k in selected]
    check_validation(dict(videos=videos))
    if ({item["video"] for item in rows} & {item["video"] for item in test}
            or {h for item in rows for h in item["hashes"]} &
               {h for item in test for h in item["hashes"]}):
        raise ValueError("Training and validation sources overlap")
    return x, tensor(clips[selected], device), videos


def prefix(y):
    return int((y[::2, :2] != y[1::2, :2]).sum())


def delta(y):
    return y[::2, 2].astype(np.int16) - y[1::2, 2].astype(np.int16)


def channels(raw, settings):
    """Preserve model order and split a codec call after every sixth model."""
    keys = list(raw)
    for qp in settings:
        if not qp:
            yield qp, raw
            continue
        records = {}
        for j in range(0, len(keys), 6):
            names = keys[j:j+6]
            z, _ = encode(np.concatenate([raw[k] for k in names]), qp)
            records.update(zip(names, np.split(z, len(names))))
        yield qp, records


def synthetic(fronts, device):
    """Check the shared renderer, zero residual, codec grouping and projector."""
    torch.manual_seed(25561)
    x = torch.rand(2, 5, 3, 32, 32, device=device)
    models = {str(i): fresh(fronts[i%2], 7000+i, i == 2).to(device).eval().requires_grad_(False)
              for i in range(4)}
    bank = Bank(models, {key: int(key)%2 for key in models})
    pairs, _, power = make_profile(x, models["0"], [models["1"], models["3"]], 81732)
    raw = bank.render(pairs)
    for key, v in raw.items():
        if not np.array_equal(v, render(models[key], pairs)) or prefix(v):
            raise ArithmeticError("Inconsistent raw front reuse or unmatched prefix")
    if delta(raw["2"]).any():
        raise ArithmeticError("Unexpected response from the zero residual control")
    for qp in (32, 38):
        z, _ = encode(np.concatenate(list(raw.values())), qp, inspect=True)
        for part, v in zip(np.split(z, len(raw)), raw.values()):
            if not np.array_equal(part, encode(v, qp)[0]) or prefix(part):
                raise ArithmeticError("Codec groups differ from separate delivery")
    rng = np.random.default_rng(32897)
    v = [rng.integers(15, 241, (4, 32, 32, 3), dtype=np.uint8) for _ in range(3)]
    reg = Registration(v[0], v[1:])
    gains = [readout(reg.record(), reg.moments(y))["gain"] for y in v]
    if not np.allclose(gains, [1., 0., 0.], rtol=0, atol=1e-10):
        raise ArithmeticError("Projector identity failed")
    return dict(batch=2, fronts=2, rank=2, codec=True, zero_null=True, gradient_steps=len(power)+1)


def specification(j):
    if type(j) is not int or j not in range(32):
        raise ValueError("Invalid fusion index")
    continued = j >= 28
    index = j-28 if continued else j
    seed = (EXTRA_SEED if continued else FIT_SEED) + index
    config = TrainConfig(seed, EXTRA if continued else STEPS, zero_last=not continued, record_every=20)
    return index, config, f"fusion-{seed}-{config.steps}.pt"


def native_gain(quality_rows, i):
    row = quality_rows[i][i % 2]
    return float(np.mean(np.subtract(row["fusion"], row["front"])))


def low_utility(quality_rows):
    gains = [native_gain(quality_rows, i) for i in (0, 1)]
    if not np.isfinite(gains).all():
        raise ArithmeticError("Nonfinite initial quality")
    return max(gains) < .05


def training_progress(stage, **fields):
    if fields["iteration"] % 500 == 0 or fields["iteration"] == EXTRA:
        print(stage, fields, flush=True)


def fit(clips, dev, fronts, directory):
    """Train in index order with a fresh optimizer at each continuation."""
    heads, logs, q = {}, {}, {}
    decision = "development"
    for j in range(32):
        index, config, filename = specification(j)
        ref = fronts[index % 2]
        model, _ = train(clips, ref, config, init=heads[index] if j >= 28 else None,
                         directory=directory, progress=training_progress)
        path = directory / filename
        checksum = digest(path)
        restored = load_checkpoint(ref, path, checksum).to(clips.device).eval().requires_grad_(False)
        if _state_hash(restored.temp2) != _state_hash(model.temp2):
            raise ArithmeticError("Checkpoint differs from the trained fusion")
        heads[j] = restored
        logs[j] = dict(j=j, index=index, seed=config.seed, front=index%2, name=filename,
                       checksum=checksum, history=restored.history,
                       parameters=sum(p.numel() for p in restored.temp2.parameters()))
        if j not in RESERVED:
            q[j] = {f: quality(swap_front(restored, fronts[f]), dev, QUALITY_SEED) for f in range(2)}
        print("Trained fusion", j, flush=True)
        if j == 1 and low_utility(q):
            decision = "low_utility"
            break
    if decision == "development":
        if (len({logs[i]["history"][0]["initial_fusion_hash"] for i in range(28)}) != 28
                or len({row["history"][-1]["fusion_hash"] for row in logs.values()}) != 32):
            raise ArithmeticError("Duplicated initial or final fusion states")
    save(directory / "training.json", dict(records=logs, quality=q))
    return heads, logs, q, decision


def restore(directory, fronts, indices, device):
    """Load selected fusion heads on their native fronts after a complete run."""
    directory = Path(directory)
    summary = _read(directory / "summary.json")
    if summary["decision"] != "development" or summary["training"] != 32 or summary["rows"] != 1728:
        raise ValueError("Expected a complete fusion experiment")
    log = _read(directory / "training.json")
    if (set(log["records"]) != {str(j) for j in range(32)} or
            set(log["quality"]) != {str(j) for j in range(32) if j not in RESERVED}):
        raise ValueError("Incorrect fusion roles")
    out = {}
    for j in indices:
        index, cfg, filename = specification(j)
        row = log["records"][str(j)]
        path = directory / filename
        if (j in out or row["name"] != filename or row["j"] != j or row["front"] != index%2
                or row["index"] != index or row["seed"] != cfg.seed
                or path.is_symlink() or not path.is_file() or digest(path) != row["checksum"]):
            raise ValueError("Unexpected checkpoint or index")
        restored = load_checkpoint(fronts[index%2], path, row["checksum"])
        if (list(restored.history) != row["history"] or len(restored.history) != 1+int(j >= 28)
                or restored.history[-1]["config"] != asdict(cfg) or restored.history[-1]["steps"] != cfg.steps
                or restored.history[-1]["front_hash"] != _state_hash(restored.temp1)
                or restored.history[-1]["fusion_hash"] != _state_hash(restored.temp2)):
            raise ValueError("Unexpected fusion history")
        if j >= 28:
            prior = log["records"][str(index)]["history"]
            if prior != row["history"][:1] or row["history"][1]["initial_fusion_hash"] != prior[0]["fusion_hash"]:
                raise ValueError("Discontinuous fusion history")
        out[j] = restored.to(device).eval().requires_grad_(False)
    return out


def build_bank(heads, fronts, i):
    """Assemble the 24 development slots without accessing reserved heads."""
    if type(i) is not int or i not in range(4):
        raise ValueError("Invalid owner index")
    source, other = fronts[i%2], fronts[1-i%2]
    models = {}
    for j in (i, 28+i, *range(4, 16)):
        models[f"source{j}"] = swap_front(heads[j], source)
        if not 4 <= j <= 7:
            models[f"other{j}"] = swap_front(heads[j], other)
    return models


def summarize(members, raw, target, qp, delivered, mode):
    """Register on raw outputs and calculate a delivery-matched diagnostic."""
    owner, controls = members

    def register(outputs):
        return Registration(outputs[owner][:, 2], [outputs[k][:, 2] for k in controls])

    reg, matched = register(raw), register(delivered)
    reginfo, matchinfo = reg.record(), matched.record()
    reference = delta(raw[owner])
    info = {}
    for key, v in delivered.items():
        early = prefix(v)
        if mode in ("far", "profile", "subtract", "random") and early:
            raise ArithmeticError(f"Unmatched prefix for {mode}, channel {qp}, {key}")
        u = delta(v)
        response = readouts(reference, u)
        ev, paired = reg.moments(v[:, 2]), matched.moments(v[:, 2])
        yy = (u.astype(np.int64)**2).sum((1, 2, 3))
        info[key] = dict(measured=ev, matched=paired, early=early, energy=yy.tolist(),
                         rgb={nm: f.tolist() for nm, f in response.items()},
                         transfer=((target*u).sum((1, 2, 3))/(u.shape[1]*u.shape[2])).tolist(),
                         mae=np.abs(reference-u).mean((1, 2, 3)).tolist(),
                         scores=readout(reginfo, ev), with_channel=readout(matchinfo, paired))
        if (key == owner and matched.w2.sum() > 0 and
                abs(info[key]["with_channel"]["gain"]-1) >= 1e-7):
            raise ArithmeticError("Incorrect owner projection")
    return dict(reference=reginfo, matched_reference=matchinfo, items=info)


def query(dev, models, owner, mode, seed):
    if mode in ("profile", "subtract"):
        return make_profile(dev, models[owner], [models[k] for k in CONTROLS], seed, mode=mode)
    p, w = make_pairs(dev, models[owner], mode, seed)
    return p, w, []


def scalar_scores(row):
    """Pool projection moments across windows. Average the other window scores."""
    scores = {k: row["scores"][k] for k in ("gain", "direction", "tile")}
    scores.update({"matched_"+k: row["with_channel"][k] for k in ("gain", "direction", "tile")})
    scores.update({k: float(np.mean(row["rgb"][k])) for k in READOUTS})
    scores.update(transfer=float(np.mean(row["transfer"])), neg_mae=-float(np.mean(row["mae"])))
    return scores


def rankings(panels):
    """Compare transferred positives separately against both front assignments."""
    results = {}
    for qp in CHANNELS:
        results[qp] = {}
        for mode in QUERIES:
            owners = [panels[f"{mode}_{i}"][qp] for i in range(4)]
            by_metric = results[qp][mode] = {}
            for metric in owners[0]["source0"]:
                by_status = by_metric[metric] = {}
                for status, offset in (("exact", 0), ("continued", 28)):
                    by_front = by_status[status] = {}
                    for side in ("source", "other"):
                        rows = []
                        for i, slots in enumerate(owners):
                            pos = slots[f"other{offset+i}"][metric]
                            neg = [slots[f"{side}{j}"][metric] for j in range(8, 16)]
                            rows.append(match(pos, neg))
                        by_front[side] = dict(
                            owners=rows,
                            macro={k: float(np.mean([r[k] for r in rows])) for k in ("pair", "top1", "margin")})
    return results


def evaluate(heads, dev, fronts, directory):
    count, panels = 0, {}
    for i in range(4):
        models = build_bank(heads, fronts, i)
        bank = Bank(models, {k: k.startswith("other") for k in models})
        owner = f"source{i}"
        for mode in QUERIES:
            start = time.monotonic()
            p, w, log = query(dev, models, owner, mode, QUERY_SEED)
            if dev.is_cuda:
                torch.cuda.synchronize(dev.device)
            design = time.monotonic()-start
            target = w.permute(0, 2, 3, 1).cpu().numpy()
            raw = bank.render(p)
            if mode == "far":
                for key in (owner, f"other{i}"):
                    if not np.array_equal(raw[key], render(models[key], p)):
                        raise ArithmeticError("Shared front and isolated rendering differ")
            stamp = time.monotonic()
            stem = f"{mode}_{i}"
            records, panels[stem] = {}, {}
            retain = {"q": (255*p).round().byte().permute(0, 1, 3, 4, 2).cpu().numpy(),
                      "carrier": target}
            for qp, v in channels(raw, CHANNELS):
                rec = summarize((owner, CONTROLS), raw, target, qp, v, mode)
                records[qp] = rec
                panels[stem][qp] = {k: scalar_scores(row) for k, row in rec["items"].items()}
                count += len(v)
                retain.update({f"q{qp}_{key}": y[:, 2] for key, y in v.items()})
            with (directory / (stem+".npz")).open("xb") as stream:
                np.savez_compressed(stream, **retain)
            save(directory / (stem+".json"), dict(i=i, mode=mode, query_seed=QUERY_SEED, power=log,
                 register=design, render=stamp-start-design, complete=time.monotonic()-start, records=records))
            print("Completed", stem, count, flush=True)
    if count != 4*len(QUERIES)*len(CHANNELS)*24:
        raise ValueError("Incomplete evaluation")
    save(directory / "rankings.json", rankings(panels))
    return count


def run(clips, dev, fronts, directory):
    heads, logs, q, decision = fit(clips, dev, fronts, directory)
    total = evaluate(heads, dev, fronts, directory) if decision == "development" else 0
    summary = dict(decision=decision, training=len(logs), development_quality=len(q), rows=total,
                   channels=CHANNELS, queries=QUERIES, initial_gains_db=[native_gain(q, j) for j in (0, 1)])
    save(directory / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Upstream FastDVDnet directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    configure()
    clips, dev, videos = prepare(args.clips, args.device)
    diagnostic = preflight(args.models, args.device)
    fronts = load_pair(args.models, args.device)
    checks = synthetic(fronts, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "configuration.json", dict(
        videos=videos, n_train=len(clips), device=args.device, torch=torch.__version__, numpy=np.__version__,
        diagnostic=diagnostic, synthetic=checks, fronts=[_state_hash(f.temp1) for f in fronts],
        public_fusion=[_state_hash(f.temp2) for f in fronts], query_seed=QUERY_SEED, quality_seed=QUALITY_SEED))
    print(run(clips, dev, fronts, args.out))


if __name__ == "__main__":
    main()
