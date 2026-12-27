"""Paired-video comparisons on fixed-query budgets.

Slot b0t8 uses the first spatial model and the first independent test module.
Slots t4 to t7 are used only for calibration. Slots t16 to t19 are continued
versions of t0 to t3. Spatial-only controls are called s0 and s1.
"""
import numpy as np
import torch

from framewitness.baselines import prepare_owner, zest_masks, zest_similarity
from framewitness.delivery import encode
from framewitness.measure import masked, observations, observed_centers, quality, similarity
from framewitness.restorer import make_pairs, render


def candidates(i):
    if i not in range(4):
        raise ValueError("Unknown reference")
    return [f"b0t{i}", f"b1t{i}", f"b0t{16+i}", f"b1t{16+i}",
            *(f"b0t{j}" for j in range(4, 16)), *(f"b1t{j}" for j in range(8, 16)), "s0", "s1"]


def _catalog(refs):
    return list(dict.fromkeys(k for i in refs for k in candidates(i)))


def changed(x):
    return int(np.count_nonzero(x[0::2] != x[1::2]))


def compare(ref, slots, raw, delivered, target, use_baselines):
    a, b = observed_centers(raw), observed_centers(delivered)
    if use_baselines:
        calibration = [f"b0t{i}" for i in range(4, 8)]
        raw_reader = prepare_owner(a[ref], np.stack([a[k] for k in calibration]))
        aligned_reader = prepare_owner(b[ref], np.stack([b[k] for k in calibration]))
    results = {}
    for k in slots:
        row = similarity(a[ref], b[k], target, b[ref])
        row.update(early=changed(delivered[k][:, :2]), changed=changed(delivered[k][:, 2]))
        if use_baselines:
            row.update(rawread=raw_reader(b[k]), matchedread=aligned_reader(b[k]))
        results[k] = row
    return results


def check_controls(v, qp, mode):
    if qp < 0 or mode not in {"far", "random"}:
        return
    for k, data in v.items():
        if changed(data[:, :2]) or (k in ("s0", "s1") and changed(data[:, 2])):
            raise RuntimeError(f"Unmatched prefix or spatial control for {k}, {mode}, {qp}")


def deliver(models, keys, q, channels, validation_protocol):
    """Preserve the separate codec invocations used by the eight-video study."""
    if not validation_protocol:
        yield from observations(models, keys, q, channels)
        return
    raw = {key: render(models[key], q) for key in keys}
    for qp in channels:
        yield qp, raw, {key: encode(rows, qp)[0] for key, rows in raw.items()}


def paired(x, seed, models, validate=False):
    scores = {}
    for mode in ("far", "refresh", "random", "suffix", "both"):
        groups = [list(range(4))] if mode in ("refresh", "random") else [[i] for i in range(4)]
        channels = [0, 32, 38]
        if validate and mode in ("far", "refresh"):
            channels.append(-32)
        for group in groups:
            owner = models[f"b0t{group[0]}"]
            q, w = make_pairs(x, owner, mode, seed)
            target = w.permute(0, 2, 3, 1).cpu().numpy()
            for qp, raw, v in deliver(models, _catalog(group), q, channels, validate):
                check_controls(v, qp, mode)
                for i in group:
                    key = f"{mode}_{i}"
                    scores.setdefault(key, {})[qp] = compare(
                        f"b0t{i}", candidates(i), raw, v, target, mode in ("far", "refresh"))
    return scores


def validation_masks(q, last):
    """Eight masks on each of two anchors, for a total of sixteen queries."""
    design = zest_masks(8, 16, 19091)
    z = torch.from_numpy(design).to(q).view(1, 8, 1, 1, 4, 4)
    z = z.repeat_interleave(32, -1).repeat_interleave(32, -2)
    base = q[[0, 8]].unsqueeze(1)
    filled = z * base + (1 - z) * base.mean((-2, -1), keepdims=True)
    if last:
        filled[:, :, :4] = base[:, :, :4]
    return (255 * filled.flatten(0, 1)).round() / 255, design


def masked_scores(x, seed, models, validate=False):
    ordinary, _ = make_pairs(x, None, "refresh", seed)
    results = {}
    for last in (False, True):
        if validate:
            q, design = validation_masks(ordinary, last)
        else:
            q, design = masked(ordinary, seed + 19, last)
        for qp, raw, v in deliver(models, _catalog(range(4)), q, [0, 32, 38], validate):
            a, b = observed_centers(raw), observed_centers(v)
            if validate:
                a = {k: y.reshape(2, 8, -1) for k, y in a.items()}
                b = {k: y.reshape(2, 8, -1) for k, y in b.items()}
            for i in range(4):
                owner = f"b0t{i}"
                key = ("zestedge_" if last else "zest_") + str(i)
                results.setdefault(key, {})[qp] = {
                    k: [zest_similarity(design, r[owner], b[k]) for r in (a, b)] for k in candidates(i)}
    return results


def evaluate(x, seed, models):
    return dict(quality=quality(models, x, seed + 1), standard=paired(x, seed, models),
                masked=masked_scores(x, seed, models))


def validation(x, models):
    return dict(quality=quality(models, x, 20021), standard=paired(x, 19001, models, True),
                masked=masked_scores(x, 19001, models, True))


def evaluate_external(x, seed, models):
    ids = ["AA", "AB", "BA", "BB"]
    scores = {}
    for ref in ("AA", "BB"):
        for mode in ("far", "refresh", "random", "suffix"):
            key = f"{mode}_{ref}"
            q, w = make_pairs(x, models[ref], mode, seed)
            target = w.permute(0, 2, 3, 1).cpu().numpy()
            for qp, raw, v in observations(models, ids, q, [0, 32, 38]):
                check_controls(v, qp, mode)
                scores.setdefault(key, {})[qp] = compare(ref, ids, raw, v, target, False)
    return dict(quality=quality(models, x, seed + 1), external=scores)
