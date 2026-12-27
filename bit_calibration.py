"""Independent development calibration for the low-budget RGB bit readout.

Only development anchors and differentiable development owners belong here.
Fit on the development windows and the original four owners. Exclude service
and calibration model responses from this step.
No bit targets, candidate labels, service responses or channel scores are used
to fit the rule. The two calibration columns use delivered, uncompressed RGB8
centers. Gradients always use continuous owner outputs.

A single owner or an ordered mapping of development IDs to owners may be
provided. Every owner sees the same anchors and seeded starts. Median results
are aggregated across owners with equal weight. Freeze the returned rule and
re-run target_bits.make_pairs independently for each evaluation rule.

pulse_diagnostic reads input amplitudes only. Its AUC describes how readily
the target sign can be guessed from the query pair.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

import numpy as np

if __package__:
    from . import target_bits as tb
else:
    import target_bits as tb


class _Unavailable(Exception):
    """A numerical or observation failure with a well-formed interface."""


def _id(value):
    if isinstance(value, str) and value.strip() and value == value.strip():
        return str(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    raise ValueError("supply a nonempty source identifier or integer")


def _chunk_pixels(batch):
    """Validate up to eight anchors. No extra rows ever reach the owner."""
    import torch

    n = len(batch)
    if n in (6, 8):
        return tb._anchors(batch)
    # The bit generator only accepts six or eight rows. Its pixel checks
    # are row-local, so fill a validation batch before trimming it back.
    fill = batch[:1].expand(8 - n, *batch.shape[1:])
    return tb._anchors(torch.cat((batch, fill), dim=0))[:n]


def _raw_pair(owner, anchor, changed):
    """Match an interleaved RGB8 renderer's center path in the native dtype."""
    import torch

    clips = torch.stack((anchor, changed), 1).flatten(0, 1)
    y = owner(clips)
    if (
        not torch.is_tensor(y)
        or y.shape != clips[:, 2].shape
        or not y.is_floating_point()
        or y.device != clips.device
    ):
        raise ValueError("expected float center RGB on the anchor device")
    if not torch.isfinite(y).all():
        raise _Unavailable("nonfinite_owner")
    grid = (255 * y.clamp(0, 1)).round().byte().permute(0, 2, 3, 1)
    return grid.contiguous().cpu().numpy().reshape(len(anchor), 2, -1)


def _raw_cosine(pair):
    """Use the same dot product, norms and exact-equality convention as score."""
    a = pair[:, 0].astype(np.float64)
    b = pair[:, 1].astype(np.float64)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = denom > 0
    c = np.divide((a * b).sum(1), denom, out=np.zeros_like(denom), where=valid)
    c[valid & np.all(a == b, axis=1)] = 1.0
    return np.clip(c, 0, 1), valid


def _develop(batch, signs, owner):
    """Maximize 1 - cosine on every row. No balanced-word hinge is used."""
    import torch

    pixels = _chunk_pixels(batch)
    anchor, last = pixels / 255, pixels[:, 4]
    bound = torch.minimum(last, 255 - last).clamp_max(tb.RADIUS)
    initial = torch.from_numpy(signs).to(last) * (bound > 0)
    perturb = initial

    def intervene(r):
        return torch.cat((anchor[:, :4], ((last + r) / 255).unsqueeze(1)), dim=1)

    with torch.no_grad():
        ref = tb._outputs(owner, anchor)
        if not torch.isfinite(ref).all():
            raise _Unavailable("nonfinite_owner")
    active = torch.zeros(len(batch), dtype=torch.int64, device=pixels.device)
    for step in range(tb.STEPS):
        r = perturb.detach().requires_grad_(True)
        out = tb._outputs(owner, intervene(r))
        if not torch.isfinite(out).all():
            raise _Unavailable("nonfinite_owner")
        c, valid = tb._cosine(ref, out)
        if step == 0:
            start_c, start_ok = c.detach(), valid.detach()
        distance = torch.where(valid, 1 - c, torch.zeros_like(c))
        (grad,) = torch.autograd.grad(distance.sum() + 0 * r.sum(), r)
        if not torch.isfinite(grad).all():
            raise _Unavailable("nonfinite_gradient")
        active += ((grad != 0) & (bound > 0)).flatten(1).any(1)
        perturb = (r.detach() + tb.STEP_SIZE * grad.sign()).clamp(-bound, bound)

    with torch.no_grad():
        end = intervene(perturb)
        final = tb._outputs(owner, end)
        if not torch.isfinite(final).all():
            raise _Unavailable("nonfinite_owner")
        end_c, end_ok = tb._cosine(ref, final)
        raw0 = _raw_pair(owner, anchor, intervene(initial))
        raw1 = _raw_pair(owner, anchor, end)
    if not np.array_equal(raw0[:, 0], raw1[:, 0]):
        raise _Unavailable("anchor_output_changed")
    c0, ok0 = _raw_cosine(raw0)
    c1, ok1 = _raw_cosine(raw1)
    paired = ok0 & ok1
    return {
        "initial_cosine_rgb8": tb._nullable(c0, ok0),
        "final_cosine_rgb8": tb._nullable(c1, ok1),
        "initial_distance": tb._nullable(1 - c0, paired),
        "final_distance": tb._nullable(1 - c1, paired),
        "valid_pair": paired.tolist(),
        "initial_cosine_float": tb._nullable(start_c.tolist(), start_ok.tolist()),
        "final_cosine_float": tb._nullable(end_c.tolist(), end_ok.tolist()),
        "initial_linf": initial.abs().flatten(1).amax(1).tolist(),
        "final_linf": perturb.abs().flatten(1).amax(1).tolist(),
        "final_l2": torch.linalg.vector_norm(perturb.double().flatten(1), dim=1).tolist(),
        "active_gradient_steps": active.tolist(),
        "mutable_fraction": (bound > 0).double().flatten(1).mean(1).tolist(),
    }


def _median(values):
    valid = [x for x in values if x is not None]
    return float(np.median(valid)) if valid else None


def _freeze(d0, d1):
    if d0 is None or d1 is None:
        return None, "no_valid_pairs"
    if not (0 <= d0 < d1 <= 1):
        return None, "unseparated"
    try:
        rule = tb.from_development_medians(d0, d1)
    except ValueError:
        return None, "unrepresentable_margin"
    b, e = rule.cos_bias, rule.epsilon
    if not b - e < b < b + e:
        return None, "unrepresentable_margin"
    return rule, None


def calibrate(anchors, owner, *, start_seed, source_ids):
    """Return (BitRule or None, diagnostics) using only development material.

    anchors is a tensor [N,5,3,H,W] of noisy RGB8 or float32/64 on the unit
    8-bit grid. source_ids names the N distinct development videos in order.
    owner is a center-output callable, or a mapping from IDs to such callables.
    The last partial batch is kept. Evaluation mode is restored on exit.

    Undefined angles are excluded in matched pairs only, retaining genuine
    zero distances. A failed owner invalidates the entire calibration. Bad
    interfaces raise an exception. Statistical and numerical failures return
    None plus an explicit reason, with no replacement or fallback constant.
    """
    import torch

    if torch.is_inference_mode_enabled():
        raise ValueError("input gradients require inference_mode off")
    if (
        not torch.is_tensor(anchors)
        or anchors.ndim != 5
        or min(anchors.shape) < 1
        or tuple(anchors.shape[1:3]) != (5, 3)
    ):
        raise ValueError("expected nonempty [N,5,3,H,W] development anchors")
    if isinstance(source_ids, (str, bytes, Mapping, set, frozenset)):
        raise ValueError("expected ordered source IDs")
    videos = [_id(v) for v in source_ids]
    n = len(anchors)
    if len(videos) != n or len(set(map(str, videos))) != n:
        raise ValueError("one unique video identifier per anchor is required")
    owners = list(owner.items()) if isinstance(owner, Mapping) else [(0, owner)]
    models = [(_id(key), model) for key, model in owners]
    if (
        not models
        or len({str(k) for k, _ in models}) != len(models)
        or not all(callable(model) for _, model in models)
        or len({id(model) for _, model in models}) != len(models)
    ):
        raise ValueError("expected distinct development owners with unique IDs")
    seed = tb._seed(start_seed)
    diag = {
        "status": "failed",
        "reason": None,
        "rule": None,
        "d0": None,
        "d1": None,
        "source_ids": videos,
        "start_seed": seed,
        "distance": "one_minus_cosine_uncompressed_rgb8",
        "aggregation": "paired_valid_medians_then_median_across_owners",
        "radius_levels": tb.RADIUS,
        "iterations": tb.STEPS,
        "step_levels": tb.STEP_SIZE,
        "owners": [],
    }
    # Generate once across all videos. Same stream as target_bits.make_pairs.
    signs = tb._rng(seed, 1).integers(0, 2, size=(n, *anchors.shape[2:]), dtype=np.int8) * 2 - 1
    for key, model in models:
        record = {"owner_id": key, "d0": None, "d1": None, "status": "failed"}
        diag["owners"].append(record)
        try:
            with tb._evaluating(model), torch.enable_grad():
                for start in range(0, n, 8):
                    part = _develop(anchors[start : start + 8], signs[start : start + 8], model)
                    for name, values in part.items():
                        record.setdefault(name, []).extend(values)
        except _Unavailable as exc:
            record["reason"] = diag["reason"] = str(exc)
            return None, diag
        count = sum(record["valid_pair"])
        record.update(
            valid_count=count,
            invalid_count=n - count,
            owner_forward_clips=n * (tb.STEPS + 6),
            owner_backward_clips=n * tb.STEPS,
            d0=_median(record["initial_distance"]),
            d1=_median(record["final_distance"]),
        )
        if not count:
            record["reason"] = diag["reason"] = "no_valid_pairs"
            return None, diag
        record["status"] = "measured"
        record["separated"] = record["d0"] < record["d1"]
    for key in ("d0", "d1"):
        diag[key] = _median(record[key] for record in diag["owners"])
    rule, diag["reason"] = _freeze(diag["d0"], diag["d1"])
    if rule is not None:
        diag.update(status="ok", rule=asdict(rule))
    return rule, diag


def _rank_energy(energy, target):
    # Compare squared integer norms to avoid artificial floating-point ties.
    pos, neg = energy[target == 1], energy[target == -1]
    win = int((neg[:, None] > pos).sum())
    tie = int((neg[:, None] == pos).sum())
    total = int(len(neg) * len(pos))
    return {
        "wins": win,
        "ties": tie,
        "losses": total - win - tie,
        "comparisons": total,
        "tie_fraction": tie / total,
        "auc": (win + 0.5 * tie) / total,
    }


def pulse_diagnostic(pairs, registration):
    """Measure whether larger input pulses reveal negative target bits.

    Takes interleaved original/intervention inputs [2*K,5,3,H,W] or
    [2*K,5,H,W,3], as tensors or NumPy arrays. Norms are in RGB code levels.
    One comparison per negative-positive pair gives 1 for a larger negative
    pulse and 0.5 for an exact tie. All windows, including pinned ones, count.
    """
    target, _ = tb._decode_registration(registration)
    if hasattr(pairs, "detach"):
        pairs = pairs.detach().cpu().numpy()
    x = np.asarray(pairs)
    k = len(target)
    if (
        x.ndim != 5
        or x.shape[:2] != (2 * k, 5)
        or min(x.shape) < 1
        or (x.shape[2] != 3 and x.shape[-1] != 3)
    ):
        raise ValueError("expected two five-frame RGB clips per registered bit")
    if x.dtype != np.uint8:
        if x.dtype not in (np.float32, np.float64) or not (x.min() >= 0 and x.max() <= 1):
            raise ValueError("expected RGB8 or finite unit-scale floats")
        values = x * 255
        pixels = np.rint(values)
        if np.max(np.abs(values - pixels)) > 2e-5:
            raise ValueError("inputs must be on the 8-bit grid")
        x = pixels.astype(np.uint8)
    if not np.array_equal(x[::2, :4], x[1::2, :4]):
        raise ValueError("the first four frames must match within each pair")
    anchor = x[::2, 4].astype(np.int16).reshape(k, -1)
    diff = x[1::2, 4].astype(np.int16).reshape(k, -1) - anchor
    bound = np.minimum(np.minimum(anchor, 255 - anchor), tb.RADIUS)
    if (np.abs(diff) > bound).any():
        raise ValueError("last-frame perturbation exceeds the symmetric bound")
    energy = np.square(diff, dtype=np.int64).sum(1)
    linf = np.abs(diff).max(1)
    l2 = np.sqrt(energy)
    for key, expected in (("pair_linf", linf), ("pair_l2", l2)):
        if key in registration:
            given = np.asarray(registration[key], dtype=np.float64)
            if given.shape != (k,) or not np.allclose(given, expected, rtol=1e-10, atol=1e-10):
                raise ValueError("pulse magnitudes disagree with registration")
    return {
        "target": target.tolist(),
        "pair_l2": l2.tolist(),
        "pair_linf": linf.tolist(),
        "energy": energy.tolist(),
        "zero_pair_count": int((linf == 0).sum()),
        "l2": _rank_energy(energy, target),
        "linf": _rank_energy(linf, target),
    }
