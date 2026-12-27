"""Matched support and amplitude controls for five-frame RGB services.

Use the same noisy anchors, refresh controls and signed carrier as the
two-frame probe. Only the two local
reference families are differentiable. These functions never call a service.
"""

from __future__ import annotations

import operator

import numpy as np
import torch


MODES = ("gap10", "oneside", "random2", "far_gap", "refresh")
_SHAPE = (8, 5, 3, 128, 128)
_QSHAPE = (16, *_SHAPE[1:])


def _mode(mode):
    if mode not in MODES:
        raise ValueError("unknown support control")


def _seed(seed):
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError("expected a nonnegative integer seed")
    s = operator.index(seed)
    if not 0 <= s < 2**64:
        raise ValueError("seed outside unsigned 64-bit range")
    return s


def _sign_seed(seed):
    # The 16 evaluation groups have a separate, predetermined auxiliary seed.
    # Other seeds, e.g. synthetic checks, receive a separate stream.
    panel, remainder = divmod(seed - 190636, 43)
    if remainder == 0 and 0 <= panel < 16:
        return 87001 + 17 * panel
    return seed ^ 0x9E3779B97F4A7C15


def _box(x, mode):
    radius = 10 if mode == "gap10" else 20
    bound = torch.minimum(x, 255 - x).clamp_max(radius)
    bound[:, : 4 if mode == "far_gap" else 3] = 0
    return bound


def _gradient(x, target, delta, refs, one):
    # Evaluate both endpoints together, as in the two-frame probe.
    # The second input of a one-sided pair has no dependence on delta.
    grad = torch.zeros_like(delta)
    for family in refs:
        for j, model in enumerate(family):
            y = torch.cat((x + delta, x if one else x - delta)) / 255
            out = model(y)
            if (
                not isinstance(out, torch.Tensor)
                or out.shape != y[:, 2].shape
                or out.device != x.device
                or out.dtype != x.dtype
            ):
                raise ValueError("expected float32 center RGB on the same device")
            a, b = out.chunk(2)
            objective = ((a - b) * target).sum()
            # Keep the check on-device until the current step is complete.
            finite = torch.isfinite(objective)
            if objective.requires_grad:
                (u,) = torch.autograd.grad(objective, delta, allow_unused=True)
                if u is not None:
                    grad += u if j == 0 else -0.25 * u
            grad.masked_fill_(~finite, float("nan"))
    if not torch.isfinite(grad).all():
        raise FloatingPointError("nonfinite reference response or gradient")
    return grad


def probes(dev, refs, seed, mode):
    """Return interleaved float32 RGB8-grid queries and the original carrier.

    dev is [8,5,3,128,128] in [0,1]. For gradient modes, refs is a pair of
    groups each containing one owner followed by four frozen controls.
    For random2 and refresh, refs is unused and may be None.
    """
    from framewitness.restorer import make_pairs

    _mode(mode)
    seed = _seed(seed)
    if (
        not isinstance(dev, torch.Tensor)
        or dev.dtype != torch.float32
        or tuple(dev.shape) != _SHAPE
        or not ((dev >= 0) & (dev <= 1)).all()
    ):
        raise ValueError("expected eight unit-range float32 five-frame RGB clips")
    paired, target = make_pairs(dev.detach(), None, "refresh", seed)
    if mode == "refresh":
        audit_input(paired, mode)
        return paired, target
    x = (paired[::2] * 255).round()
    box = _box(x, mode)
    one = mode == "oneside"
    if mode == "random2":
        rng = torch.Generator(device=x.device).manual_seed(_sign_seed(seed))
        signs = torch.randint(0, 2, x[:, 3:].shape, dtype=torch.int8, device=x.device, generator=rng)
        delta = torch.zeros_like(x)
        delta[:, 3:] = box[:, 3:] * (2 * signs - 1)
    else:
        if (
            refs is None
            or len(refs) != 2
            or any(len(family) != 5 for family in refs)
            or any(not callable(m) or getattr(m, "training", False) for family in refs for m in family)
        ):
            raise ValueError("expected two evaluation-mode groups of five references")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("gradient controls require input autograd outside inference mode")
        step = 2.5 if mode == "gap10" else 5.0
        delta = torch.zeros_like(x)
        with torch.enable_grad():
            for _ in range(6):
                delta.requires_grad_()
                grad = _gradient(x, target, delta, refs, one)
                delta = (delta + step * grad.sign()).clamp(-box, box).detach()
        # Truncate the signed displacement once, never the two endpoints
        # separately. This preserves their exact integer midpoint.
        if mode == "gap10":
            delta = delta.trunc()
    q = torch.stack((x + delta, x if one else x - delta), 1).flatten(0, 1) / 255
    audit_input(q, mode)
    codes = (q * 255).round()
    anchor = codes[1::2] if one else (codes[::2] + codes[1::2]) / 2
    if not torch.equal(anchor, x):
        raise ValueError("anchor changed")
    return q, target


def audit_input(q, mode):
    """Validate integer grid, temporal support and per-anchor feasible box."""
    _mode(mode)
    if not isinstance(q, torch.Tensor) or q.dtype != torch.float32 or tuple(q.shape) != _QSHAPE:
        raise ValueError("expected 16 float32 five-frame RGB queries")
    codes = (q * 255).round()
    if not torch.equal(q, codes / 255) or not ((codes >= 0) & (codes <= 255)).all():
        raise ValueError("queries must be on the unit RGB8 grid")
    a, b = codes[::2], codes[1::2]
    if mode == "refresh":
        if not torch.equal(a[:, 2], b[:, 2]):
            raise ValueError("refresh center mismatch")
        return
    cut = 4 if mode == "far_gap" else 3
    if not torch.equal(a[:, :cut], b[:, :cut]):
        raise ValueError("query prefix changed")
    if mode == "oneside":
        x, delta = b, a - b
    else:
        if (a - b).remainder(2).any():
            raise ValueError("nonintegral anchor midpoint")
        x, delta = (a + b) / 2, (a - b) / 2
    bound = _box(x, mode)
    if (delta.abs() > bound).any():
        raise ValueError("outside symmetric pixel box")
    if mode == "random2" and not torch.equal(delta.abs(), bound):
        raise ValueError("random signs must reach their full feasible radius")


def audit_prefix(y, mode):
    """Return five RGB code difference counts for interleaved BTHWC outputs.

    For a two-frame lookahead and a causal output channel, changing only
    frame five leaves the first two outputs unchanged. Changing frames four
    and five leaves only the first. Refresh has no causal-prefix constraint.
    """
    _mode(mode)
    if isinstance(y, torch.Tensor):
        if y.dtype != torch.uint8:
            raise ValueError("expected RGB8 service responses")
    elif not isinstance(y, np.ndarray) or y.dtype != np.uint8:
        raise ValueError("expected RGB8 service responses")
    if y.ndim != 5 or tuple(y.shape[:2]) != (16, 5) or y.shape[-1] != 3 or min(y.shape) <= 0:
        raise ValueError("expected 16 five-frame BTHWC responses")
    counts = (y[::2] != y[1::2]).sum((0, 2, 3, 4)).tolist()
    keep = 0 if mode == "refresh" else (2 if mode == "far_gap" else 1)
    if any(counts[:keep]):
        raise ValueError("unexpected early response")
    return counts
