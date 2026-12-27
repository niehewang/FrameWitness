"""Two-frame probes, phase-specific projections and closed-GOP delivery.

Only the local reference models contribute derivatives. Each observation
contains five RGB outputs. Phases 1 and 2 denote the preceding and central
outputs in zero-based order. One front hypothesis applies to the entire
query collection, including both phases in the joint score.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from framewitness.delivery import encode
from framewitness.restorer import make_pairs
from library import design
from profile_response import Registration, readout


MODES = ("suffix", "twin", "twinres", "joint2", "gap2", "far", "refresh")
TEMPORAL = ("direction", "paired", "early", "phase", "paired_tile")


def pulse(data, groups, seed, mode):
    """Return interleaved query pairs and the common center carrier."""
    if mode not in MODES or len(groups) != 2 or any(len(g) != 5 for g in groups):
        raise ValueError("Expected a supported design and two five-model local groups")
    if any(m.training for g in groups for m in g):
        raise ValueError("Use frozen local networks in evaluation mode")
    if mode in ("suffix", "far", "refresh"):
        queries, target, _ = design(data, groups, seed, mode)
        return queries, target
    pairs, w = make_pairs(data, None, "refresh", seed)
    x = (pairs[::2]*255).round()
    if x.shape[-1] != x.shape[-2]:
        raise ValueError("Use square windows for the rotated target")
    w2 = w.rot90(1, (-2, -1))
    bound = torch.minimum(x, 255-x).clamp_max(20)
    bound[:, :3] = 0
    delta = torch.zeros_like(x)
    for _ in range(6):
        delta.requires_grad_()
        grad = torch.zeros_like(x)
        for group in groups:
            models = group if mode in ("twinres", "gap2") else group[:1]
            for j, model in enumerate(models):
                y = torch.cat((x+delta, x-delta))/255
                f, g = model(y).chunk(2)
                val = ((f-g)*w).sum()
                if mode in ("twin", "twinres"):
                    # The preceding time uses the repeated left boundary.
                    a, b = model(y[:, [0, 0, 1, 2, 3]]).chunk(2)
                    val += ((a-b)*w2).sum()
                u, = torch.autograd.grad(val, delta)
                grad += u if j == 0 else -.25*u
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite design gradient")
        delta = (delta+5*grad.sign()).clamp(-bound, bound).detach()
    return torch.stack((x+delta, x-delta), 1).flatten(0, 1)/255, w


def audit_input(q, mode):
    """Check the RGB8 grid using the original device's divide convention."""
    if (mode not in MODES or q.ndim != 5 or q.shape[1:3] != (5, 3) or not q.numel()
            or len(q) % 2 or not q.is_floating_point()):
        raise ValueError("Expected a supported probe and paired RGB clips")
    codes = (q*255).round()
    if not torch.equal(q, codes/255.) or codes.min() < 0 or codes.max() > 255:
        raise ValueError("Query is off the RGB8 grid")
    if mode == "refresh":
        if not torch.equal(q[::2, 2], q[1::2, 2]):
            raise ValueError("Mismatched center")
        return
    cut = 4 if mode == "far" else 3
    if not torch.equal(q[::2, :cut], q[1::2, :cut]):
        raise ValueError("Mismatched input prefix")
    d = codes[::2]-codes[1::2]
    if d.abs().max() > 40 or d.remainder(2).any():
        raise ValueError("Invalid radius or integer midpoint")


def audit_prefix(y, mode):
    """Count every changed RGB component and check only the required prefix."""
    if (mode not in MODES or y.ndim != 5 or y.shape[1] != 5 or y.shape[-1] != 3
            or not y.size or y.dtype != np.uint8 or len(y) % 2):
        raise ValueError("Expected paired five-frame RGB8 outputs")
    counts = (y[::2] != y[1::2]).sum((0, 2, 3, 4)).tolist()
    keep = 0 if mode == "refresh" else 2 if mode == "far" else 1
    if any(counts[:keep]):
        raise ArithmeticError("Unexpected early response")
    return counts


class PairedReadout:
    """Remove the control span separately at each time and for each front."""

    def __init__(self, i, raw):
        if type(i) is not int or i not in range(4):
            raise ValueError("Invalid reference index")
        self.filters, self.record = [], []
        for f in (0, 1):
            group = []
            for t in (1, 2):
                reference = raw[f"f{f}t{i}"][:, t]
                controls = [raw[f"f{f}t{j}"][:, t] for j in (4, 5, 6, 7)]
                group.append(Registration(reference, controls))
            self.filters.append(group)
            self.record.append([g.record() for g in group])

    def score(self, y):
        rows = []
        for f in (0, 1):
            obs = [r.moments(y[:, t]) for t, r in zip((1, 2), self.filters[f])]
            reg = self.record[f]
            # List addition concatenates the two sets of per-window moments.
            r = {k: reg[0][k]+reg[1][k] for k in ("w2", "a2")}
            o = {k: obs[0][k]+obs[1][k] for k in ("wy", "ay", "y2")}
            both = readout(r, o)
            early = readout(reg[0], obs[0])["direction"]
            mid = readout(reg[1], obs[1])["direction"]
            scores = dict(direction=mid, paired=both["direction"], early=early,
                          phase=.5*(early+mid), paired_tile=both["tile"])
            rows.append(dict(moments=obs, scores=scores))
        return dict(hypotheses=rows, scores={k: max(v["scores"][k] for v in rows) for k in TEMPORAL})


def delivered(raw, qp, workers=4, batch=6):
    """Encode at most six model batches per job, retaining insertion order."""
    if (not raw or type(workers) is not int or not 1 <= workers <= 4
            or type(batch) is not int or not 1 <= batch <= 6
            or type(qp) is not int or not -51 <= qp <= 51):
        raise ValueError("Invalid delivery settings")
    sample = next(iter(raw.values()))
    if (sample.ndim != 5 or sample.shape[1] != 5 or sample.shape[-1] != 3 or not sample.size
            or any(v.shape != sample.shape or v.dtype != np.uint8 for v in raw.values())):
        raise ValueError("Expected equally sized five-frame RGB8 batches")
    if qp == 0:
        return dict(raw)
    keys = list(raw)
    jobs = [keys[i:i+batch] for i in range(0, len(keys), batch)]

    def compress(names):
        z, _ = encode(np.concatenate([raw[k] for k in names]), qp)
        return dict(zip(names, np.split(z, len(names))))

    result = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for job in executor.map(compress, jobs):
            result.update(job)
    if list(result) != keys:
        raise RuntimeError("Delivery order changed")
    return result


def parity(workers=4):
    """Verify closed-GOP resets under simultaneous and sequential delivery."""
    rng = np.random.default_rng(9195)
    data = dict(enumerate(rng.integers(0, 256, (13, 4, 5, 32, 32, 3), dtype=np.uint8)))
    for qp in (32, 38):
        a, b = delivered(data, qp, workers), delivered(data, qp, 1, 4)
        if (list(a) != list(b) or any(not np.array_equal(a[k], b[k]) for k in a)
                or not np.array_equal(a[10], encode(data[10], qp, inspect=True)[0])):
            raise ArithmeticError("Codec batching changed a decoded result")
