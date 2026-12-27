"""A compatible two-front library for black-box video observations.

Registration uses an owner and four control heads per front. Each readout
scores the entire observation set against each local hypothesis before taking
the larger score. The deployed front is never supplied to the scorer.
"""
import numpy as np
import torch

from framewitness.baselines import prepare_owner
from framewitness.restorer import make_pairs
from local_response import luma, normalized
from profile_response import (Registration, _envelope, fit_basis, make_profile,
                              readout, tile_differences)


READOUTS = ("gain", "direction", "tile", "rgb", "luma", "exclusive", "blocks",
            "neg_diff_l1", "center_l1", "modeldiff", "sac", "nfard", "cka", "mae", "cosine")


def joint(clean, bank, seed, mode="power", amplitude=20):
    """Use only local models to design six steps of a common last-frame probe."""
    if (mode not in ("power", "joint", "difference") or len(bank) != 2
            or any(len(family) != 5 for family in bank)):
        raise ValueError("Expected two local owners with four controls each")
    if any(m.training for family in bank for m in family):
        raise ValueError("Freeze the models")
    p, target = make_pairs(clean, None, "refresh", seed)
    x = (p[::2]*255).round()
    bound = torch.minimum(x, 255-x).clamp_max(amplitude)
    bound[:, :4] = 0
    delta = torch.zeros_like(x)
    trace = []
    for step in range(6):
        delta.requires_grad_()
        g = torch.zeros_like(delta)
        log = []
        for models in bank:
            if mode == "power" and step:
                grad, energy = _envelope(x, delta, models)
                # One squared RGB code level per tile in the unit-scale field.
                floor = (x.shape[-1]*x.shape[-2]//64)/(255.**2)
                scale = torch.as_tensor(1/(floor+energy), device=x.device, dtype=x.dtype)
                g += scale[:, None, None, None, None]*grad
                log.append(energy.tolist())
            else:
                for j, model in enumerate(models if mode == "difference" else models[:1]):
                    a, b = model(torch.cat((x+delta, x-delta))/255).chunk(2)
                    val = ((a-b)*target).sum()
                    u, = torch.autograd.grad(val, delta)
                    g += u if j == 0 else -.25*u
        if log:
            trace.append(log)
        if not torch.isfinite(g).all():
            raise FloatingPointError("Nonfinite joint gradient")
        delta = (delta+5*g.sign()).clamp(-bound, bound).detach()
    pairs = torch.stack((x+delta, x-delta), 1).flatten(0, 1)/255
    if not torch.equal(pairs[::2, :4], pairs[1::2, :4]) or delta.abs().max() > amplitude:
        raise ValueError("Prefix or radius mismatch")
    return pairs, target, trace


def design(clean, bank, seed, mode):
    """Generate interleaved queries, a carrier and optional optimization trace."""
    if mode in ("power", "joint", "difference"):
        return joint(clean, bank, seed, mode)
    if mode == "profile":
        return make_profile(clean, bank[0][0], bank[0][1:], seed)
    q, t = make_pairs(clean, bank[0][0], mode, seed)
    return q, t, []


def center_diff(y):
    return y[::2].astype(np.int16)-y[1::2]


def array(y):
    return y.reshape(len(y), -1)


class Library:
    """Two local hypotheses and eight matched controls with RGB8 center outputs.

    Each array has shape [2*N,H,W,3] with interleaved plus and minus queries.
    Passing compare=False omits the six whole-output readouts.
    """
    def __init__(self, references, controls, compare=True):
        if len(references) != 2 or len(controls) != 2 or any(len(v) != 4 for v in controls):
            raise ValueError("Incomplete reference library")
        self.signature = references[0].shape
        if any(v.shape != self.signature or v.dtype != np.uint8
               for v in (*references, *controls[0], *controls[1])):
            raise ValueError("Inconsistent centers")
        self.raw = references
        self.reg = [Registration(a, b) for a, b in zip(references, controls)]
        self.record = [r.record() for r in self.reg]
        self.projectors, self.rank, self.d, self.l, self.tiles = [], [], [], [], []
        for a, b in zip(references, controls):
            d = center_diff(a)
            self.d.append(d)
            self.l.append(luma(d))
            self.tiles.append(tile_differences(a))
            # The exclusive readout projects full-resolution luminance.
            # The gain and direction readouts use the 8 by 8 tile representation.
            side = [luma(center_diff(v)).reshape(len(d), -1) for v in b]
            u, _ = fit_basis(self.l[-1].reshape(len(d), -1), np.stack(side, -1))
            u[np.linalg.norm(u, axis=1) < 1e-6] = 0.
            self.projectors.append(u)
            if compare:
                self.rank.append(prepare_owner(array(a), np.stack([array(v) for v in b])))

    def score(self, y):
        """Compute two complete hypotheses and their metric-specific maxima."""
        if y.shape != self.signature or y.dtype != np.uint8:
            raise ValueError("Invalid observed centers")
        d = center_diff(y)
        z = luma(d)
        n = tile_differences(y)
        rows = []
        for j in range(2):
            ev = self.reg[j].moments(y)
            s = readout(self.record[j], ev)
            scores = {k: s[k] for k in ("gain", "direction", "tile")}
            vectors = dict(rgb=normalized(self.d[j], d), luma=normalized(self.l[j], z),
                           exclusive=normalized(self.projectors[j], z), blocks=normalized(self.tiles[j], n))
            for key, v in vectors.items():
                scores[key] = float(v.mean())
            scores["neg_diff_l1"] = -float(np.abs(self.d[j]-d).mean())
            scores["center_l1"] = -float(np.abs(self.raw[j].astype(np.int16)-y).mean())
            if self.rank:
                scores.update(self.rank[j](array(y)))
            rows.append(dict(scores=scores, vectors={k: v.tolist() for k, v in vectors.items()}, moments=ev))
        maximum = {k: max(h["scores"][k] for h in rows) for k in rows[0]["scores"]}
        return dict(hypotheses=rows, scores=maximum, energy=(d.astype(np.int64)**2).sum((1, 2, 3)).tolist())


def recognition(scores, owner, ids, keys=None):
    """Compare a positive and distinct negatives after blind scoring."""
    if not ids or len(set(ids)) != len(ids) or owner in ids:
        raise ValueError("Labels overlap or no negatives supplied")
    ref = scores[owner]["scores"]
    result = {}
    for k in (keys or ref):
        p = ref[k]
        neg = [scores[j]["scores"][k] for j in ids]
        if not np.isfinite([p, *neg]).all():
            raise ValueError("Nonfinite score")
        best = max(neg)
        result[k] = [sum(float(p > v)+.5*(p == v) for v in neg)/len(ids),
                     float(p >= best)/(1+neg.count(p)), p-best]
    return result
