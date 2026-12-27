"""Finite-query adaptations with independent generation, always registered before service access."""

import numpy as np
import torch
from external_probes import modeldiff, cutmix, _change
import target_bits as tb
from bit_calibration import calibrate, pulse_diagnostic
from holdout_ledger import per_group, digest
from framewitness.baselines import zest_masks, zest_similarity, prepare_owner
from framewitness.restorer import make_pairs

SHARED = ("natural", "mixed", "masks")
SPECIFIC = ("dispersion", "bits", "adjusted")


def anchors(x, seed):
    a, _ = make_pairs(x, None, "refresh", seed)
    return (a[::2] * 255).round().byte().contiguous()


def fit_dev(dev, heads):
    base = anchors(dev, 939201)
    rule, diag = calibrate(
        base, {j: heads[j] for j in range(4)}, start_seed=413706, source_ids=tuple(range(8))
    )
    diag.update(input_digest=digest(base.cpu().numpy()), noise_seed=939201)
    return rule, diag


def create(name, n, x, owner=None, rule=None):
    if (name in SHARED and owner is not None) or (name in SPECIFIC and owner is None):
        raise ValueError("Incorrect owner dependence")
    if (
        x.shape != (8, 5, 3, 128, 128)
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError("Expected eight 128-square RGB video windows in unit range")
    base = anchors(x, per_group(n))
    seed = 87001 + 17 * n
    if name == "natural":
        b = anchors(x, seed)
        q = torch.stack([base, b], dim=1).flatten(0, 1).float() / 255
        meta = dict(second_seed=seed)
    elif name == "mixed":
        q, meta = cutmix(base, seed)
    elif name == "masks":
        # Use only the first clip per group as the local neighborhood center.
        for inc in range(32):
            d = zest_masks(16, 9, seed + inc)
            if np.linalg.matrix_rank(np.column_stack([np.ones(16), d])) == 10:
                break
        else:
            raise ValueError("no identifiable mask design")
        r = base[:1].expand(16, -1, -1, -1, -1).clone()
        u = torch.arange(r.shape[-1], device=r.device) * 3 // r.shape[-1]
        grid = u[:, None] * 3 + u[None, :]
        keep = torch.as_tensor(d, device=r.device)[:, grid]
        r[:, 4] *= keep[:, None]
        q = r.float() / 255
        meta = dict(seed=seed + inc, masks=d.tolist(), index=0, rank=10)
    elif name == "dispersion":
        q, meta = modeldiff(base, owner, seed)
    elif name in ("bits", "adjusted"):
        b = tb.ORIGINAL if name == "bits" else rule
        if b is None:
            raise ValueError("missing frozen development rule")
        q, meta = tb.make_pairs(base, owner, target_seed=seed, start_seed=seed + 1, rule=b)
        meta["leakage"] = pulse_diagnostic(q, meta)
    else:
        raise ValueError(name)
    codes = (q * 255).round().byte()
    if tuple(q.shape) != (16, 5, 3, 128, 128) or not torch.equal(q, codes.float() / 255):
        raise ValueError("grid")
    if name in SPECIFIC:
        if not torch.equal(codes[::2], base) or not torch.equal(codes[1::2, :4], base[:, :4]):
            raise ValueError("identity")
    if name == "masks" and not torch.equal(codes[0], base[0]):
        raise ValueError("anchor index")
    ref = base[:1].expand(16, -1, -1, -1, -1) if name == "masks" else base.repeat_interleave(2, 0)
    record = dict(
        name=name,
        n=n,
        input_seed=per_group(n),
        anchor=digest(base.cpu().numpy()),
        query=digest(codes.cpu().numpy()),
        metadata=meta,
        amplitude=_change(ref, codes),
        paired=_change(codes[::2], codes[1::2]),
    )
    return q, record


def vector(x):
    if x.ndim != 5 or x.shape[:2] != (16, 5) or x.shape[-1] != 3 or not x.size or x.dtype != np.uint8:
        raise ValueError("observation")
    return x[:, 2].reshape(16, -1)


def finalize(record, local):
    """local holds two groups of five rendered RGB8 volumes (owner, controls)."""
    if len(local) != 2 or any(len(g) != 5 for g in local):
        raise ValueError("Expected two local owners with four controls per front")
    name = record["name"]
    info = record["metadata"]
    if name in ("bits", "adjusted"):

        def read(y):
            return tb.score(vector(y), info)

        return read
    reads = []
    for group in local:
        a, *r = map(vector, group)
        if name == "masks":
            # Zero-only templates or zero control distance are handled explicitly.
            masks = np.array(info["masks"])

            def reader(a, r):
                def one(z, ridge):
                    return zest_similarity(masks, a, z, ridge)

                dist = np.mean([1.0 - one(z, 0.0) for z in r])

                def read(v):
                    z = one(v, 0.0)
                    return dict(
                        zest=z,
                        zest_ridge=one(v, 1.0),
                        relative=(z - 1) / dist if dist > 1e-12 else None,
                        scale=float(dist),
                    )

                return read

            reads.append(reader(a, r))
        else:
            reads.append(prepare_owner(a, np.stack(r)))

    def score(y):
        b = vector(y)
        obs = [f(b) for f in reads]
        if name == "dispersion":
            keys = ("modeldiff", "mae")
        elif name == "mixed":
            keys = ("sac", "mae")
        elif name == "natural":
            keys = ("nfard", "sac", "cka", "mae", "cosine")
        else:
            keys = ("zest", "zest_ridge", "relative", "scale")
        return [{k: r[k] for k in keys} for r in obs]

    return score
