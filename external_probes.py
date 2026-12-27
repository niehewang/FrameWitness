"""Independent video query generators for two adapted fingerprint readouts.

Both take eight noisy uint8 clips and return 16 float32 clips on the same
device, plus finite JSON diagnostics. A query is one complete five-frame
clip. Neither function touches the candidate, codec or calibration models.

SAC-m follows Guan et al., NeurIPS 2022, Eq. (8) and the authors' cut_mix.py.
ModelDiff follows Li et al., ISSTA 2021, Eqs. (1)-(2), with a local white-box
owner. The video designs use a reduced query budget.
"""

import operator

import numpy as np
import torch


_SHAPE = (8, 5, 3, 128, 128)
_LAMBDA = 0.5
_STEPS = 6
_STEP = 5
_RADIUS = 20


def _setup(anchors, seed, stream):
    if not isinstance(anchors, torch.Tensor) or anchors.dtype != torch.uint8:
        raise TypeError("anchors must be a torch.uint8 tensor")
    if tuple(anchors.shape) != _SHAPE:
        raise ValueError("expected eight noisy [5,3,128,128] clips")
    if isinstance(seed, (bool, np.bool_)):
        raise TypeError("seed must be an integer")
    seed = operator.index(seed)
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be in [0, 2**64)")
    # Keep both generators independent of ambient torch and NumPy RNG state.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))
    return seed, rng


def _change(left, right):
    """Per-clip statistics in RGB code levels, across all five frames."""
    delta = (left.to(torch.int16) - right.to(torch.int16)).abs().flatten(1)
    squared_norm = delta.double().square().sum(1)
    return {
        "linf": delta.amax(1).tolist(),
        "l2": squared_norm.sqrt().tolist(),
        "changed_fraction": (delta != 0).double().mean(1).tolist(),
    }


def _pack(anchors, probes, diagnostics):
    # Both inputs are uint8 here. Never subtract two uint8 tensors directly.
    paired = _change(probes[0::2], probes[1::2])
    diagnostics.update(
        candidate_calls=len(probes),
        pair_linf=paired["linf"],
        pair_l2=paired["l2"],
        pair_changed_fraction=paired["changed_fraction"],
        from_anchor=_change(anchors.repeat_interleave(2, dim=0), probes),
    )
    return probes.to(torch.float32).div_(255).contiguous(), diagnostics


def _cutmix_round(rng, number, height, width):
    # The authors' image script samples a batch-wide, corner-centered box
    # of nominal side fraction 0.2. Each edge is clipped to image bounds.
    # Excluding fixed points prevents unmodified self-mixes in a small batch.
    indices = np.arange(number)
    donors = rng.permutation(number)
    while (donors == indices).any():
        donors = rng.permutation(number)

    def extent(size):
        candidates = np.arange(size)
        border = (6 * candidates <= size) | (6 * candidates >= 5 * size)
        center = int(rng.choice(candidates[border]))
        radius = int(size * 0.2) // 2
        return max(center - radius, 0), min(center + radius, size)

    return donors.tolist(), (*extent(height), *extent(width))


def cutmix(anchors, seed):
    """Generate two rounds of eight SAC-m mixtures.

    Two independent draws of a box and a deranged donor permutation each
    give eight samples. The same box and donor apply to every frame of a clip.
    Spatial transpose implements the paper's optional x^T transform. Boxes
    refer to [top,bottom,left,right] BEFORE transpose, upper bounds exclusive.
    Use all 16 centers for the full SAC Gram. Do not assume a fixed prefix.
    """
    seed, rng = _setup(anchors, seed, 0)
    n, _, _, h, w = anchors.shape
    rounds, batches = [], []
    for _ in range(2):
        donors, box = _cutmix_round(rng, n, h, w)
        top, bottom, left, right = box
        donor = torch.tensor(donors, device=anchors.device, dtype=torch.long)
        mixed = anchors.clone()
        patch = anchors[..., top:bottom, left:right]
        mixed[..., top:bottom, left:right] = patch.index_select(0, donor)
        batches.append(mixed)
        rounds.append(
            {
                "donor_indices": donors,
                "box_tblr": list(box),
                "area_fraction": (bottom - top) * (right - left) / (h * w),
                "before_transpose": _change(anchors, mixed),
            }
        )
    q = torch.stack(batches, 1).flatten(0, 1).transpose(-1, -2).contiguous()
    return _pack(
        anchors,
        q,
        {
            "method": "sac_m_rgb",
            "seed": seed,
            "layout": "interleaved_mix0_mix1",
            "spatial_transpose": True,
            "rounds": rounds,
            "owner_forward_clips": 0,
            "owner_backward_clips": 0,
        },
    )


def _response(owner, x):
    y = owner(x)
    if (
        not isinstance(y, torch.Tensor)
        or y.shape != x[:, 2].shape
        or y.device != x.device
        or y.dtype != torch.float32
    ):
        raise ValueError("expected matching float32 [8,3,128,128] center outputs")
    if not torch.isfinite(y).all():
        raise FloatingPointError("non-finite owner output")
    # The differentiable owner returns the unrounded center, not RGB8 frames.
    # Detach and clone the reference in the caller before the next owner call.
    return y.flatten(1)


def _objective(ref, out):
    # Mean over all ordered output pairs, including the zero diagonal.
    divergence = torch.linalg.vector_norm(out - ref, dim=1).mean()
    distances = torch.linalg.vector_norm(out[:, None, :] - out[None, :, :], dim=2)
    diversity = distances.mean()
    total = divergence + _LAMBDA * diversity
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite ModelDiff objective")
    return total, divergence, diversity


def modeldiff(anchors, owner, seed):
    """Optimize Eq. (1) directly on continuous owner RGB, one-sided last frame.

    Six projected sign-ascent steps replace the classification-specific
    solver. Use interleaved original/intervention centers for the DDV cosine.
    The score is computed separately on the returned RGB8 observations. The
    owner must be in evaluation mode. No parameter gradients are accumulated.
    """
    seed, rng = _setup(anchors, seed, 1)
    if not callable(owner) or getattr(owner, "training", False):
        raise ValueError("an evaluation-mode owner is required")
    if isinstance(owner, torch.nn.Module) and any(m.training for m in owner.modules()):
        raise ValueError("all owner submodules must be in evaluation mode")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("ModelDiff needs input autograd outside inference mode")
    x = anchors.to(torch.float32) / 255
    last = anchors[:, -1].to(torch.float32)
    bound = torch.minimum(last, 255 - last).clamp_max(_RADIUS)
    signs = rng.integers(0, 2, size=tuple(last.shape), dtype=np.int8) * 2 - 1
    delta = torch.from_numpy(signs).to(last) * (bound > 0)
    initial_linf = delta.abs().flatten(1).amax(1).tolist()

    def intervene(r):
        return torch.cat((x[:, :-1], ((last + r) / 255).unsqueeze(1)), dim=1)

    with torch.no_grad():
        ref = _response(owner, x).detach().clone()
    objectives = []
    active = torch.zeros(len(x), dtype=torch.int64, device=x.device)
    with torch.enable_grad():
        for _ in range(_STEPS):
            r = delta.detach().requires_grad_(True)
            terms = _objective(ref, _response(owner, intervene(r)))
            objectives.append(torch.stack(terms).detach())
            # An owner may ignore the last frame, or even return a constant.
            (grad,) = torch.autograd.grad(terms[0] + 0 * r.sum(), r)
            if not torch.isfinite(grad).all():
                raise FloatingPointError("non-finite ModelDiff input gradient")
            active += (grad != 0).flatten(1).any(1).long()
            delta = (r + _STEP * grad.sign()).clamp(-bound, bound).detach()
    with torch.no_grad():
        second = anchors.clone()
        second[:, -1] = (last + delta).to(torch.uint8)
        final = _response(owner, second.to(torch.float32) / 255)
        objectives.append(torch.stack(_objective(ref, final)))
    history = torch.stack(objectives).tolist()
    q = torch.stack((anchors, second), 1).flatten(0, 1)
    return _pack(
        anchors,
        q,
        {
            "method": "modeldiff_rgb",
            "seed": seed,
            "layout": "interleaved_original_intervention",
            "lambda": _LAMBDA,
            "iterations": _STEPS,
            "step_levels": _STEP,
            "radius_levels": _RADIUS,
            "initial_linf": initial_linf,
            "active_gradient_steps": active.tolist(),
            "history": [{"objective": a, "divergence": b, "diversity": c} for a, b, c in history],
            "owner_forward_batches": _STEPS + 2,
            "owner_backward_batches": _STEPS,
            "owner_forward_clips": len(x) * (_STEPS + 2),
            "owner_backward_clips": len(x) * _STEPS,
        },
    )
