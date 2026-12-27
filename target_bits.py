"""Low-budget RGB adaptation of FIT-ModelDiff.

Shao et al., FIT-Print: Toward False-Claim-Resistant Model Ownership
Verification via Targeted Fingerprint (2026), pp. 5612–5626.
Sec. III-C–E, Eqs. (6)–(14), Secs. IV-A and V-C. See THIRD_PARTY.md.
The response is cosine(original, perturbed) - cos(alpha). Eq. (9) maps a
zero margin to +1. Each bit needs two calls to the suspect.

Adaptations relative to the paper
* Use a five-frame input and its center RGB output instead of class vectors.
  Keep the first four frames fixed. Only the second clip changes, at frame 4.
* Use a preselected balanced 6- or 8-bit word (12 or 16 calls).
  These observations share content. No independent-bit false alarm claim,
  third-party registration, attack evaluation or ownership verdict is made.
* Optimize Eq. (6) on the differentiable owner alone with lambda=0. No Eq. (8)
  auxiliary models. Use a seeded one-gray-level start, six projected sign steps
  of five levels and the same symmetric feasible pixel box of radius 20.
  This replaces the paper's 300-epoch momentum SGD. No codec gradient.
* ORIGINAL retains cos(pi/8) and epsilon=.01. The optional development rule
  changes both explicitly. No threshold is estimated from the scored outputs.
* Rank by 1 - BER. An undefined cosine gets half credit in the fixed denominator.
  Constant responses and margin attainment are reported separately.
* Also report an output-displacement check derived for these RGB observations.
  The displacement condition is necessary for a negative bit.

No data loading, queries to services, or training occurs on import. The owner
must accept [K,5,3,H,W] floats in [0,1] and return [K,3,H,W] float tensors.
"""

from __future__ import annotations

import math
import operator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np


RADIUS = 20
STEPS = 6
STEP_SIZE = 5
_ORIGINAL_COS = math.cos(math.pi / 8)


@dataclass(frozen=True)
class BitRule:
    variant: str
    cos_bias: float
    epsilon: float

    def __post_init__(self):
        if self.variant not in ("original", "development"):
            raise ValueError("unknown bit rule")
        if not (0 < self.cos_bias < 1 and 0 < self.epsilon <= min(self.cos_bias, 1 - self.cos_bias)):
            raise ValueError("require finite, attainable RGB margins around the cosine bias")
        if self.variant == "original" and (self.cos_bias, self.epsilon) != (_ORIGINAL_COS, 0.01):
            raise ValueError("the original bias and margin are fixed")


ORIGINAL = BitRule("original", _ORIGINAL_COS, 0.01)


def development_rule(cos_bias, epsilon):
    """Pass a previously fixed threshold and margin. Never fit to a test bank."""
    return BitRule("development", float(cos_bias), float(epsilon))


def from_development_medians(d0, d1):
    """Optional rule from two supplied, disjoint-development medians of 1-cos."""
    if not 0 <= d0 < d1 <= 1:
        raise ValueError("unseparated or invalid development medians")
    return development_rule(1 - (d0 + d1) / 2, (d1 - d0) / 4)


def _seed(value):
    n = operator.index(value)
    if isinstance(value, (bool, np.bool_)) or not 0 <= n < 2**64:
        raise ValueError("expected a nonnegative integer seed below 2**64")
    return n


def _rng(seed, stream):
    # Distinct streams even if the caller supplies identical numeric seeds.
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([_seed(seed), stream])))


def register(k, *, target_seed, rule=ORIGINAL):
    """Freeze target bits before generating any inputs. Return a JSON-ready record."""
    k = operator.index(k)
    if k not in (6, 8) or not isinstance(rule, BitRule):
        raise ValueError("expected 6 or 8 target bits and a BitRule")
    bits = _rng(target_seed, 0).permutation([1, -1] * (k // 2))
    return {
        "rule": asdict(rule),
        "target_seed": _seed(target_seed),
        "target": bits.tolist(),
        "pairs": k,
        "candidate_calls": 2 * k,
    }


def _decode_registration(record):
    rule = BitRule(**record["rule"])
    expected = register(record["pairs"], target_seed=record["target_seed"], rule=rule)
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError("inconsistent target registration")
    return np.asarray(expected["target"]), rule


def _nullable(values, valid):
    return [float(v) if keep else None for v, keep in zip(values, valid)]


def score(centers, registration):
    """Read the suspect's own paired centers [2*K,D] in their registered order.

    Rows at even indices are original. Odd rows are last-frame interventions.
    Input is uint8 or float in [0,1]. Each pair yields one bit. The margin rate
    describes the observed hinge condition, not theoretical attainability.
    Undefined pairs have bit 0, contribute half an error and do not count as
    hits or margin successes. All rates keep the full indicated denominator.
    A negative bit needs ||b-a||/||a|| > sin(alpha). Passing this check alone
    does not suffice, since a pure change of brightness preserves the cosine.
    """
    target, rule = _decode_registration(registration)
    x = np.asarray(centers)
    if x.ndim != 2 or x.shape[0] != 2 * len(target) or x.shape[1] < 1:
        raise ValueError("expected registered [2*K,D] observations")
    if x.dtype != np.uint8 and (x.dtype.kind != "f" or not (x.min() >= 0 and x.max() <= 1)):
        raise ValueError("expected uint8 or finite unit-scale floating RGB")
    a, b = x[::2].astype(np.float64), x[1::2].astype(np.float64)
    ref_norm = np.linalg.norm(a, axis=1)
    norms = ref_norm * np.linalg.norm(b, axis=1)
    valid = norms > 0
    c = np.divide((a * b).sum(axis=1), norms, where=valid, out=np.zeros_like(norms))
    c = np.clip(c, 0, 1)
    unchanged = np.all(a == b, axis=1)
    c[valid & unchanged] = 1.0
    shifted = c - rule.cos_bias
    relative = np.divide(np.linalg.norm(b - a, axis=1), ref_norm, where=valid, out=np.zeros_like(norms))
    gate = math.sqrt(1 - rule.cos_bias**2)
    predicted = np.where(valid, np.where(shifted >= 0, 1, -1), 0)
    correct = (predicted == target) & valid
    attained = valid & (target * shifted >= rule.epsilon)
    errors = np.where(valid, (~correct).astype(np.float64), 0.5)
    ber = float(errors.mean())
    unique = np.unique(predicted[valid])
    constant = int(unique[0]) if len(unique) == 1 else None
    return {
        "score": 1.0 - ber,
        "ber": ber,
        "cosine": _nullable(c, valid),
        "shifted": _nullable(shifted, valid),
        "bits": predicted.tolist(),
        "relative_displacement": _nullable(relative, valid),
        "negative_distance_gate": gate,
        "negative_distance_gate_fraction": float((relative[target == -1] > gate).mean()),
        "error_by_bit": errors.tolist(),
        "valid_count": int(valid.sum()),
        "undefined_count": int((~valid).sum()),
        "unchanged_count": int(unchanged.sum()),
        "constant_valid_bit": constant,
        "constant_word": bool(constant is not None and valid.all()),
        "hit_fraction": float(correct.mean()),
        "positive_hit_fraction": float(correct[target == 1].mean()),
        "negative_hit_fraction": float(correct[target == -1].mean()),
        "margin_fraction": float(attained.mean()),
        "positive_margin_fraction": float(attained[target == 1].mean()),
        "negative_margin_fraction": float(attained[target == -1].mean()),
    }


@contextmanager
def _evaluating(owner):
    # Preserve mixed eval/training flags, including frozen constituent modules.
    modes = [(m, m.training) for m in owner.modules()] if hasattr(owner, "modules") else []
    try:
        if modes:
            owner.eval()
        yield
    finally:
        for module, state in modes:
            module.training = state


def _anchors(base):
    import torch

    if (
        not torch.is_tensor(base)
        or base.ndim != 5
        or base.shape[0] not in (6, 8)
        or tuple(base.shape[1:3]) != (5, 3)
        or min(base.shape[-2:]) < 1
    ):
        raise ValueError("expected [6 or 8,5,3,H,W] pre-noised anchors")
    if base.dtype == torch.uint8:
        return base.detach().float()
    if base.dtype not in (torch.float32, torch.float64):
        raise TypeError("expected uint8 or float32/64")
    x = base.detach() * 255
    pixels = x.round()
    if not ((x >= 0).all() and (x <= 255).all() and (x - pixels).abs().max() <= 2e-5):
        raise ValueError("supply unit-scale anchors on the 8-bit grid")
    return pixels


def _outputs(owner, clips):
    import torch

    out = owner(clips)
    if (
        not torch.is_tensor(out)
        or out.shape != clips[:, 2].shape
        or out.device != clips.device
        or not out.is_floating_point()
    ):
        raise ValueError("owner must return [K,3,H,W] floats on the input device")
    return out.flatten(1).double()


def _cosine(a, b):
    import torch

    # The normalized-distance identity is stable near +1, where a weak
    # temporal component can otherwise disappear on float32 subtraction.
    an = torch.linalg.vector_norm(a, dim=1, keepdim=True)
    bn = torch.linalg.vector_norm(b, dim=1, keepdim=True)
    valid = ((an > 0) & (bn > 0)).flatten()
    u = a / torch.where(an > 0, an, torch.ones_like(an))
    v = b / torch.where(bn > 0, bn, torch.ones_like(bn))
    return 1 - 0.5 * (u - v).square().sum(dim=1), valid


def make_pairs(base, owner, *, target_seed, start_seed, rule=ORIGINAL):
    """Return (interleaved clips, JSON-ready registration). No additional noise.

    For a pixel-pinned window with no feasible nonzero perturbation, retain the
    unchanged pair and its bit. The per-pair mutable fraction indicates this.
    Initial/final cosines and owner margins refer to continuous, unclipped
    owner outputs. Use score() on decoded centers for each actual readout.
    No source predictions or gradients from other candidates are required.
    """
    import torch

    if torch.is_inference_mode_enabled():
        raise ValueError("owner input gradients require inference_mode off")
    pixels = _anchors(base)
    k = len(pixels)
    reg = register(k, target_seed=target_seed, rule=rule)
    bits = torch.as_tensor(reg["target"], dtype=torch.float64, device=pixels.device)
    anchor = pixels / 255
    last = pixels[:, 4]
    bound = torch.minimum(last, 255 - last).clamp_max(RADIUS)
    start = _rng(start_seed, 1).integers(0, 2, size=tuple(last.shape), dtype=np.int8) * 2 - 1
    perturb = torch.from_numpy(start).to(last) * (bound > 0)
    initial = perturb.clone()

    def intervene(r):
        return torch.cat((anchor[:, :4], ((last + r) / 255).unsqueeze(1)), dim=1)

    with _evaluating(owner), torch.enable_grad():
        with torch.no_grad():
            reference = _outputs(owner, anchor)
        sane = torch.isfinite(reference).all()
        for j in range(STEPS):
            r = perturb.detach().requires_grad_(True)
            changed = _outputs(owner, intervene(r))
            cosine, valid = _cosine(reference, changed)
            if j == 0:
                init_c, init_ok = cosine.detach(), valid.detach()
            hinge = torch.relu(rule.epsilon - bits * (cosine - rule.cos_bias))
            # A spatial-only or constant owner can have a zero input derivative.
            objective = torch.where(valid, hinge, torch.zeros_like(hinge)).sum() + 0 * r.sum()
            (grad,) = torch.autograd.grad(objective, r)
            sane = sane & torch.isfinite(changed).all() & torch.isfinite(grad).all()
            perturb = (r.detach() - STEP_SIZE * grad.sign()).clamp(-bound, bound)
        with torch.no_grad():
            second = intervene(perturb)
            final = _outputs(owner, second)
            final_c, final_ok = _cosine(reference, final)
    if not (sane & torch.isfinite(final).all()):
        raise ValueError("nonfinite owner outputs or gradients")
    pairs = torch.stack((anchor, second), 1).flatten(0, 1)
    # All steps are in integer gray levels. Never round the original clips again.
    reg.update(
        {
            "start_seed": _seed(start_seed),
            "iterations": STEPS,
            "step_levels": STEP_SIZE,
            "radius_levels": RADIUS,
            "owner_forward_batches": STEPS + 2,
            "owner_backward_batches": STEPS,
            "owner_forward_clips": k * (STEPS + 2),
            "mutable_fraction": (bound > 0).double().flatten(1).mean(1).tolist(),
            "mutable_pair_fraction": float((bound > 0).flatten(1).any(1).double().mean().item()),
            "initial_linf": initial.abs().flatten(1).amax(1).tolist(),
            "pair_linf": perturb.abs().flatten(1).amax(1).tolist(),
            "pair_l2": torch.linalg.vector_norm(perturb.double().flatten(1), dim=1).tolist(),
            "initial_cosine": _nullable(init_c.tolist(), init_ok.tolist()),
            "final_cosine": _nullable(final_c.tolist(), final_ok.tolist()),
            "owner_margin_fraction": float(
                (final_ok & (bits * (final_c - rule.cos_bias) >= rule.epsilon)).double().mean().item()
            ),
        }
    )
    return pairs, reg
