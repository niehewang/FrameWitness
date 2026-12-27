"""Comparable observations, integer response moments and reconstruction quality."""

import numpy as np
import torch

from .baselines import zest_masks
from .delivery import cos, delta, encode
from .restorer import render


def video_seeds(index):
    """Return query, independent PSNR draw and mask seeds for a zero-based video.

    Index refers to the complete ordered collection of source videos. Reuse a
    video's query seed across probe designs and candidate models.
    """
    if not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError("expected a nonnegative video index")
    seed = 39143 + 101 * int(index)
    return seed, seed + 1, seed + 19


def observations(models, keys, q, channels):
    """Yield (QP, raw, delivered) dictionaries without permuting query order.

    The same queries go to each selected model. Groups of up to six models
    share an encoder process with an IDR at every five-frame clip boundary.
    For the raw channel both dictionaries reference the same arrays.
    """
    keys = tuple(keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("expected a nonempty sequence of distinct model keys")
    raw = {k: render(models[k], q) for k in keys}
    for qp in channels:
        if not qp:
            yield qp, raw, raw
            continue
        groups = {}
        for i in range(0, len(keys), 6):
            batch = keys[i:i + 6]
            clips = np.concatenate([raw[k] for k in batch])
            decoded, _ = encode(clips, qp)
            groups.update(zip(batch, np.split(decoded, len(batch))))
        yield qp, raw, groups


def observed_centers(data):
    """Flatten center RGB to [Q,3*H*W] with the channel index varying fastest."""
    return {k: v[:, 2].reshape(len(v), -1) for k, v in data.items()}


def similarity(ref, test, raw_target=None, observed_target=None):
    """Score interleaved center observations against a raw owner reference.

    ref and test are aligned uint8 [2*N,3*H*W] RGB rows. Signed differences
    are taken before any normalization. The returned integer moments support
    reconstruction of the pooled cosine as well as every per-pair cosine.

    Supply raw_target in [N,H,W,3] order for signed carrier transfer. This
    requires moving the target's channel axis from make_pairs to the end.
    observed_target accepts owner outputs after the candidate's delivery
    channel and produces separate channel-matched diagnostics.
    """
    ref, test = np.asarray(ref), np.asarray(test)
    if ref.shape != test.shape or ref.dtype != np.uint8 or test.dtype != np.uint8:
        raise ValueError("expected aligned uint8 center observations")
    a, b = delta(ref), delta(test)
    result = {
        "score": cos(a, b).tolist(),
        "ref2": (a * a).sum(1).astype(np.int64).tolist(),
        "test2": (b * b).sum(1).astype(np.int64).tolist(),
        "dot": (a * b).sum(1).astype(np.int64).tolist(),
        "neg_l1": -float(np.abs(a - b).mean()),
    }
    if raw_target is not None:
        if a.shape[1] % 3:
            raise ValueError("carrier transfer requires RGB observations")
        target = np.asarray(raw_target, dtype=np.float64).reshape(a.shape)
        result["transfer"] = ((target * b).sum(1) / (a.shape[1] // 3)).tolist()
    if observed_target is not None:
        matched = delta(observed_target)
        result["matched"] = cos(matched, b).tolist()
        result["matched_l1"] = -float(np.abs(matched - b).mean())
    return result


def masked(ordinary, seed, last=True):
    """Construct twelve masked queries from the first noisy clip of one video.

    The nine binary regions use nearest-neighbor expansion of a 3-by-3 grid.
    Hidden locations receive the spatial mean of each frame and channel. When
    last=True only the final frame is masked. Otherwise the mask spans time.
    Twelve calls match the budget of six signed pairs with different coverage.
    """
    masks = zest_masks(12, 9, seed)
    templ = torch.from_numpy(masks).to(ordinary).view(12, 1, 1, 3, 3)
    vis = torch.nn.functional.interpolate(
        templ.flatten(0, 1), size=ordinary.shape[-2:], mode="nearest"
    )[:, None]
    base = ordinary[:1]
    y = vis * base + (1 - vis) * base.mean((-2, -1), keepdim=True)
    if last:
        y[:, :4] = base[:, :4]
    return (255 * y).round() / 255, masks


def quality(models, clean, seed):
    """Per-window PSNR in dB before output quantization and delivery.

    All models receive one shared realization of clipped Gaussian noise with
    standard deviation 25/255. This draw is separate from probe generation.
    """
    gen = torch.Generator(device=clean.device).manual_seed(seed)
    noise = torch.randn(clean.shape, device=clean.device, generator=gen) * 25 / 255
    noisy = (clean + noise).clamp(0, 1)

    def psnr(pred):
        mse = ((pred.clamp(0, 1) - clean[:, 2]) ** 2).mean((1, 2, 3))
        return (-10 * torch.log10(mse)).tolist()

    with torch.no_grad():
        result = {"input": psnr(noisy[:, 2])}
        result.update({k: psnr(v(noisy)) for k, v in models.items()})
    return result
