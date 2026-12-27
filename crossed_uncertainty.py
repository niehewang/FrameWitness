"""Fixed-owner uncertainty for complete panels crossed with held-out heads.

Inputs contain already evaluated rates, binary decisions or half-tie wins.
Calibration and model fitting take place outside this module. Reuse the same
seed, number of replicates and panel ordering for every paired contrast.
"""

from __future__ import annotations

import numpy as np


N_BOOT = 20_000
SEED = 20261226
NEGATIVE_IDS = tuple(range(16, 28))
_SHAPES = ((16, 4), (16, 4, 12))


def _integer(value, name, minimum):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _rates(x, name):
    if np.ma.isMaskedArray(x):
        raise ValueError(f"{name} must contain all design cells")
    a = np.asarray(x)
    if a.shape not in _SHAPES or a.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a real [16,4] or [16,4,12] array")
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError(f"{name} rates must be finite and in [0,1]")
    return a.astype(np.float64, copy=False)


def _column_order(ndim, negative_ids):
    if ndim == 2:
        if negative_ids is not None:
            raise ValueError("sensitivity has no negative-model dimension")
        return None
    if negative_ids is None:
        return np.arange(12)
    if np.ma.isMaskedArray(negative_ids):
        raise ValueError("masked model IDs")
    ids = np.asarray(negative_ids)
    if ids.shape != (12,) or ids.dtype.kind not in "iu" or not np.array_equal(np.sort(ids), NEGATIVE_IDS):
        raise ValueError("negative_ids must be a permutation of original IDs 16..27")
    return np.argsort(ids)


def _counts(indices, width):
    """One multiplicity vector per row, without pooling across replicates."""
    offsets = width * np.arange(len(indices), dtype=np.int64)[:, None]
    bins = np.bincount((indices + offsets).ravel(), minlength=width * len(indices))
    return bins.reshape(-1, width)


def resample_counts(*, n_boot=N_BOOT, seed=SEED):
    """Return joint integer counts [B,16] and [B,12] in canonical order.

    Each replicate draws 16 panel IDs, 6 even-trained model IDs and 6
    odd-trained model IDs. A model draw spans all panels and all four owners.
    The same multiplicities apply to both deployments of each model.
    """
    n_boot = _integer(n_boot, "n_boot", 10_000)
    seed = _integer(seed, "seed", 0)
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = rng.integers(16, size=(n_boot, 16), dtype=np.int64)
    ranks = rng.integers(6, size=(n_boot, 2, 6), dtype=np.int64)
    models = 2 * ranks + np.arange(2, dtype=np.int64)[None, :, None]
    return _counts(groups, 16), _counts(models.reshape(n_boot, 12), 12)


def _replicates(x, groups, models):
    """Cartesian product of panel and model multiplicities, owners fixed."""
    if x.ndim == 2:
        return np.einsum("bg,go->bo", groups, x) / 16
    by_model = np.einsum("bg,goj->boj", groups, x)
    return np.einsum("boj,bj->bo", by_model, models) / (16 * 12)


def _summarize(x, groups, models):
    point = x.mean(axis=0) if x.ndim == 2 else x.mean(axis=(0, 2))
    draws = _replicates(x, groups, models)
    point = np.append(point, point.mean())
    draws = np.column_stack((draws, draws.mean(axis=1)))
    # NumPy's default quantile rule is linear interpolation.
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    spread = np.ptp(draws, axis=0)
    stats = [
        dict(
            estimate=float(point[i]),
            low=float(low[i]),
            high=float(high[i]),
            constant_resamples=bool(spread[i] == 0),
        )
        for i in range(5)
    ]
    return dict(overall=stats[-1], by_owner=stats[:4])


def crossed_interval(values, baseline=None, *, negative_ids=None, n_boot=N_BOOT, seed=SEED):
    """Summarize one fixed condition, optionally against a matched baseline.

    The order is panel, owner, and (if present) held-out head. Both arrays
    must use the very same ordering. The default third axis is 16 through
    27 in ascending order. A common permutation may be given explicitly.
    The 2-D case resamples panels alone. The 3-D case crosses panels with
    model draws stratified by original training front. No owner, calibration
    draw, deployment, frame or window is independently resampled.

    Returns a JSON-ready dict with primary and, if provided, baseline and
    difference (primary minus baseline) summaries. Each includes overall
    and by_owner[0..3] point estimates and 95% percentile limits. These
    are conditional, pointwise summaries with no finite-sample coverage
    guarantee. Counts of abstentions must be reported separately.
    """
    x = _rates(values, "values")
    y = None if baseline is None else _rates(baseline, "baseline")
    if y is not None and y.shape != x.shape:
        raise ValueError("paired arrays must have the same shape")
    order = _column_order(x.ndim, negative_ids)
    if order is not None:
        x = np.take(x, order, axis=2)
        if y is not None:
            y = np.take(y, order, axis=2)
    groups, models = resample_counts(n_boot=n_boot, seed=seed)
    result = dict(
        n_boot=int(n_boot),
        seed=int(seed),
        level=0.95,
        shape=list(x.shape),
        owners=list(range(4)),
        negative_ids=list(NEGATIVE_IDS) if x.ndim == 3 else None,
        primary=_summarize(x, groups, models),
    )
    if y is not None:
        result["baseline"] = _summarize(y, groups, models)
        result["difference"] = _summarize(x - y, groups, models)
    return result
