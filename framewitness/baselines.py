"""Similarity scores for registered pairs of black-box RGB video outputs.

These are fixed-query adaptations of the published readouts, not the original
classification query generators. Rows 2*i and 2*i+1 form a matched pair. All
scores increase with similarity. These implementations operate on aligned
outputs from video models. The published methods use different query spaces.

ModelDiff, Li et al. (2021)
https://yuanchun-li.github.io/static/files/ISSTA21_ModelDiff.pdf
SAC, Guan et al. (2022)
https://proceedings.neurips.cc/paper_files/paper/2022/file/ed189de2611f200bd4c2ab30c576e99e-Paper-Conference.pdf
NFARD, Luan et al. (2025)
https://doi.org/10.1109/TNNLS.2025.3578664
Zest, Jia et al. (2022)
https://openreview.net/pdf?id=OUz_9TiTv9j
Linear CKA, Kornblith et al. (2019)
https://proceedings.mlr.press/v97/kornblith19a

"""

from __future__ import annotations

import operator
import numpy as np


def _rgb(value, name):
    a = np.asarray(value)
    if a.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if a.dtype == np.uint8:
        return a.astype(np.float64) / 255.0
    if not np.issubdtype(a.dtype, np.floating):
        raise TypeError(f"{name} requires uint8 or floating RGB values")
    # np.min/max propagate NaN. An invalid array must not enter the ranking.
    if not (a.min() >= 0.0 and a.max() <= 1.0):
        raise ValueError(f"{name} must contain finite values in [0,1]")
    return np.asarray(a, dtype=np.float64)


def _dot(x, y):
    return float(np.einsum("i,i->", x.ravel(), y.ravel()))


def _cos(x, y):
    # An unobservable signature gives no directional evidence, even if both
    # signatures are zero. This is important for framewise operators.
    scale = np.sqrt(_dot(x, x)) * np.sqrt(_dot(y, y))
    return float(np.clip(_dot(x, y) / scale, -1, 1)) if scale else 0.0


def _unit_rows(x):
    norms = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def _ddv(u):
    # ModelDiff (Li et al., ISSTA 2021), definition 2. For two unit rows,
    # 1 - cos(x,y) = 0.5 ||u-v||^2, stable for nearly identical video frames.
    # A black row is left at the origin, giving distance 0 to another black
    # row and 1 to a nonzero row.
    a, b = u[0::2], u[1::2]
    diff = a - b
    d = 0.5 * np.einsum("ij,ij->i", diff, diff)
    d[np.logical_xor(a.any(axis=1), b.any(axis=1))] = 1.0
    d[d < 64.0 * np.finfo(float).eps ** 2] = 0.0
    return d


def _centered_gram(x):
    # Center observations (rows) before the linear kernel, Kornblith et al.,
    # ICML 2019. A constant output must yield an exactly zero Gram matrix.
    z = x - x[:1]
    z -= z.mean(axis=0, keepdims=True)
    return z @ z.T


def _nf_distances(a, b):
    # NFARD (Luan et al., IEEE TNNLS 2025), Eqs. (4)-(6) adapted to
    # directly returned, aligned RGB coordinates instead of log probabilities.
    delta = a - b
    ed = np.sqrt(np.einsum("ij,ij->j", delta, delta)).mean()
    aa = np.einsum("ij,ij->j", a, a)
    bb = np.einsum("ij,ij->j", b, b)
    ab = np.einsum("ij,ij->j", a, b)
    norm = np.sqrt(aa) * np.sqrt(bb)
    sim = np.divide(ab, norm, out=np.zeros_like(ab), where=norm > 0)
    sim[(aa == 0) & (bb == 0)] = 1.0
    cd = np.clip(1.0 - sim, 0.0, 1.0).mean()
    return np.array([ed, cd])


def _nf_score(ref_distances, test_distance):
    # NFARD Eqs. (7)-(8): include this suspect in the order statistics only.
    # Never pool different test suspects into the same calibration set.
    distances = np.vstack((ref_distances, test_distance))
    q1, median, q3 = np.quantile(distances, (0.25, 0.50, 0.75), axis=0)
    tau = median - 0.85 * (q3 - q1) - test_distance
    return float(tau[0] + 120.0 * tau[1])


def prepare_owner(owner, calibration):
    """Cache one owner's signatures for repeated comparisons on one query set.

    owner is [Q,D], calibration is [K,Q,D] with K>=1 independent controls.
    Returns a function of suspect [Q,D]. Use the same registered probes, row
    order and output coordinates for every model. Rebuild if the probes change.
    """
    a = _rgb(owner, "owner").copy()
    if a.ndim != 2 or a.shape[0] % 2:
        raise ValueError("owner must have shape [Q,D], Q positive and even")
    controls = np.asarray(calibration)
    if controls.ndim != 3 or controls.shape[1:] != a.shape or not len(controls):
        raise ValueError("calibration must have shape [K,Q,D], K >= 1")
    refs = np.stack([_nf_distances(a, _rgb(r, "calibration")) for r in controls])
    u = _unit_rows(a)
    ddv, gram, centered = _ddv(u), u @ u.T, _centered_gram(a)

    def score(suspect):
        b = _rgb(suspect, "suspect")
        if b.shape != a.shape:
            raise ValueError("suspect and owner must have identical shapes")
        v = _unit_rows(b)
        # SAC (Guan et al., NeurIPS 2022), Eqs. (2),(4): mean absolute
        # difference of full query cosine matrices. Negate for ranking.
        return {
            "modeldiff": _cos(ddv, _ddv(v)),
            "sac": -float(np.abs(gram - v @ v.T).mean()),
            "nfard": _nf_score(refs, _nf_distances(a, b)),
            "cka": _cos(centered, _centered_gram(b)),
            "mae": -float(np.abs(a - b).mean()),
            "cosine": float(np.clip(_dot(u, v) / len(u), 0, 1)),
        }

    return score


def compare(owner, suspect, calibration):
    """Return six scalar similarities on the same paired video observations."""
    return prepare_owner(owner, calibration)(suspect)


def zest_masks(n_masks, n_regions, seed):
    """Return unique binary region masks [M,P], starting with all regions on.

    Reuse exactly the same design for both services. A one indicates a visible
    region. For video, a region can be a tube of corresponding spatial blocks
    on neighboring frames. The caller must apply the masks and query each model.
    """
    m, p = operator.index(n_masks), operator.index(n_regions)
    if m < 2 or p < 1 or (m - 1).bit_length() > p:
        raise ValueError("require 2 <= n_masks <= 2**n_regions and n_regions >= 1")
    rng = np.random.default_rng(operator.index(seed))
    masks = np.ones((m, p), dtype=np.uint8)
    seen = {masks[0].tobytes()}
    idx = 1
    while idx < m:
        row = rng.integers(0, 2, size=p, dtype=np.uint8)
        key = row.tobytes()
        if key not in seen:
            masks[idx] = row
            seen.add(key)
            idx += 1
    return masks


def _slope_map(x, ridge):
    # Center over masks to fit an unpenalized intercept. Form the smaller
    # linear system if patches outnumber queries.
    x = x - x.mean(axis=0, keepdims=True)
    n, p = x.shape
    if ridge == 0:
        return np.linalg.pinv(x)
    if p <= n:
        return np.linalg.solve(x.T @ x + ridge * np.eye(p), x.T)
    return np.linalg.solve(x @ x.T + ridge * np.eye(n), x).T


def zest_similarity(masks, owner, suspect, ridge=1.0):
    """Cosine of concatenated local regression slopes (Zest, ICLR 2022).

    Supply independent masked-query outputs [N,M,D] or [M,D]. N is the number
    of base clips, M the masks per clip, D the aligned RGB output size. Pass
    shared masks [M,P] or clip-specific masks [N,M,P]. ridge=0 gives OLS.
    """
    x = np.asarray(masks)
    if x.ndim not in (2, 3) or x.shape[-2] < 2 or x.shape[-1] < 1:
        raise ValueError("masks must be [M,P] or [N,M,P] with M>=2 and P>=1")
    if not np.all((x == 0) | (x == 1)):
        raise ValueError("masks must be binary")
    x = x.astype(np.float64)
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be nonnegative and finite")
    a, b = np.asarray(owner), np.asarray(suspect)
    if a.shape != b.shape or a.ndim not in (2, 3) or not a.size:
        raise ValueError("both RGB output sets must be [M,D] or [N,M,D]")
    if a.ndim == 2:
        a, b = a[None], b[None]
    if a.shape[1] != x.shape[-2] or (x.ndim == 3 and len(x) != len(a)):
        raise ValueError("masks and output counts disagree")

    def slopes(mapping, rows):
        y = _rgb(rows, "masked outputs")
        y = y - y[:1]
        y -= y.mean(axis=0, keepdims=True)
        return mapping @ y

    shared = _slope_map(x, ridge) if x.ndim == 2 else None
    aa = bb = ab = 0.0
    for i in range(len(a)):
        mapping = shared if shared is not None else _slope_map(x[i], ridge)
        u, v = slopes(mapping, a[i]), slopes(mapping, b[i])
        aa += _dot(u, u)
        bb += _dot(v, v)
        ab += _dot(u, v)
    scale = np.sqrt(aa) * np.sqrt(bb)
    return float(np.clip(ab / scale, -1, 1)) if scale else 0.0
