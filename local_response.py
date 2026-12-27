"""Seven readouts of aligned, signed RGB differences in 8-bit code units.

Cosines are computed independently for each window. A zero-norm operand
gives a zero cosine. The bounded inner product retains the amplitude of
both fields after tile normalization and has no final cosine normalization.
"""
import numpy as np


READOUTS = ("plain", "luma", "robust", "pooled_luma", "robust_pooled", "sign", "bounded_inner")


def luma(diff):
    """Project signed RGB differences to luminance before spatial pooling."""
    x = np.asarray(diff)
    if (x.ndim != 4 or x.shape[-1] != 3 or not x.size
            or not (np.issubdtype(x.dtype, np.signedinteger) or np.issubdtype(x.dtype, np.floating))
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite signed differences in [N,H,W,3] order")
    # Keep the contraction order for sign scores near exact color cancellation.
    return np.einsum("nhwc,c->nhw", x, np.array([.299, .587, .114]))


def normalized(a, b):
    a = a.reshape(len(a), -1).astype(np.float64)
    b = b.reshape(len(b), -1).astype(np.float64)
    dot = np.einsum("ij,ij->i", a, b)
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0).clip(-1, 1)


def blocks(x, size):
    """Return [window, row-major tile, row-major pixel] arrays."""
    n, h, w = x.shape
    if type(size) is not int or size < 1 or h % size or w % size:
        raise ValueError("Use positive tile sizes and whole tiles")
    grid = x.reshape(n, h // size, size, w // size, size)
    return grid.transpose(0, 1, 3, 2, 4).reshape(n, -1, size * size)


def bounded(x, floor=1.0):
    """Normalize a tile by its RMS with a one-code-value floor in quadrature."""
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Expected a positive finite scale")
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + floor * floor)


def readouts(reference, candidate):
    """Score the same pairs seven ways without fitting or additional queries."""
    if np.shape(reference) != np.shape(candidate):
        raise ValueError("Registration mismatch")
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    a, b = luma(reference), luma(candidate)
    ta, tb = blocks(a, 8), blocks(b, 8)
    sa, sb = bounded(ta), bounded(tb)
    out = {
        "plain": normalized(reference, candidate),
        "luma": normalized(a, b),
        "robust": normalized(sa, sb),
        "pooled_luma": normalized(ta.mean(-1), tb.mean(-1)),
        "robust_pooled": normalized(sa.mean(-1), sb.mean(-1)),
        "sign": normalized(np.sign(a), np.sign(b)),
        "bounded_inner": (sa * sb).mean((1, 2)),
    }
    if not all(np.isfinite(v).all() and (abs(v) <= 1 + 1e-12).all() for v in out.values()):
        raise ArithmeticError("Invalid differential score")
    return out
