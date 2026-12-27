"""Closed five-frame H.264 delivery and signed RGB response statistics.

FFmpeg and FFprobe must be on PATH for compressed delivery. The FFmpeg build
must include libx264. Raw RGB delivery works without either executable. All
streams are piped in memory. One clip is one closed group of pictures (GOP).
"""

import subprocess

import numpy as np


def _pipe(command, data):
    return subprocess.run(command, input=data, capture_output=True, check=True).stdout


def encode(v, qp, inspect=False):
    """Return (decoded_uint8_RGB, encoded_byte_count) for [N,5,H,W,3].

    Zero denotes raw delivery. Positive values use IPPPP. A negative value
    selects IBBBP with the absolute QP and provides a stress condition in
    which an earlier decoded frame can depend on a future input. The primary
    setting is 32. Use inspect=True to verify the actual frame schedule.
    """
    if v.ndim != 5 or v.dtype != np.uint8:
        raise ValueError("expected 5-D uint8 RGB")
    n, t, h, w, c = v.shape
    if not min(n, h, w) or t != 5 or c != 3 or h % 2 or w % 2:
        raise ValueError("expected [N,5,H,W,3] with positive even H,W")
    if qp == 0:
        return v, v.nbytes
    common = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-threads", "1", "-filter_threads", "1",
    ]
    extra = "b-adapt=0:b-pyramid=none" if qp < 0 else "rc-lookahead=0"
    encoder = common + [
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25",
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "1",
        "-preset", "veryfast", "-pix_fmt", "yuv420p", "-qp", str(abs(qp)),
        "-g", "5", "-keyint_min", "5", "-sc_threshold", "0",
        "-bf", "3" if qp < 0 else "0", "-x264-params", "open-gop=0:ipratio=1.0:" + extra,
        "-f", "h264", "pipe:1",
    ]
    stream = _pipe(encoder, v.tobytes())
    if inspect:
        probe = [
            "ffprobe", "-loglevel", "error", "-show_entries", "frame=pict_type",
            "-of", "csv=p=0", "-f", "h264", "pipe:0",
        ]
        types = "".join(t for t in _pipe(probe, stream).decode() if t in "IPB")
        if types != n * ("IBBBP" if qp < 0 else "IPPPP"):
            raise RuntimeError(f"unexpected H.264 frame types {types}")
    decoder = common + [
        "-f", "h264", "-i", "pipe:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    decoded = _pipe(decoder, stream)
    if len(decoded) != v.nbytes:
        raise RuntimeError("decoded RGB dimensions or frame count changed")
    return np.frombuffer(decoded, dtype=np.uint8).reshape(v.shape), len(stream)


def delta(center):
    """Subtract consecutive + and - observations in floating point, then flatten."""
    center = np.asarray(center)
    if center.ndim < 2 or not center.size or len(center) % 2:
        raise ValueError("expected a nonempty sequence of aligned pairs")
    return (center[::2].astype(np.float64) - center[1::2]).reshape(len(center) // 2, -1)


def cos(a, b):
    """Row cosine along the last axis, with zero for any zero-norm operand."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("cosine operands must have identical shapes")
    aa = (a * a).sum(axis=-1)
    bb = (b * b).sum(axis=-1)
    scale = np.sqrt(aa) * np.sqrt(bb)
    product = np.divide((a * b).sum(axis=-1), scale, out=np.zeros_like(scale), where=scale > 0)
    return np.clip(product, -1, 1)


def pack(a, b):
    """Return per-pair and pooled diagnostics on interleaved center outputs."""
    x, y = delta(a), delta(b)
    return {
        "response": cos(x, y).tolist(),
        "rms": np.sqrt((y * y).mean(1)).tolist(),
        "neg_l1": -float(np.abs(x - y).mean()),
        "pooled": float(cos(x.ravel(), y.ravel())),
        "pearson": cos(x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)).tolist(),
    }
