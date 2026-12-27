"""Second estimator using integer RGB weighted tile sums only. The primary readout uses the second phase."""

import hashlib
import numpy as np


def read_tile(arrays, key):
    z = arrays[key]
    if (
        z.dtype != np.int32
        or z.ndim != 4
        or z.shape[:2] != (8, 2)
        or not z.size
        or np.max(np.abs(z.astype(np.int64))) > 16320000
    ):
        raise ValueError("invalid integer response array")
    return z.reshape(8, 2, -1).astype(np.float64) / 64000


def reference(arrays, prefix, i, f):
    def tile(j):
        return read_tile(arrays, f"{prefix}_f{f}t{j}")

    a = tile(i)
    r = np.stack([tile(j) for j in (4, 5, 6, 7)], axis=-1)
    result = {}
    for k in (1, 2, 4):
        u, s, _ = np.linalg.svd(r[..., :k], full_matrices=False)
        active = s > s[..., :1] * 1e-6
        p = u * active[..., None, :]
        w = a - (p @ (p.transpose(0, 1, 3, 2) @ a[..., None]))[..., 0]
        w[(w * w).sum(-1) < 1e-8] = 0.0
        result[str(k)] = w
    result.update(raw=a, subtract=a - r.mean(-1), rank=active.sum(-1), singular=s)
    return result


def products(w, y):
    return [(z.sum(-1)).tolist() for z in (w * w, w * y, y * y)]


def cos(m, k=8):
    a, b, c = (np.asarray(v[:k], dtype=float).sum() for v in m)
    if a < 0 or c < 0 or not np.isfinite([a, b, c]).all():
        raise ValueError("nonfinite moments")
    if not a * c:
        return 0.0
    return float(b / np.sqrt(a * c))


def same(a, b):
    if not np.isfinite([a, b]).all() or abs(a - b) > 2e-8:
        raise ValueError(f"score discrepancy {a}, {b}")


def audit(trace, arrays, metric="direction"):
    """Check array hashes and replay both raw and matched projection scores.

    The phase axis holds the preceding output and the center output.
    The independent estimator uses the left singular vectors directly.
    """
    if metric not in ("paired", "direction"):
        raise ValueError("invalid readout")
    if set(arrays) != set(trace["arrays"]):
        raise ValueError("incomplete ledger")
    for key, x in arrays.items():
        if hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() != trace["arrays"][key]:
            raise ValueError("altered tile or query")
    i = trace["owner"]
    h = 0 if metric == "paired" else 1
    refs = [reference(arrays, "r", i, f) for f in (0, 1)]
    audit = []
    for ref in refs:
        audit.append(
            dict(
                rank=ref["rank"].tolist(),
                singular=ref["singular"].tolist(),
                w2=(ref["4"] ** 2).sum(-1).tolist(),
                a2=(ref["raw"] ** 2).sum(-1).tolist(),
            )
        )
    trace["geometry"] = audit
    for qp, condition in trace["records"].items():
        matched = (
            [reference(arrays, "m" + str(qp), i, f) for f in (0, 1)]
            if f"m{qp}_f0t{i}" in arrays
            else None
        )
        for k, row in condition["scores"].items():
            y = read_tile(arrays, f"c{qp}_{k}")
            out = []
            if len(row["values"]) != 2:
                raise ValueError("both front hypotheses are required")
            for f, (ref, old) in enumerate(zip(refs, row["values"])):
                w = ref["4"]
                for label, sl in [
                    ("direction", slice(1, None)),
                    ("paired", slice(None)),
                    ("early", slice(0, 1)),
                ]:
                    same(cos(products(w[:, sl], y[:, sl])), old[label])
                    if matched is not None and label != "early":
                        same(cos(products(matched[f]["4"][:, sl], y[:, sl])), row["matched"][f][label])
                m = products(w, y)
                ctl = {j: cos(products(ref[j][:, h:], y[:, h:])) for j in ("raw", "1", "2", "subtract")}
                out.append(dict(wy=m[1], ay=products(ref["raw"], y)[1], controls=ctl))
            row["y2"] = m[2]
            row["replay"] = out
    return trace
