"""Measure post hoc angular bounds on the primary observation groups."""
import argparse
import json
import math
from pathlib import Path
import sys
from zipfile import BadZipFile
import numpy as np
from channel_envelope import QPS, banks_from_panels, require
from rank import _read

TOL = 2.e-8
ROLES = ("exact", "continued")


def center(v):
    """Columns in the replay are t-1, t. Ignore the first column."""
    a = np.asarray(v, dtype=np.float64)
    require(a.shape == (8, 2) and np.isfinite(a).all(), "expected eight two-phase moments")
    return math.fsum(a[:, 1])


def bound(a2, w2, y2, ay, wy, matched, other, valid, threshold):
    """The reference is the raw owner installed on the actual service front.

    The unit-scale ball uses lambda=1. A second bound uses the actual angle
    between the delivered and raw template responses, and has no scale fit.
    """
    require(all(math.isfinite(x) for x in (a2, w2, y2, ay, wy, matched, other, threshold))
            and min(a2, w2, y2) >= 0 and w2 <= a2*(1+1.e-10)
            and max(abs(matched), abs(other), abs(threshold)) <= 1+TOL,
            "invalid powers or scores")
    require(type(valid) is bool and (valid or (matched == 0. and other == 0.)),
            "invalid pooled observability")
    active = a2 > 0 and w2 > 0 and y2 > 0
    require(not active or valid, "active branch must be observable")
    require(y2 > 0 or not valid, "zero candidate cannot be observable")
    require(abs(ay) <= math.sqrt(a2*y2)*(1+1.e-10)
            and abs(wy) <= math.sqrt(w2*y2)*(1+1.e-10), "incompatible products")
    actual = wy/math.sqrt(w2*y2) if active else 0.
    require(abs(actual - matched) <= TOL, "wrong matched score")
    rho = math.sqrt(min(1., w2/a2)) if a2 > 0 else None
    eps = None
    if a2 > 0:
        distance = math.fsum((a2, y2, -2*ay))
        require(distance >= -1.e-10*(a2+y2), "negative squared distance")
        eps = math.sqrt(max(0., distance)/a2)
    cosine = angle = sphere = direct = radius = None
    if y2 > 0 and a2 > 0:
        cosine = min(1., max(-1., ay/math.sqrt(a2*y2)))
        angle = math.degrees(math.acos(cosine))
    if active:
        transverse = math.sqrt(max(0., 1.-rho*rho))
        direct = rho*cosine - transverse*math.sqrt(max(0., 1.-cosine*cosine))
        if eps < 1.:
            sphere = rho*math.sqrt(1.-eps*eps) - eps*transverse
            require(sphere <= direct+TOL, "sphere stronger than observed angle")
        if 0 <= threshold < rho:
            radius = rho*math.sqrt(1.-threshold*threshold) - threshold*transverse
    for x in (sphere, direct):
        if x is not None:
            require(x <= matched + TOL, "matched score below geometric lower bound")
    return dict(
        a2=a2, w2=w2, y2=y2, ay=ay, wy=wy, rho=rho, epsilon=eps, cos_ay=cosine,
        theta_deg=angle, threshold=threshold, epsilon_limit=radius,
        matched_score=matched, other_score=other, pooled_score=max(matched, other),
        matched_valid=active, pooled_valid=valid,
        winner="true" if matched > other else "other" if other > matched else "tie",
        sphere_applies=sphere is not None, maximin_applies=active and eps < rho,
        angle_applies=direct is not None,
        sphere_lower=sphere, angle_lower=direct,
        sphere_slack=matched-sphere if sphere is not None else None,
        angle_slack=matched-direct if direct is not None else None,
        sphere_margin=sphere-threshold if sphere is not None else None,
        angle_margin=direct-threshold if direct is not None else None,
        radius_sufficient=radius is not None and eps < radius,
        sphere_sufficient=sphere is not None and sphere > threshold,
        angle_sufficient=direct is not None and direct > threshold,
        matched_alert=active and matched > threshold,
        pooled_alert=valid and max(matched, other) > threshold)


def evaluate(trace, bank, q, front, k):
    n, i = trace["group"], trace["owner"]
    candidate = i+28*k
    y = trace["records"][q]["scores"][f"f{front}t{candidate}"]
    ref = trace["geometry"][front]
    moments = y["replay"][front]
    ix = n, i, front, k
    a2, w2, y2, ay, wy = map(center, (ref["a2"], ref["w2"], y["y2"], moments["ay"], moments["wy"]))
    s = [float(t["direction"]) for t in y["values"]]
    threshold = float(bank["threshold"][n, i])
    require(threshold == float(bank["scores"][n, i, :, 14:].max()), "different null threshold")
    event = bound(a2, w2, y2, ay, wy, s[front], s[1-front], bool(bank["valid"][ix]), threshold)
    require(event["pooled_score"] == float(bank["scores"][ix])
            and event["pooled_alert"] == bool(bank["alert"][ix]), "changed endpoint")
    if q == "0" and k == 0:
        require(a2 == ay == y2 and event["epsilon"] in (None, 0.), "raw copy is not its template")
        if event["matched_valid"]:
            require(abs(event["rho"]-s[front]) <= TOL, "raw score identity")
    return dict(q=q, n=n, owner=i, head=candidate, role=ROLES[k], front=front,
                installation="AB"[(i+front) % 2], **event)


def describe(rows):
    require(len(rows) == 64 and {(r["n"], r["owner"]) for r in rows}
            == {(n, i) for n in range(16) for i in range(4)}, "incomplete cell")
    def stats(k):
        a = np.array([r[k] for r in rows if r[k] is not None], float)
        if not len(a):
            return dict(n=0, minimum=None, median=None, mean=None, maximum=None)
        return dict(n=len(a), minimum=float(a.min()), median=float(np.median(a)),
                    mean=float(a.mean()), maximum=float(a.max()))
    fields = ("rho", "epsilon", "theta_deg", "cos_ay", "threshold", "epsilon_limit",
              "matched_score", "other_score", "pooled_score", "sphere_lower", "angle_lower",
              "sphere_slack", "angle_slack", "sphere_margin", "angle_margin")
    flags = ("matched_valid", "pooled_valid", "sphere_applies", "maximin_applies",
             "angle_applies", "sphere_sufficient", "angle_sufficient", "radius_sufficient",
             "matched_alert", "pooled_alert")
    counts = {k: sum(r[k] for r in rows) for k in flags}
    counts.update(
        matched_wins=sum(r["winner"] == "true" for r in rows),
        other_wins=sum(r["winner"] == "other" for r in rows),
        ties=sum(r["winner"] == "tie" for r in rows),
        threshold_in_range=sum(r["epsilon_limit"] is not None for r in rows),
        only_other_alert=sum(r["pooled_alert"] and not r["matched_alert"] for r in rows),
        sphere_unsupported_alerts=sum(r["pooled_alert"] and not r["sphere_sufficient"] for r in rows),
        angle_unsupported_alerts=sum(r["pooled_alert"] and not r["angle_sufficient"] for r in rows))
    for name in ("sphere", "angle"):
        counts[name+"_false_support"] = sum(r[name+"_sufficient"] and not r["matched_alert"] for r in rows)
        counts[name+"_below_minus_tol"] = sum(r[name+"_slack"] is not None and
                                                r[name+"_slack"] < -TOL for r in rows)
    return dict(n=64, counts=counts, stats={k: stats(k) for k in fields})


def analyze(path):
    banks = banks_from_panels(path)
    cells = {f"{q}_{role}_{f}": [] for q in QPS for role in ROLES for f in (0, 1)}
    for n in range(16):
        for i in range(4):
            trace = _read(path / f"g{n}_gap2_{i}.json")
            for label, group in cells.items():
                q, role, front = label.split("_")
                group.append(evaluate(trace, banks[q], q, int(front), ROLES.index(role)))
    result = {k: describe(v) for k, v in cells.items()}
    return dict(
        purpose="Post hoc bounds computed from paired response moments.",
        design=dict(mode="gap2", metric="direction", channels=list(QPS), roles=list(ROLES),
                    fronts=["owner front", "other front"], denominator="16 panels x 4 fixed owners",
                    rows=768, raw_template="actual installation branch, center t, eight pooled windows",
                    scale=1, score_tolerance=TOL,
                    epsilon="norm(y-a)/norm(a)", rho="norm(w)/norm(a)",
                    sphere_applies="nonzero a,w,y and epsilon < 1",
                    maximin_applies="nonzero a,w,y and epsilon < rho",
                    angle_applies="nonzero a,w,y",
                    angle="acos(<a,y>/(norm(a)*norm(y))) in degrees",
                    slack="matched branch score minus lower bound where defined",
                    margin="lower bound minus original channel-specific maximum over 76 reference scores",
                    sufficient="strictly positive margin, without score tolerance",
                    winner="strict comparison of matched and alternative template scores, ties separate",
                    scope="Original channel-specific calibration only. No threshold tuning or model selection."),
        cells=result, records=cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
        report = analyze(args.folder)
        payload = json.dumps(report, allow_nan=False, indent=1)+"\n"
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(payload)
        print("cell valid ball maximin ball_pass angle_pass true_pass pooled_pass wins ties")
        for label, cell in report["cells"].items():
            z = cell["counts"]
            print(label, *(z[k] for k in ("matched_valid", "sphere_applies", "maximin_applies",
                 "sphere_sufficient", "angle_sufficient", "matched_alert", "pooled_alert",
                 "matched_wins", "ties")))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError, IndexError, BadZipFile) as exc:
        print("geometry: "+str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
