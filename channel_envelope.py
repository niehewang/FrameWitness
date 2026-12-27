"""Calibrate against three delivery channels using one observed response."""
import argparse
import json
from pathlib import Path
import numpy as np
from crossed_uncertainty import crossed_interval, N_BOOT, SEED
from holdout_results import matrix, score_row
from rank import _read


def require(ok, message):
    if not ok:
        raise ValueError(message)


QPS = ("0", "32", "38")
SHAPE = (16, 4, 2, 52)
TEST = SHAPE[:3] + (14,)
NEG = tuple(range(16, 28))
CAL = tuple(range(100, 138))
ROLES = {"exact": 0, "continued": 1, "negative": slice(2, 14)}


def checked_matrix(scores, valid):
    require(isinstance(scores, np.ndarray) and scores.shape == SHAPE and
            scores.dtype == np.float64 and np.isfinite(scores).all() and
            np.max(np.abs(scores)) <= 1.0000001, "invalid primary scores")
    require(isinstance(valid, np.ndarray) and valid.shape == SHAPE and
            valid.dtype == np.bool_, "invalid observability")
    require(np.all(scores[~valid] == 0.), "nonzero score on an unobservable response")
    return matrix(scores, valid)


def banks_from_panels(path):
    """Read each service score from its pooled response moments."""
    values = {q: np.full(SHAPE, np.nan) for q in QPS}
    masks = {q: np.zeros(SHAPE, dtype=bool) for q in QPS}
    for n in range(16):
        for i in range(4):
            trace = _read(path / f"g{n}_gap2_{i}.json")
            require((trace["group"], trace["owner"], trace["mode"]) == (n, i, "gap2"), "panel")
            require(set(trace["records"]) == set(QPS), "channels")
            for q in QPS:
                rows = trace["records"][q]["scores"]
                require(len(rows) == 104, "service count")
                for k, m in enumerate((i, 28+i, *NEG, *CAL)):
                    for front in range(2):
                        s, v = score_row(rows[f"f{front}t{m}"], trace["geometry"],
                                         "direction", front)["direction"]
                        values[q][n, i, front, k] = s
                        masks[q][n, i, front, k] = v
    return {q: checked_matrix(values[q], masks[q]) for q in QPS}


def decisions(banks):
    """Same candidate score against each channel's 4 strata of 19, ties inclusive."""
    require(set(banks) == set(QPS), "channel banks")
    for q, bank in banks.items():
        valid = np.concatenate([bank["valid"], bank["null_valid"]], axis=-1)
        computed = checked_matrix(bank["scores"], valid)
        for k in ("threshold", "p", "alert"):
            require(np.array_equal(bank[k], computed[k]), "reference mismatch " + q + " " + k)
    threshold = np.maximum.reduce([banks[q]["threshold"] for q in QPS])
    out = {}
    for q, bank in banks.items():
        test = bank["scores"][..., :14]
        valid = bank["valid"]
        max_count = np.zeros(TEST, dtype=np.int64)
        for source in QPS:
            # Axes after [panel,owner] are relative deployment, draw, training.
            # The max over all strata is invariant to relabeling the two fronts.
            ref = banks[source]["scores"][..., 14:].reshape(16, 4, 2, 19, 2)
            counts = (ref[:, :, None, None] >= test[..., None, None, None]).sum(axis=-2)
            max_count = np.maximum(max_count, counts.max(axis=(-1, -2)))
        p = np.where(valid, (1 + max_count)/20., 1.)
        flags = valid & (test > threshold[:, :, None, None])
        require(np.array_equal(flags, p <= .05) and np.all(p >= bank["p"]) and
                not np.any(flags & ~bank["alert"]), "nonmonotone union decision")
        out[q] = dict(p=p, alert=flags)
    return threshold, out


def rates(one, all_channels, valid, on_boundary):
    """Conditional summaries are undefined when an entire cell abstains."""
    n = int(valid.size)
    v = int(valid.sum())
    def point(flags):
        count = int(flags.sum())
        return dict(alerts=count, rate=count/n, valid_only_rate=count/v if v else None)
    return dict(total=n, valid=v, abstentions=n-v, coverage=v/n,
                valid_boundary_ties=int((on_boundary & valid).sum()),
                same_channel=point(one), envelope=point(all_channels),
                removed=int((one & ~all_channels).sum()))


def describe(bank, expanded, threshold):
    ties = bank["scores"][..., :14] == threshold[:, :, None, None]
    cells = {}
    for role, index in ROLES.items():
        for front in (0, 1):
            key = f"{role}_{front}"
            arrays = [z[:, :, front, index] for z in
                      (bank["alert"], expanded["alert"], bank["valid"], ties)]
            cells[key] = rates(*arrays)
            cells[key]["by_owner"] = [rates(*(z[:, i] for z in arrays)) for i in range(4)]
            if role == "negative":
                cells[key]["by_negative"] = {
                    str(j): rates(*(z[..., j-16] for z in arrays)) for j in NEG}
            cells[key]["intervals"] = crossed_interval(arrays[1], arrays[0])
    return cells


def summarize(banks):
    threshold, results = decisions(banks)
    detail = {}
    for q, bank in banks.items():
        flags = results[q]
        detail[q] = dict(
            same_channel_threshold=bank["threshold"].tolist(),
            max_threshold_ties_included=int((bank["threshold"] == threshold).sum()),
            calibration_unobservable=int((~bank["null_valid"]).sum()),
            calibration_total=int(bank["null_valid"].size),
            cells=describe(bank, flags, threshold),
            envelope_p=flags["p"].tolist(),
            envelope_alert=flags["alert"].tolist())
    return dict(
        purpose="Sensitivity of single-claim verification to uncertainty about delivery.",
        mode="gap2", metric="direction", alpha=.05, channels=list(QPS),
        threshold=threshold.tolist(), results=detail,
        design=dict(threshold_axes=["panel", "owner"],
                    decision_axes=["panel", "owner", "owner-relative deployment", "test head"],
                    heads=["exact", "continued", *NEG], front=["same as owner", "other than owner"],
                    calibration_heads=list(CAL), per_stratum=19, strata=12, queries_per_claim=16,
                    decision="One delivered score against all reference channels. Strictly above "
                             "all 228 reference scores, from 38 fits on two fronts in three channels.",
                    validity="Invalid scores are neutral zero, including in calibration. "
                             "An invalid test gives p=1 and stays in the denominator. "
                             "Valid-only rates are descriptive, null when coverage is zero.",
                    interpretation="Marginal single-claim control requires exchangeability with a "
                                   "covered training, deployment and delivery stratum. No guarantee "
                                   "for arbitrary channels, adaptive selection or family-wise alerts."),
        bootstrap=dict(draws=N_BOOT, seed=SEED, level=.95, sign="envelope minus same channel",
                       primary="envelope", baseline="same channel",
                       scope="Unconditional rates. Owners and reference fits fixed. Panels resampled "
                             "for sensitivity, crossed with stratified negative draws for false alarms. "
                             "Pointwise descriptive intervals, including any constant resamples."))



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(banks_from_panels(args.folder))
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=1)
    for q, data in report["results"].items():
        print(q, {k: v["envelope"]["alerts"] for k,v in data["cells"].items()})
