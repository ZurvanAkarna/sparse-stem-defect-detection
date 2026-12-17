"""Maximum-cardinality, minimum-distance matching in the original coordinates. Read annotations only after prediction."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from inputs import labels
from sampling import FIELDS, TRIALS, view_id


def match(p, L, radius=4.0):
    edges = cKDTree(p).sparse_distance_matrix(cKDTree(L), radius, output_type="dict")
    left, right = {}, set()
    # One dummy per prediction. Losing one match costs more than all feasible distances.
    if edges:
        ids = sorted({i for i, j in edges})
        ix = {i: r for r, i in enumerate(ids)}
        penalty = (min(len(ids), len(L)) + 1) * (radius + 1)
        cost = np.full((len(ids), len(L) + len(ids)), penalty, dtype=float)
        cost[:, : len(L)] = np.inf
        for (i, j), distance in edges.items():
            cost[ix[i], j] = distance
        for r, j in zip(*linear_sum_assignment(cost)):
            if j < len(L):
                left[ids[r]] = j
                right.add(j)
    data = [
        (
            x,
            y,
            "TP" if i in left else "FP",
            left.get(i, -1),
            edges[i, left[i]] if i in left else np.nan,
        )
        for i, (x, y) in enumerate(p)
    ]
    data += [(x, y, "FN", j, np.nan) for j, (x, y) in enumerate(L) if j not in right]
    return pd.DataFrame(data, columns=["x", "y", "status", "reference", "error_px"])


def compute_metrics(t):
    t = t.copy()
    t["precision"] = t.tp / (t.tp + t.fp).replace(0, np.nan)
    t["recall"] = t.tp / (t.tp + t.fn)
    t["F1"] = 2 * t.tp / (2 * t.tp + t.fp + t.fn)
    t["RMSE_px"] = np.sqrt(t.sse / t.tp.replace(0, np.nan))
    return t


def average_precision(tab, L):
    use = tab[tab.usable.astype(bool) & tab.score.notna()].sort_values(
        "score", ascending=False
    )
    if not len(use):
        return 0.0
    p = use[["x", "y"]].to_numpy(float)
    edges = cKDTree(p).sparse_distance_matrix(cKDTree(L), 4.0, output_type="dict")
    hits = np.zeros(len(p))
    taken = set()
    for i, j in sorted(edges, key=lambda ij: (ij[0], edges[ij])):
        if not hits[i] and j not in taken:
            hits[i] = 1
            taken.add(j)
    v = use.score.to_numpy()
    idx = np.flatnonzero(np.r_[v[:-1] != v[1:], True])
    n = hits.cumsum()[idx]
    return (np.diff(np.r_[0, n]) * n / (idx + 1)).sum() / len(L)


METHODS = ("Adaptive", "Graph", "Interpolation", "FSHNet Native", "FSHNet Half")
KEY = ["block", "rate", "method"]


def score_view(folder, k, block, f, name, L, types):
    info = json.loads((folder / f"{name}.json").read_text())
    t = pd.read_csv(folder / f"{name}.csv.gz")
    rejected = "failure" in info
    raw = t.loc[t.called.astype(bool), ["x", "y"]].to_numpy(float)
    p = raw[:0] if rejected else raw
    e = match(p, L)
    e["annotation"] = [types[j] if j >= 0 else "unmarked" for j in e.reference]
    e["frame"] = k
    e["method"] = name
    e["block"] = block
    e["rate"] = f
    tp, fp, fn = [int((e.status == s).sum()) for s in ("TP", "FP", "FN")]
    assert tp + fn == len(L) and tp + fp == len(p)
    before = match(raw, L) if rejected else e
    record = dict(
        frame=k,
        block=block,
        rate=f,
        method=name,
        tp=tp,
        fp=fp,
        fn=fn,
        sse=(e.error_px**2).sum(),
        seconds=info["seconds"],
        AP=0 if rejected else average_precision(t, L),
        rejected=int(rejected),
        reason=info.get("failure", ""),
        fraction=info.get("max_defect_fraction", np.nan),
        raw_calls=len(raw),
        raw_tp=int((before.status == "TP").sum()),
        raw_fp=int((before.status == "FP").sum()),
    )
    return record, e


def paired(view):
    """Resample the same fields together for all methods within a condition."""
    rng = np.random.default_rng(907)
    draws = rng.integers(len(FIELDS), size=(5000, len(FIELDS)))
    rows = []
    for (block, rate), group in view.groupby(["block", "rate"]):
        scores = {}
        for name, g in group.groupby("method"):
            counts = (
                g.groupby("frame")[["tp", "fp", "fn"]]
                .sum()
                .loc[list(FIELDS)]
                .to_numpy()
            )
            tp, fp, fn = counts[draws].sum(1).T
            scores[name] = 2 * tp / (2 * tp + fp + fn)
        for name, s in scores.items():
            low, high = np.quantile(s, [0.025, 0.975])
            dl, dh = np.quantile(s - scores["Adaptive"], [0.025, 0.975])
            rows.append(
                dict(
                    block=block,
                    rate=rate,
                    method=name,
                    low=low,
                    high=high,
                    delta_low=dl,
                    delta_high=dh,
                )
            )
    return pd.DataFrame(rows)


def evaluate(out):
    rows, points = [], []
    for k in FIELDS:
        L, types = labels(k)
        for block, f, rep in TRIALS:
            folder = out / view_id(k, block, f, rep)
            for name in METHODS if f < 1 else METHODS[:2]:
                row, e = score_view(folder, k, block, f, name, L, types)
                row["rep"] = rep
                e["rep"] = rep
                rows.append(row)
                points.append(e)
    events = pd.concat(points, ignore_index=True)
    view = compute_metrics(pd.DataFrame(rows))
    view.loc[
        view.rejected == 1,
        ["frame", "rate", "rep", "method", "reason", "raw_calls", "raw_tp", "raw_fp"],
    ].to_csv(out / "rejections.csv", index=False)
    per_mask = compute_metrics(
        view.groupby(KEY + ["rep"], as_index=False)[["tp", "fp", "fn", "sse"]].sum()
    )
    per_mask.to_csv(out / "by_mask.csv", index=False)
    total = compute_metrics(
        view.groupby(KEY, as_index=False).agg(
            tp=("tp", "sum"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
            sse=("sse", "sum"),
            seconds=("seconds", "mean"),
            mean_AP=("AP", "mean"),
            rejections=("rejected", "sum"),
            views=("frame", "size"),
            raw_calls=("raw_calls", "sum"),
            raw_tp=("raw_tp", "sum"),
            raw_fp=("raw_fp", "sum"),
        )
    )
    summary = total.merge(paired(view), on=KEY).sort_values(
        ["block", "rate"], ascending=False
    )
    summary = summary.merge(
        per_mask.groupby(KEY).F1.agg(mask_mean="mean", mask_sd="std").reset_index(),
        on=KEY,
    )
    for name, obj in [("events", events), ("by_view", view), ("summary", summary)]:
        obj.to_csv(out / f"{name}.csv", index=False)
    print(
        summary[KEY + ["tp", "fp", "fn", "F1", "RMSE_px", "seconds", "rejections"]]
        .round(4)
        .to_string(index=False)
    )
