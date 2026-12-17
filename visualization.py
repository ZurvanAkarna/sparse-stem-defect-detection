"""Generate benchmark figures from saved predictions. Reference images enter here only for display."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from evaluation import METHODS
from inputs import image, labels
from sampling import FIELDS, RATES, observation

COLORS = dict(zip(METHODS, ["#00796B", "#3556B9", "#8F589C", "#CD510F", "#796117"]))
INK = "#16354A"


def finish(fig, out, key):
    fig.savefig(out / f"{key}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def curves(out):
    data = pd.read_csv(out / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    fig.suptitle(
        "WSe₂   /   Detection at equal measurement budgets",
        weight="bold",
        color=INK,
        fontsize=17,
    )
    for ax, (metric, title) in zip(
        axes.flat,
        [
            ("F1", "Location F1 with field intervals"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("RMSE_px", "Matched localization error (px)"),
        ],
    ):
        for method, color in COLORS.items():
            g = data[(data.block == 8) & (data.method == method)].sort_values("rate")
            x = 100 * g.rate.to_numpy()
            ax.plot(x, g[metric], marker="o", color=color, label=method)
            if metric == "F1":
                ax.fill_between(
                    x, g.low.to_numpy(), g.high.to_numpy(), color=color, alpha=0.12
                )
        ax.set_xscale("log")
        ax.set_xticks(np.array(RATES) * 100, labels=[f"{100 * f:g}" for f in RATES])
        ax.minorticks_off()
        ax.set(title=title, xlabel="Original pixels retained (%)")
        ax.grid(axis="y", alpha=0.22)
    axes[0, 0].legend(fontsize=8, frameon=False)
    finish(fig, out, "performance")


def images(out):
    k = FIELDS[0]
    raw = image(k)
    refs, _ = labels(k)
    folder = out / f"{k}_8_0.25_r0"
    _, mask, _ = observation(raw, k, 0.25)
    x, y = refs[np.linalg.norm(refs - 512, axis=1).argmin()]
    colormap = plt.get_cmap("gray").copy()
    colormap.set_bad("#183753")
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.3), layout="constrained")
    fig.suptitle(
        f"Field {k}   /   The same annotated site at 25% retained • shared intensity scale",
        weight="bold",
        color=INK,
    )
    panels = [raw, np.where(mask, raw, np.nan)] + [
        np.load(folder / (s + ".npy"))
        for s in ("interpolate", "fshnet_native", "fshnet_halfres")
    ]
    for ax, name, a in zip(
        axes,
        ["Complete", "Measured", "Interpolation", "FSHNet Native", "FSHNet Half"],
        panels,
    ):
        ax.imshow(a, cmap=colormap, vmin=0, vmax=175, interpolation="nearest")
        ax.add_patch(plt.Circle((x, y), 4.6, fill=False, color="#F9BD58"))
        ax.set(xlim=(x - 40, x + 40), ylim=(y + 40, y - 40), title=name)
        ax.axis("off")
    finish(fig, out, "inputs")
    events = pd.read_csv(out / "events.csv")
    base = events[
        (events.rep == 0)
        & (events.frame == k)
        & (events.rate == 0.25)
        & (events.block == 8)
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 10), layout="constrained")
    fig.suptitle(
        f"Field {k}   /   25% retained     •     Cyan matches, orange extras, pink misses",
        weight="bold",
        color=INK,
        fontsize=17,
    )
    for ax, name in zip(axes.flat, ["Reference", *METHODS]):
        ax.imshow(raw, cmap="gray", vmin=0, vmax=175)
        ax.axis("off")
        if name == "Reference":
            ax.scatter(*refs.T, facecolors="none", edgecolors="#FFE299", s=28)
            ax.set_title(f"Reference • {len(refs)} labels")
            continue
        g = base[base.method == name]
        for code, marker, color in [
            ("TP", "o", "#4BFFDF"),
            ("FP", "s", "#FFAD36"),
            ("FN", "x", "#FF629D"),
        ]:
            h = g[g.status == code]
            style = (
                dict(color=color)
                if code == "FN"
                else dict(edgecolor=color, facecolor="none")
            )
            ax.scatter(h.x, h.y, s=22, marker=marker, lw=1, **style)
        ax.set_title(
            name
            + "   /   "
            + "   ".join(f"{sum(g.status == s)} {s}" for s in ("TP", "FP", "FN"))
        )
    finish(fig, out, "map")


def contrast(out):
    """Compare the same sites across successful inputs at 25%. Unmarked sites are proxies."""
    rows = []
    for k in FIELDS:
        L, types = labels(k)
        full = pd.read_csv(out / f"{k}_8_1.0_r0/Adaptive.csv.gz")
        if full.empty:
            continue
        full = full[full.usable & (full.group == 1)]
        pos = full[["x", "y"]].to_numpy()
        d, j = cKDTree(L).query(pos)
        dim = (d <= 4) & (types[j] == "dim")
        normal = d > 4
        amplitudes = {}
        common = dim | normal
        for name in ("Adaptive", "Interpolation", "FSHNet Native", "FSHNet Half"):
            g = pd.read_csv(out / f"{k}_8_0.25_r0/{name}.csv.gz")
            if g.empty:
                continue
            g = g[g.usable]
            if g.empty:
                continue
            distance, index = cKDTree(g[["x", "y"]]).query(pos)
            common &= distance <= 4
            amplitudes[name] = g.amplitude.to_numpy()[index]
        for name, amp in amplitudes.items():
            a, b = amp[common & dim], amp[common & normal]
            if min(len(a), len(b)) < 2:
                continue
            sigma = np.sqrt((a.var() + b.var()) / 2)
            rows.append(
                dict(
                    frame=k,
                    method=name,
                    dim_count=len(a),
                    unmarked_count=len(b),
                    eligible_dim=dim.sum(),
                    ratio=np.median(a) / np.median(b),
                    separation=abs(a.mean() - b.mean()) / sigma,
                )
            )
    data = pd.DataFrame(rows)
    data.to_csv(out / "contrast.csv", index=False)
    if data.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(
        "25% retained   /   Dim labels versus unmarked sites • one dot per field",
        weight="bold",
        color=INK,
    )
    for ax, key, title in zip(
        axes,
        ["ratio", "separation"],
        ["Median amplitude ratio", "Mean gap / pooled spread"],
    ):
        matrix = data.pivot(index="frame", columns="method", values=key).reindex(
            columns=["Adaptive", "Interpolation", "FSHNet Native", "FSHNet Half"]
        )
        ax.plot(matrix.columns, matrix.T.values, color="#D1DDE0", lw=1, zorder=1)
        for name in matrix:
            ax.scatter(
                [name] * len(matrix), matrix[name], color=COLORS[name], s=28, zorder=2
            )
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=9)
    finish(fig, out, "contrast")


def plot(out):
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK}
    )
    curves(out)
    images(out)
    contrast(out)
