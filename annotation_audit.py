"""Review disagreements without editing the labels or the benchmark scores."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from inputs import image, labels
from sampling import FIELDS, RATES


def near(points, frame):
    return cKDTree(frame[["x", "y"]].to_numpy(float)).query(points)[0] <= 4


def review(out):
    events = pd.read_csv(out / "events.csv")
    events = events[(events.block == 8) & (events.rep == 0)]
    tables = []
    for k in FIELDS:
        field = events[events.frame == k]
        base = field[(field.method == "Adaptive") & (field.rate == 0.25)].copy()
        positions = base[["x", "y"]].to_numpy()
        # Anchor every count to the same location, without chaining across sites.
        for f in RATES:
            calls = field[
                (field.method == "Adaptive")
                & (field.rate == f)
                & (field.status != "FN")
            ]
            base[f"adaptive_{f}"] = near(positions, calls)
        base["adaptive_views"] = base.filter(regex=r"^adaptive_[0-9]").sum(axis=1)
        for method in ["Graph", "Interpolation", "FSHNet Native", "FSHNet Half"]:
            calls = field[
                (field.method == method) & (field.rate == 0.25) & (field.status != "FN")
            ]
            base[method] = near(positions, calls)
        base["label_distance_px"] = cKDTree(labels(k)[0]).query(positions)[0]
        tables.append(base)
    data = pd.concat(tables, ignore_index=True)
    data.to_csv(out / "review.csv", index=False)
    data.groupby("status").agg(
        n=("status", "size"),
        graph_near=("Graph", "sum"),
        full_near=("adaptive_1.0", "sum"),
        mean_views=("adaptive_views", "mean"),
    ).to_csv(out / "audit_counts.csv")
    # Include matched controls. Balance repeated and isolated extras.
    cases = []
    for status in ("FP", "FN", "TP"):
        subset = data[data.status == status].sort_values(
            ["adaptive_views", "frame", "x"]
        )
        if len(subset):
            cases.append(
                subset.iloc[
                    np.linspace(0, len(subset) - 1, min(4, len(subset)), dtype=int)
                ]
            )
    examples = pd.concat(cases).sample(frac=1, random_state=28).reset_index(drop=True)
    examples.index += 1
    examples.to_csv(out / "review_key.csv", index_label="case")
    fig, axes = plt.subplots(3, 4, figsize=(10, 8), layout="constrained")
    fig.suptitle(
        "Field review   /   Is the central site intact, dim, empty or ambiguous?",
        fontsize=15,
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (i, row) in zip(axes.flat, examples.iterrows()):
        x, y = row.x, row.y
        ax.imshow(
            image(int(row.frame)),
            cmap="gray",
            vmin=0,
            vmax=175,
            interpolation="nearest",
        )
        ax.add_patch(plt.Circle((x, y), 4.4, fill=False, color="#F9BD58", lw=1))
        ax.set(xlim=(x - 25, x + 25), ylim=(y + 25, y - 25), title=f"Case {i:02d}")
    fig.savefig(out / "review.png", dpi=165)
    plt.close(fig)
