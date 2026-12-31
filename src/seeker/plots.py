"""Draw the results: how good each ranking is, and what the two BM25 settings do."""
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def why(example, path):
    """Put the points of the best two papers next to each other, word by word."""
    first, second = (dict(p["points"]) for p in example["papers"])
    words = list(first)[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for points, colour, up, name in ((first, BLUE, 0.2, "the right paper"), (second, GREY, -0.2, "second place")):
        bars = ax.barh([i + up for i in range(len(words))], [points[w] for w in words], 0.38, color=colour, label=f"{name}: {sum(points.values()):.1f} points")
        ax.bar_label(bars, [f"{points[w]:.1f}" if points[w] else "not in it" for w in words], padding=4, fontsize=9, color=colour)
    ax.set_yticks(range(len(words)), words, fontsize=11)
    ax.set(xlabel="Points from this word", xlim=(0, 13))
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)


def main():
    m = json.loads(Path("results/metrics.json").read_text())
    why(m["why"], "results/why.png")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), width_ratios=[1.25, 1])
    rows = list(m["test"].items())[::-1]
    bars = a.barh([k for k, _ in rows], [v["ndcg@10"] for _, v in rows], color=[BLUE, BLUE, ORANGE, GREY], height=0.6)
    a.bar_label(bars, fmt="%.3f", padding=4)
    a.set(title="Ranking quality on 300 test queries", xlabel="nDCG@10 (higher is better)", xlim=(0, 0.85))

    grid = {tuple(float(p.split("=")[1]) for p in k.split(", ")): v for k, v in m["tuning_on_train"].items()}
    k1s, bs = sorted({k for k, _ in grid}), sorted({v for _, v in grid})
    table = np.array([[grid[k, v] for v in bs] for k in k1s])
    b.imshow(table, cmap="Blues", vmin=table.min() - 0.02, vmax=table.max() + 0.02)
    for i, row in enumerate(table):
        for j, x in enumerate(row):
            b.text(j, i, f"{x:.3f}", ha="center", va="center", color="white" if x > table.mean() + 0.008 else "black",
                   fontweight="bold" if x == table.max() else "normal")
    b.set(title="Tuning on the training queries", xlabel="b (penalty for long documents)", ylabel="k1 (value of repeated words)")
    b.set_xticks(range(len(bs)), bs)
    b.set_yticks(range(len(k1s)), k1s)
    b.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
