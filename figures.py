"""Rebuild the README figures from archived scores."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import contrasts, counts, summarize
from inputs import MODELS, ROOT, load

INK = "#102a43"
GREEN = "#096f68"
BLUE = "#42698a"
OUT = ROOT / "figures"


def order(groups):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    names = ["Gemma 4 31B", "Qwen3.8 27B", "Qwen3 8B"]
    for ax, kind in zip(axes, ["city", "feeling"]):
        ax.set_title(
            "City" if kind == "city" else "Emotion", weight="bold", color=INK, pad=12
        )
        for j, (label, color) in enumerate(
            [("Task first", BLUE), ("Task last", GREEN)]
        ):
            for i, model in enumerate(MODELS):
                for m, options in enumerate([5, 4]):
                    rows = groups["order", model, kind, 9, options, "all", j]
                    y = 6 - i * 2.6 - m + (0.19 if j == 0 else -0.19)
                    score = counts(rows)["target"] / len(rows)
                    ax.barh(
                        y,
                        score,
                        height=0.33,
                        color=color,
                        label=label if i == m == 0 else None,
                    )
                    ax.text(
                        score + 0.018,
                        y,
                        f"{score:.0%}",
                        va="center",
                        fontsize=9,
                        color=INK,
                    )
        ax.set_xlim(0, 1.19)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_yticks(
            [6 - i * 2.6 - j for i in range(3) for j in range(2)],
            [
                f"{name}   ·   {mode}"
                for name in names
                for mode in ["Unclear allowed", "Forced choice"]
            ],
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce5eb")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.subplots_adjust(left=0.26, bottom=0.18, top=0.89, wspace=0.06)
    fig.savefig(OUT / "order.png", dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def swap():

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for i, (tag, title) in enumerate(
        [("gemma", "Gemma 4 31B"), ("qwen", "Qwen3.8 27B")]
    ):
        ax = axes[i]
        rows = {name: x for kind, name, x in contrasts(MODELS[i]) if kind == "city"}
        draws = np.random.default_rng(42).integers(0, 20, (10000, 20))
        for y, key in enumerate(
            ["context", "swap other positions", "swap first newline", "style"]
        ):
            x = rows[key] * 100
            a, b = np.percentile(x[draws].mean(axis=1), [2.5, 97.5])
            color = GREEN if x.mean() > 0 else BLUE
            ax.plot([a, b], [y, y], color=color, lw=2.5)
            ax.scatter(x.mean(), y, color=color, s=47, zorder=4)
            ax.text(
                x.mean(),
                y + 0.21,
                f"{x.mean():+.1f}",
                ha="center",
                color=INK,
                fontsize=9,
            )
        ax.axvline(0, color="#98aabc", lw=1, zorder=0)
        ax.set_ylim(-0.45, 3.6)
        ax.set_xlim(-85, 85)
        ax.set_xticks([-75, -50, -25, 0, 25, 50, 75])
        ax.set_yticks(
            range(4),
            [
                "Context instead of style",
                "Swap other eight positions",
                "Swap first newline",
                "Full transfer",
            ]
            if not i
            else [],
        )
        ax.set_title(title, pad=12, color=INK, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9, colors=INK)
    fig.supxlabel(
        "Mean change in probability of the stated city, task last minus task first (percentage points)",
        fontsize=10,
        color=INK,
    )
    fig.subplots_adjust(left=0.24, bottom=0.20, top=0.86, wspace=0.10)
    fig.savefig(OUT / "swap.png", dpi=155, bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    order(summarize(load()))
    swap()
