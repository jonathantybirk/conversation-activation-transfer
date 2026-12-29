"""Rebuild the README figures from archived scores."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import GEMMA, MODELS, ROOT, counts, load, summarize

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


def conflict(groups):
    fig, ax = plt.subplots(figsize=(7, 2.7))
    labels = ["No swap", "Blocks 1–20", "Blocks 21–40", "Blocks 41–60"]
    left = np.zeros(4)
    for result, label, color in [
        ("target", "Original city", BLUE),
        ("alternate", "Other city", GREEN),
        ("unclear", "Unclear", "#dce5eb"),
    ]:
        values = [
            counts(groups["conflict", GEMMA, "conflict", 9, 5, mode, 1])[result]
            for mode in ["all", "label0", "label1", "label2"]
        ]
        ax.barh(range(4), values, left=left, color=color, label=label, height=0.7)
        for i, v in enumerate(values):
            if v:
                ax.text(
                    left[i] + v / 2,
                    i,
                    str(v),
                    ha="center",
                    va="center",
                    color=INK if result == "unclear" else "white",
                )
        left += values
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 24)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=9, colors=INK)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    fig.savefig(OUT / "conflict.png", dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    groups, _ = summarize(load())
    order(groups)
    conflict(groups)
