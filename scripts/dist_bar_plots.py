#!/usr/bin/env python3
"""
Three grouped bar plots with error bars (IEEE/ICRA style).
Tasks: OpenBox, Basketball in hoop, Open door
X-axis: experimental conditions (categorical)
Bars: DiT vs FDP (prop>vis) per condition (side-by-side)
Error bars: ±1 std
Outputs: PNG + PDF in the current directory
"""

import numpy as np
import matplotlib.pyplot as plt

# Embed TrueType fonts in PDF/PS for better compatibility
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

FONTSIZE = 24
# ---------------- Data ----------------
# Structure: task -> condition -> { "DiT": (mean, std), "FDP (prop>vis)": (mean, std) }
DATA = {
    "OpenBox": {
        "Original": {"DiT": (98.3, 1.5), "FDP (prop>vis)": (91.3, 4.5)},
        "Color": {"DiT": (43.3, 2.5), "FDP (prop>vis)": (46.7, 1.5)},
        "+5 demos": {"DiT": (34.7, 3.5), "FDP (prop>vis)": (76.7, 0.6)},
        "Distractors": {"DiT": (1.7, 2.1), "FDP (prop>vis)": (16.7, 2.1)},
        "+5 demos": {"DiT": (42.3, 4.0), "FDP (prop>vis)": (53.3, 2.3)},
    },
    "Basketball in hoop": {
        "Original": {"DiT": (38.7, 4.2), "FDP (prop>vis)": (63.3, 3.8)},
        "Color": {"DiT": (29.0, 8.7), "FDP (prop>vis)": (63.0, 1.0)},
        "+5 demos": {"DiT": (13.0, 0.0), "FDP (prop>vis)": (45.0, 2.6)},
        "Distractors": {"DiT": (0.7, 1.2), "FDP (prop>vis)": (56.3, 3.2)},
        "+5 demos": {"DiT": (2.7, 1.2), "FDP (prop>vis)": (39.7, 4.9)},
    },
    "Open door": {
        "Original": {"DiT": (44.7, 4.2), "FDP (prop>vis)": (65.0, 2.6)},
        "Color": {"DiT": (0.0, 0.0), "FDP (prop>vis)": (14.3, 3.1)},
        "+5 demos": {"DiT": (17.7, 3.1), "FDP (prop>vis)": (52.0, 7.2)},
        "Distractors": {"DiT": (0.3, 0.6), "FDP (prop>vis)": (30.7, 2.5)},
        "+5 demos": {"DiT": (20.0, 5.2), "FDP (prop>vis)": (53.7, 3.8)},
    },
}

MODELS = ["DiT", "FDP (prop>vis)"]
CONDITIONS = [
    "Original",
    "Color",
    "+5 demos",
    "Distractors",
    "+5 demos",
]


def plot_grouped_bars(
    data,
    models,
    conditions,
    figsize=(12, 4.6),
    label_fs=13,
    tick_fs=12,
    legend_fs=13,
    bar_width=0.36,
    capsize=3,
    ylim=(0, 100),
    out_png="bars_baselines_three_tasks.png",
    out_pdf="bars_baselines_three_tasks.pdf",
):
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=250, sharey=True)

    x = np.arange(len(conditions))
    # two bars per group; small symmetric offsets keeps spacing tight
    offsets = np.linspace(-bar_width / 2, bar_width / 2, num=len(models))

    MODEL_COLORS = {"DiT": "lightskyblue", "FDP (prop>vis)": "sandybrown"}

    for ax, (task, task_data) in zip(axes, data.items()):
        for i, model in enumerate(models):
            means = [task_data[c][model][0] for c in conditions]
            stds = [task_data[c][model][1] for c in conditions]
            ax.bar(
                x + offsets[i],
                means,
                yerr=stds,
                width=bar_width,
                capsize=capsize,
                linewidth=0.8,
                edgecolor="black",
                alpha=0.85,
                color=MODEL_COLORS.get(model, "gray"),
                label=model if ax is axes[0] else None,  # legend once
                align="center",
            )

        # Add subtle shading behind specific condition groups (Color, Distractors)
        # Determine group center positions (x + mean offset)
        group_centers = x + np.mean(offsets)
        # Unified dark green shade for both highlighted conditions
        dark_green_shade = (0.10, 0.45, 0.15, 0.45)
        shade_targets = {"Color": dark_green_shade, "Distractors": dark_green_shade}
        for idx, cond in enumerate(conditions):
            if cond in shade_targets:
                # Span one group width (approx bar_width * len(models) * 1.3 for padding)
                span_half = bar_width * len(models) * 0.75
                ax.axvspan(
                    group_centers[idx] - span_half,
                    group_centers[idx] + span_half,
                    color=shade_targets[cond],
                    zorder=0,
                )

        # Center tick labels under the bar pairs
        ax.set_xticks(x + np.mean(offsets))
        tick_texts = ax.set_xticklabels(
            conditions,
            rotation=30,
            ha="right",
            rotation_mode="anchor",
            fontsize=FONTSIZE,
        )
        # Bold specific condition labels for emphasis
        for txt in tick_texts:
            raw = txt.get_text()
            label_str = raw.lower()
            if "color" in label_str or "distractor" in label_str:
                txt.set_fontweight("bold")
                txt.set_color((0.05, 0.35, 0.12))  # dark green text
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.tick_params(axis="y", labelsize=FONTSIZE)
        ax.set_title(task, fontsize=FONTSIZE, pad=6)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
    axes[0].set_ylabel("Success Rate (%)", fontsize=FONTSIZE)

    # Shared legend across the top
    handles, labels = axes[0].get_legend_handles_labels()
    # Map display names without changing data keys
    display_map = {"DiT": "DP-DiT"}
    labels = [display_map.get(l, l) for l in labels]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(models),
        frameon=False,
        fontsize=FONTSIZE,
        bbox_to_anchor=(0.5, 1.06),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    # plt.show()  # uncomment for interactive use


if __name__ == "__main__":
    plot_grouped_bars(DATA, MODELS, CONDITIONS)
