#!/usr/bin/env python3
"""
Two-panel grouped bar plots with error bars (IEEE/ICRA style).
Left panel: 50 demos original
Right panel: zero-shot color
Tasks: Turn Tap, Stack Wine, Sweep
Bars (per group): DiT → FDP (prop>vis) → DP3-RGB → FDP (pcd>rgb)
"""

import numpy as np
import matplotlib.pyplot as plt

FONTSIZE = 20
TASKS = ["Turn Tap", "Stack Wine", "Sweep"]
# Reordered bar sequence
MODELS = ["DiT", "FDP (prop>vis)", "DP3-RGB", "FDP (pcd>rgb)"]

DATA = {
    "Original": {
        "Turn Tap": {
            "DiT": (52.0, 1.0),
            "DP3-RGB": (56.7, 5.7),
            "FDP (prop>vis)": (38.3, 2.1),
            "FDP (pcd>rgb)": (57.3, 5.0),
        },
        "Stack Wine": {
            "DiT": (41.7, 4.0),
            "DP3-RGB": (90.7, 0.6),
            "FDP (prop>vis)": (50.0, 2.0),
            "FDP (pcd>rgb)": (82.7, 7.6),
        },
        "Sweep": {
            "DiT": (62.0, 5.3),
            "DP3-RGB": (84.0, 3.5),
            "FDP (prop>vis)": (77.3, 3.1),
            "FDP (pcd>rgb)": (84.7, 5.0),
        },
    },
    "Color variation": {
        "Turn Tap": {
            "DiT": (45.3, 2.3),
            "DP3-RGB": (32.0, 4.0),
            "FDP (prop>vis)": (32.7, 2.3),
            "FDP (pcd>rgb)": (62.7, 4.6),
        },
        "Stack Wine": {
            "DiT": (9.3, 3.1),
            "DP3-RGB": (70.7, 6.4),
            "FDP (prop>vis)": (37.3, 12.2),
            "FDP (pcd>rgb)": (81.3, 4.2),
        },
        "Sweep": {
            "DiT": (41.3, 8.1),
            "DP3-RGB": (80.0, 2.0),
            "FDP (prop>vis)": (78.7, 8.1),
            "FDP (pcd>rgb)": (88.7, 1.2),
        },
    },
}


def plot_two_panel_bars(
    data,
    tasks,
    models,
    figsize=(12, 4.6),
    bar_width=0.18,
    capsize=3,
    label_fs=13,
    tick_fs=12,
    legend_fs=13,
    ylim=(0, 100),
    out_png="dp3rgb_dit_fdp_bars.png",
    out_pdf="dp3rgb_dit_fdp_bars.pdf",
):
    settings = list(data.keys())
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=250, sharey=True)

    x = np.arange(len(tasks))
    offsets = np.linspace(
        -(len(models) - 1) / 2 * bar_width,
        (len(models) - 1) / 2 * bar_width,
        len(models),
    )

    MODEL_COLORS = {
        "DiT": "lightskyblue",
        "FDP (prop>vis)": "sandybrown",
        "DP3-RGB": "steelblue",
        "FDP (pcd>rgb)": "darkgoldenrod",
    }

    for ax, setting in zip(axes, settings):
        tdata = data[setting]
        for i, m in enumerate(models):
            means = [tdata[t][m][0] for t in tasks]
            stds = [tdata[t][m][1] for t in tasks]
            ax.bar(
                x + offsets[i],
                means,
                yerr=stds,
                width=bar_width,
                capsize=capsize,
                edgecolor="black",
                linewidth=0.8,
                alpha=0.9,
                color=MODEL_COLORS.get(m, "gray"),
                label=m if ax is axes[0] else None,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(tasks, rotation=0, fontsize=FONTSIZE)
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.tick_params(axis="y", labelsize=FONTSIZE)
        ax.set_title(setting, fontsize=FONTSIZE, pad=6)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
    axes[0].set_ylabel("Success Rate (%)", fontsize=FONTSIZE)

    handles, labels = axes[0].get_legend_handles_labels()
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
    # plt.show()


if __name__ == "__main__":
    plot_two_panel_bars(DATA, TASKS, MODELS)
