#!/usr/bin/env python3
"""
Two side-by-side 'flat' line plots for ICRA (IEEE style).
Left = RLBench, Right = robomimic.
- X-axis: number of demonstrations (10, 50, 100)
- Y-axis: success rate (%), with per-panel autoscaling by default to look flatter
- Curves: mean across tasks per benchmark for each model
- Bands: ± mean(std) across tasks
- Shared legend across both panels
"""

import numpy as np
import matplotlib.pyplot as plt

# Embed TrueType fonts in PDF/PS for better compatibility
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Style to match radial plots (bump label and legend sizes)
plt.rcParams.update(
    {
        "font.size": 16,
        "axes.labelsize": 24,  # was 16
        "legend.fontsize": 24,  # was 16
    }
)

# Consistent color palette (navy for FDP to match radial markers)
MODEL_COLORS = {
    "DiT": "lightskyblue",  # blue
    "UNet": "navy",
    "DiT-cfg": "#2ca02c",  # green
    "POCO": "#d62728",  # red
    "FDP": "sandybrown",  # navy to match radial plots
}

# Display names for legend
DISPLAY_LABELS = {"DiT": "DP-DiT", "UNet": "DP-UNet"}

# ---------------- Data ----------------
RLBench = {
    "OpenBox": {
        10: {
            "DiT": (21.0, 2.0),
            "UNet": (7.5, 0.7),
            "DiT-cfg": (20.3, 4.0),
            "POCO": (27.7, 4.9),
            "FDP": (59.0, 4.0),
        },
        50: {
            "DiT": (86.0, 1.7),
            "UNet": (86.0, 1.0),
            "DiT-cfg": (86.0, 2.6),
            "POCO": (87.3, 0.6),
            "FDP": (90.0, 2.6),
        },
        100: {
            "DiT": (98.3, 1.5),
            "UNet": (93.0, 1.0),
            "DiT-cfg": (92.3, 2.5),
            "POCO": (98.3, 1.5),
            "FDP": (91.3, 4.5),
        },
    },
    "CloseBox": {
        10: {
            "DiT": (25.7, 5.9),
            "UNet": (30.0, 6.2),
            "DiT-cfg": (19.7, 4.7),
            "POCO": (29.7, 3.5),
            "FDP": (71.7, 6.8),
        },
        50: {
            "DiT": (79.7, 1.2),
            "UNet": (70.0, 3.6),
            "DiT-cfg": (75.0, 3.5),
            "POCO": (79.7, 1.2),
            "FDP": (87.7, 3.1),
        },
        100: {
            "DiT": (85.7, 1.5),
            "UNet": (83.7, 3.8),
            "DiT-cfg": (88.7, 1.5),
            "POCO": (88.3, 1.5),
            "FDP": (88.3, 2.9),
        },
    },
    "OpenDoor": {
        10: {
            "DiT": (24.67, 4.16),
            "UNet": (7.7, 1.5),
            "DiT-cfg": (12.7, 1.5),
            "POCO": (13.0, 4.4),
            "FDP": (42.0, 5.2),
        },
        50: {
            "DiT": (44.0, 1.7),
            "UNet": (11.3, 3.5),
            "DiT-cfg": (22.3, 9.3),
            "POCO": (38.0, 5.0),
            "FDP": (54.7, 5.0),
        },
        100: {
            "DiT": (44.7, 4.2),
            "UNet": (23.3, 3.5),
            "DiT-cfg": (60.0, 0.0),
            "POCO": (42.0, 2.6),
            "FDP": (65.0, 2.6),
        },
    },
    "CloseDoor": {
        10: {
            "DiT": (2.0, 1.0),
            "UNet": (3.0, 1.0),
            "DiT-cfg": (0.0, 0.0),
            "POCO": (4.3, 0.6),
            "FDP": (9.0, 1.7),
        },
        50: {
            "DiT": (0.0, 0.0),
            "UNet": (7.3, 1.5),
            "DiT-cfg": (1.7, 0.6),
            "POCO": (1.7, 0.6),
            "FDP": (6.7, 3.5),
        },
        100: {
            "DiT": (2.7, 1.5),
            "UNet": (8.0, 0.0),
            "DiT-cfg": (5.0, 0.0),
            "POCO": (5.0, 2.6),
            "FDP": (9.0, 1.0),
        },
    },
    "Basketball in Hoop": {
        10: {
            "DiT": (1.7, 1.5),
            "UNet": (2.7, 1.5),
            "DiT-cfg": (1.7, 1.2),
            "POCO": (2.0, 1.0),
            "FDP": (10.7, 2.5),
        },
        50: {
            "DiT": (18.0, 3.5),
            "UNet": (17.0, 1.0),
            "DiT-cfg": (13.7, 5.5),
            "POCO": (20.7, 4.2),
            "FDP": (47.3, 3.2),
        },
        100: {
            "DiT": (38.7, 4.2),
            "UNet": (34.3, 4.2),
            "DiT-cfg": (46.0, 4.0),
            "POCO": (42.7, 4.0),
            "FDP": (63.3, 3.8),
        },
    },
}

robomimic = {
    "Lift lowdim": {
        10: {
            "DiT": (82.3, 3.1),
            "UNet": (98.0, 1.7),
            "DiT-cfg": (90.3, 1.5),
            "POCO": (83.3, 3.2),
            "FDP": (96.3, 1.5),
        },
        50: {
            "DiT": (95.3, 1.5),
            "UNet": (100.0, 0.0),
            "DiT-cfg": (91.7, 1.5),
            "POCO": (96.3, 0.6),
            "FDP": (99.7, 0.6),
        },
        100: {
            "DiT": (99.0, 1.7),
            "UNet": (99.7, 0.6),
            "DiT-cfg": (98.7, 0.6),
            "POCO": (98.7, 1.5),
            "FDP": (99.7, 0.6),
        },
    },
    "Can lowdim": {
        10: {
            "DiT": (51.3, 2.3),
            "UNet": (43.7, 4.0),
            "DiT-cfg": (52.3, 3.5),
            "POCO": (58.3, 1.2),
            "FDP": (79.7, 3.5),
        },
        50: {
            "DiT": (95.0, 1.7),
            "UNet": (93.3, 0.6),
            "DiT-cfg": (97.3, 3.8),
            "POCO": (95.3, 1.2),
            "FDP": (98.3, 1.2),
        },
        100: {
            "DiT": (99.0, 1.0),
            "UNet": (98.3, 1.5),
            "DiT-cfg": (98.7, 1.5),
            "POCO": (98.7, 1.5),
            "FDP": (99.7, 0.6),
        },
    },
    "Square lowdim": {
        10: {
            "DiT": (14.0, 4.4),
            "UNet": (15.0, 2.6),
            "DiT-cfg": (14.3, 6.5),
            "POCO": (15.3, 4.2),
            "FDP": (14.7, 4.9),
        },
        50: {
            "DiT": (65.7, 2.9),
            "UNet": (65.0, 4.0),
            "DiT-cfg": (65.3, 3.5),
            "POCO": (64.7, 2.1),
            "FDP": (69.3, 2.5),
        },
        100: {
            "DiT": (80.3, 4.6),
            "UNet": (82.3, 7.4),
            "DiT-cfg": (80.0, 3.0),
            "POCO": (76.3, 6.0),
            "FDP": (80.7, 1.2),
        },
    },
    "Toolhang lowdim": {
        10: {
            "DiT": (4.3, 1.2),
            "UNet": (0.7, 1.2),
            "DiT-cfg": (4.0, 2.6),
            "POCO": (3.0, 1.0),
            "FDP": (0.3, 0.6),
        },
        50: {
            "DiT": (43.3, 8.6),
            "UNet": (41.0, 2.6),
            "DiT-cfg": (39.3, 4.2),
            "POCO": (42.7, 1.2),
            "FDP": (26.7, 3.2),
        },
        100: {
            "DiT": (60.0, 7.5),
            "UNet": (54.7, 3.5),
            "DiT-cfg": (60.7, 3.5),
            "POCO": (55.7, 7.5),
            "FDP": (45.7, 3.8),
        },
    },
}

MODELS = ["DiT", "UNet", "DiT-cfg", "POCO", "FDP"]
DEMOS = [10, 50, 100]


def aggregate(group_dict, models=MODELS, demos=DEMOS):
    """Return dict: model -> (xs, mean_over_tasks, mean_std_over_tasks)."""
    out = {}
    for m in models:
        xs, ys, es = [], [], []
        for d in demos:
            vals, stds = [], []
            for task, dmap in group_dict.items():
                if d in dmap and m in dmap[d]:
                    mean, std = dmap[d][m]
                    vals.append(mean)
                    stds.append(std)
            if vals:
                xs.append(d)
                ys.append(float(np.mean(vals)))
                es.append(float(np.mean(stds)))
        if xs:
            out[m] = (np.array(xs, float), np.array(ys, float), np.array(es, float))
    return out


def plot_side_by_side(
    agg_left,
    agg_right,
    models=MODELS,
    sharey=False,
    label_fs=20,  # was 16
    tick_fs=15,  # was 14
    legend_fs=20,  # was 16
    left_title="RLBench",
    right_title="Robomimic",
    png_out="lineplots_rlbench_robomimic_flat.png",
    pdf_out="lineplots_rlbench_robomimic_flat.pdf",
):
    # Flatter figure (reduced height)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), dpi=250, sharey=sharey)

    def style_axis(ax, ylabel=False):
        ax.set_xlim(5, 105)
        ax.set_xticks([10, 50, 100])
        ax.set_xlabel("Number of demonstrations", fontsize=label_fs)
        if ylabel:
            ax.set_ylabel("Success Rate (%)", fontsize=label_fs)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        ax.tick_params(axis="both", labelsize=tick_fs)
        ax.grid(False)

    ax = axes[0]
    for m in models:
        if m in agg_left:
            xs, ys, es = agg_left[m]
            color = MODEL_COLORS.get(m, None)
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2,
                label=DISPLAY_LABELS.get(m, m),
                color=color,
            )
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.15)
    style_axis(ax, ylabel=True)
    if left_title:
        ax.set_title(left_title, pad=4, fontsize=label_fs)

    ax2 = axes[1]
    for m in models:
        if m in agg_right:
            xs, ys, es = agg_right[m]
            color = MODEL_COLORS.get(m, None)
            ax2.plot(
                xs,
                ys,
                marker="o",
                linewidth=2,
                label=DISPLAY_LABELS.get(m, m),
                color=color,
            )
            ax2.fill_between(xs, ys - es, ys + es, color=color, alpha=0.15)
    style_axis(ax2, ylabel=False)
    if right_title:
        ax2.set_title(right_title, pad=4, fontsize=label_fs)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len([m for m in models if m in agg_left or m in agg_right]),
        frameon=False,
        fontsize=legend_fs,
        bbox_to_anchor=(0.5, 1.05),
    )

    # Leave a touch more room for the legend in a shorter fig
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(png_out, bbox_inches="tight", dpi=300)
    plt.savefig(pdf_out, bbox_inches="tight")
    # Uncomment if running interactively: plt.show()


def main():
    agg_rlb = aggregate(RLBench)
    agg_rbm = aggregate(robomimic)

    # Flattest look: independent y-scales
    plot_side_by_side(
        agg_rlb,
        agg_rbm,
        sharey=False,
        png_out="lineplots_scale.png",
        pdf_out="lineplots_scale.pdf",
    )

    # If you prefer identical y-scales for direct comparison, set sharey=True:
    # plot_side_by_side(agg_rlb, agg_rbm, sharey=True,
    #                   png_out="lineplots_rlbench_robomimic_same_scale.png",
    #                   pdf_out="lineplots_rlbench_robomimic_same_scale.pdf")


if __name__ == "__main__":
    main()
