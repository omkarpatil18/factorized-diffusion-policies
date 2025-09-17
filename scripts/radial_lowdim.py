#!/usr/bin/env python3
import math, numpy as np, matplotlib.pyplot as plt

# Embed TrueType fonts in PDF/PS for better compatibility
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from matplotlib.lines import Line2D
from textwrap import fill

DATA_FULL = {
    "Lift": {
        "DiT": (82.3, 3.1),
        "Prop > Vis": (96.3, 1.5),
        "Vis > Prop": None,
    },
    "Can": {
        "DiT": (51.3, 2.3),
        "Prop > Vis": (79.7, 3.5),
        "Vis > Prop": None,
    },
    "Square": {
        "DiT": (65.7, 2.9),
        "Prop > Vis": None,
        "Vis > Prop": (69.3, 2.5),
    },
    "Toolhang": {
        "DiT": (43.3, 8.6),
        "Prop > Vis": None,
        "Vis > Prop": (37.7, 6.7),
    },
    "Door": {"DiT": (62.7, 4.7), "Prop > Vis": (74.3, 3.1)},
    "Pen": {"DiT": (55.3, 10.4), "Prop > Vis": (62.3, 4.7)},
    "Hammer": {"DiT": (39.0, 4.0), "Prop > Vis": (51.7, 6.4)},
    "Relocate": {"DiT": (88.7, 4.5), "Prop > Vis": (63.0, 6.9)},
}
LEFT_TASKS = [
    "Lift",
    "Can",
    "Square",
    "Toolhang",
]
RIGHT_TASKS = ["Door", "Pen", "Relocate", "Hammer"]


def wrap_label(s, width=14):
    return fill(s, width=width)


def get_series(task_key):
    t = DATA_FULL[task_key]
    dit = t.get("DiT", None)
    pv = t.get("Prop > Vis", None)
    vp = t.get("Vis > Prop", None)
    if pv is not None:
        return dit, pv, "pv"
    if vp is not None:
        return dit, vp, "vp"
    return dit, None, None


def build_arrays(task_list):
    means_d, stds_d, means_f, stds_f, tags = [], [], [], [], []
    for tk in task_list:
        d, f, tg = get_series(tk)
        if d is None:
            means_d.append(np.nan)
            stds_d.append(np.nan)
        else:
            means_d.append(float(d[0]))
            stds_d.append(float(d[1]))
        if f is None:
            means_f.append(np.nan)
            stds_f.append(np.nan)
        else:
            means_f.append(float(f[0]))
            stds_f.append(float(f[1]))
        tags.append(tg)
    return (
        np.array(means_d),
        np.array(stds_d),
        np.array(means_f),
        np.array(stds_f),
        np.array(tags, dtype=object),
    )


def make_angles(n_left, n_right, gap=0.06):
    """Return theta angles so that left tasks occupy the left hemisphere and right tasks the right,
    with equal spacing. This works with set_theta_offset(pi/2) and set_theta_direction(-1).

    Define phi as the desired display angle measured clockwise from the top (0 at top).
    With the chosen matplotlib settings, theta = phi.
    """
    # Desired display angles (phi): right hemisphere [0, pi], left hemisphere [pi, 2*pi]
    phi_right = np.linspace(0.0 + gap, np.pi - gap, n_right)
    phi_left = np.linspace(np.pi + gap, 2 * np.pi - gap, n_left)

    theta_right = phi_right
    theta_left = phi_left
    return np.concatenate([theta_left, theta_right])


def plot_grouped_radial(out_png, out_pdf, rmax=100, tick_step=10):
    tasks = LEFT_TASKS + RIGHT_TASKS
    nL, nR = len(LEFT_TASKS), len(RIGHT_TASKS)
    angles = make_angles(nL, nR, gap=0.75)
    angles_closed = np.r_[angles, angles[0]]
    dL_m, dL_s, fL_m, fL_s, tL = build_arrays(LEFT_TASKS)
    dR_m, dR_s, fR_m, fR_s, tR = build_arrays(RIGHT_TASKS)
    dit_m = np.r_[dL_m, dR_m]
    dit_s = np.r_[dL_s, dR_s]
    fdp_m = np.r_[fL_m, fR_m]
    fdp_s = np.r_[fL_s, fR_s]
    tags = np.r_[tL, tR]
    dit_m_c = np.r_[dit_m, dit_m[0]]
    fdp_m_c = np.r_[fdp_m, fdp_m[0]]
    dit_low_c = np.r_[
        np.clip(dit_m - dit_s, 0, rmax), np.clip(dit_m - dit_s, 0, rmax)[0]
    ]
    dit_high_c = np.r_[
        np.clip(dit_m + dit_s, 0, rmax), np.clip(dit_m + dit_s, 0, rmax)[0]
    ]
    fdp_low_c = np.r_[
        np.clip(fdp_m - fdp_s, 0, rmax), np.clip(fdp_m - fdp_s, 0, rmax)[0]
    ]
    fdp_high_c = np.r_[
        np.clip(fdp_m + fdp_s, 0, rmax), np.clip(fdp_m + fdp_s, 0, rmax)[0]
    ]

    # Match rlbench plotting style
    fig = plt.figure(figsize=(7.5, 7.5), dpi=250)
    ax = plt.subplot(111, polar=True)
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "legend.fontsize": 20})

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles)
    xtlabels = ax.set_xticklabels([wrap_label(t, 14) for t in tasks], fontsize=18)
    for lbl in xtlabels:
        lbl.set_fontweight("bold")

    ax.set_ylim(0, rmax)
    ax.set_yticks(np.arange(0, rmax + 1e-9, tick_step))
    ax.set_yticklabels([f"{int(v)}" for v in np.arange(0, rmax + 1e-9, tick_step)])
    ax.set_rlabel_position(0)

    # Remove extra guide lines to match reference style
    # ax.plot([0, 0], [0, rmax], linewidth=0.8, alpha=0.4, color="gray")
    # ax.plot([np.pi, np.pi], [0, rmax], linewidth=0.8, alpha=0.4, color="gray")

    ax.fill_between(angles_closed, dit_low_c, dit_high_c, alpha=0.30)
    ax.fill_between(angles_closed, fdp_low_c, fdp_high_c, alpha=0.15)

    (line_dit,) = ax.plot(angles_closed, dit_m_c, linewidth=2, label="DP-DiT")
    (line_fdp,) = ax.plot(angles_closed, fdp_m_c, linewidth=2, label="FDP")

    for a, r, tg in zip(angles, fdp_m, tags):
        if np.isfinite(r) and tg is not None:
            ax.scatter(
                [a],
                [r],
                marker=("^" if tg == "pv" else "s"),
                s=81,  # medium size to match rlbench style
                zorder=6,
                facecolors="maroon",
                edgecolors="maroon",
            )

    # Remove extra DiT point markers to match reference style
    # for a, r in zip(angles, dit_m):
    #     if np.isfinite(r):
    #         ax.plot([a], [r], marker="o", markersize=3, color=line_dit.get_color())

    # Legend: keep four simple entries and place them on one row so markers sit beside labels
    leg = ax.legend(
        handles=[
            line_dit,
            line_fdp,
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="none",
                markersize=9,
                label="FDP: prop>vis",
                markerfacecolor="maroon",
                markeredgecolor="maroon",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="none",
                markersize=9,
                label="FDP: vis>prop",
                markerfacecolor="maroon",
                markeredgecolor="maroon",
            ),
        ],
        loc="upper center",
    bbox_to_anchor=(0.5, 1.06),
    ncol=2,
    fontsize=20,
    columnspacing=0.6,
    handletextpad=0.4,
    labelspacing=0.3,
    borderaxespad=0.2,
    )
    # Keep circle size identical to rlbench by excluding legend from layout calculations
    try:
        leg.set_in_layout(False)
    except Exception:
        pass

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_grouped_radial(
        "radial_lowdim.png",
        "radial_lowdim.pdf",
        rmax=100,
        tick_step=10,
    )
