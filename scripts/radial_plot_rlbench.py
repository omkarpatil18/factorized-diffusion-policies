#!/usr/bin/env python3
import math
import numpy as np
import matplotlib.pyplot as plt

# Embed TrueType fonts in PDF/PS for better compatibility
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from matplotlib.lines import Line2D
from textwrap import fill

D = {
    "Turn Tap": {
        "10": {"DiT": (21.3, 6.1), "FDP_pv": (28.7, 3.1), "FDP_vp": None},
        "50": {"DiT": (52.0, 1.0), "FDP_pv": (38.3, 2.1), "FDP_vp": None},
    },
    "Stack Wine": {
        "10": {"DiT": (2.0, 0.0), "FDP_pv": (12.0, 9.2), "FDP_vp": None},
        "50": {"DiT": (41.7, 4.0), "FDP_pv": (50.0, 2.0), "FDP_vp": None},
    },
    "Get Ice from Fridge": {
        "10": {"DiT": (0.0, 0.0), "FDP_pv": (16.7, 9.9), "FDP_vp": None},
        "50": {"DiT": (12.0, 2.0), "FDP_pv": (37.3, 7.0), "FDP_vp": None},
    },
    "Take Tray Out of Oven": {
        "10": {"DiT": (0.0, 0.0), "FDP_pv": (3.0, 1.4), "FDP_vp": None},
        "50": {"DiT": (14.0, 5.3), "FDP_pv": (18.0, 2.0), "FDP_vp": None},
    },
    "Sweep to Dustpan": {
        "10": {"DiT": (13.3, 3.1), "FDP_pv": (51.3, 4.2), "FDP_vp": None},
        "50": {"DiT": (62.0, 5.3), "FDP_pv": (77.3, 3.1), "FDP_vp": None},
    },
    "Water Plants": {
        "10": {"DiT": (2.7, 1.2), "FDP_pv": (18.0, 2.0), "FDP_vp": None},
        "50": {"DiT": (6.0, 3.5), "FDP_pv": (55.3, 9.0), "FDP_vp": None},
    },
    "Open Grill": {
        "10": {"DiT": (4.7, 3.1), "FDP_pv": (10.7, 6.1), "FDP_vp": None},
        "50": {"DiT": (4.0, 2.0), "FDP_pv": (30.7, 8.1), "FDP_vp": None},
    },
    "Reach Target": {
        "10": {"DiT": (10.0, 4.0), "FDP_pv": None, "FDP_vp": (7.3, 3.1)},
        "50": {"DiT": (34.7, 6.1), "FDP_pv": None, "FDP_vp": (50.0, 9.2)},
    },
    "Push Button": {
        "10": {"DiT": (16.0, 5.3), "FDP_pv": None, "FDP_vp": (24.7, 5.0)},
        "50": {"DiT": (76.7, 8.3), "FDP_pv": None, "FDP_vp": (84.7, 6.1)},
    },
    "Slide block to target": {
        "10": {"DiT": (9.3, 3.1), "FDP_pv": None, "FDP_vp": (9.3, 4.2)},
        "50": {"DiT": (20.7, 5.8), "FDP_pv": None, "FDP_vp": (16.7, 7.0)},
    },
    "OpenBox": {
        "10": {"DiT": (21.0, 2.0), "FDP_pv": (59.0, 4.0), "FDP_vp": None},
        "50": {"DiT": (86.0, 1.7), "FDP_pv": (90.0, 2.6), "FDP_vp": None},
    },
    "CloseBox": {
        "10": {"DiT": (25.7, 5.9), "FDP_pv": (71.7, 6.8), "FDP_vp": None},
        "50": {"DiT": (79.7, 1.2), "FDP_pv": (87.7, 3.1), "FDP_vp": None},
    },
    "OpenDoor": {
        "10": {"DiT": (24.67, 4.16), "FDP_pv": (42.0, 5.2), "FDP_vp": None},
        "50": {"DiT": (44.0, 1.7), "FDP_pv": (54.7, 5.0), "FDP_vp": None},
    },
    "Basketball in Hoop": {
        "10": {"DiT": (1.7, 1.5), "FDP_pv": (10.7, 2.5), "FDP_vp": None},
        "50": {"DiT": (18.0, 3.5), "FDP_pv": (47.3, 3.2), "FDP_vp": None},
    },
}
tasks = list(D.keys())


def wrap_label(s, width=14):
    return fill(s, width=width)


def get_series(demo_key, key):
    means, stds = [], []
    for t in tasks:
        val = D[t][demo_key].get(key, None)
        if val is None:
            means.append(np.nan)
            stds.append(np.nan)
        else:
            means.append(float(val[0]))
            stds.append(float(val[1]))
    return np.array(means, float), np.array(stds, float)


def union_fdp(demo_key):
    m_pv, s_pv = get_series(demo_key, "FDP_pv")
    m_vp, s_vp = get_series(demo_key, "FDP_vp")
    m_u = np.where(~np.isnan(m_pv), m_pv, m_vp)
    s_u = np.where(~np.isnan(s_pv), s_pv, s_vp)
    tag = np.where(~np.isnan(m_pv), "pv", np.where(~np.isnan(m_vp), "vp", None))
    return m_u, s_u, tag


def plot_radar(demo_key, outfile_png, outfile_pdf, rmax=100, tick_step=10):
    N = len(tasks)
    angles = np.linspace(0, 2 * math.pi, N, endpoint=False)
    angles_closed = np.r_[angles, angles[0]]

    dit_m, dit_s = get_series(demo_key, "DiT")
    fdp_m, fdp_s, tag = union_fdp(demo_key)

    dit_m_c = np.r_[dit_m, dit_m[0]]
    fdp_m_c = np.r_[fdp_m, fdp_m[0]]

    dit_low = np.clip(dit_m - dit_s, 0, rmax)
    dit_high = np.clip(dit_m + dit_s, 0, rmax)
    fdp_low = np.clip(fdp_m - fdp_s, 0, rmax)
    fdp_high = np.clip(fdp_m + fdp_s, 0, rmax)

    dit_low_c, dit_high_c = np.r_[dit_low, dit_low[0]], np.r_[dit_high, dit_high[0]]
    fdp_low_c, fdp_high_c = np.r_[fdp_low, fdp_low[0]], np.r_[fdp_high, fdp_high[0]]

    plt.figure(figsize=(7.5, 7.5), dpi=250)
    ax = plt.subplot(111, polar=True)

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "legend.fontsize": 14})
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles)
    xticklabels = ax.set_xticklabels([wrap_label(t, 14) for t in tasks], fontsize=18)
    # Make task labels bold
    for lbl in xticklabels:
        lbl.set_fontweight("bold")

    ax.set_ylim(0, rmax)
    ax.set_yticks(np.arange(0, rmax + 1e-9, tick_step))
    ax.set_yticklabels([f"{int(x)}" for x in np.arange(0, rmax + 1e-9, tick_step)])
    ax.set_rlabel_position(0)

    ax.fill_between(
        angles_closed,
        np.r_[np.clip(dit_m - dit_s, 0, rmax), np.clip(dit_m - dit_s, 0, rmax)[0]],
        np.r_[np.clip(dit_m + dit_s, 0, rmax), np.clip(dit_m + dit_s, 0, rmax)[0]],
        alpha=0.30,
    )
    ax.fill_between(
        angles_closed,
        np.r_[np.clip(fdp_m - fdp_s, 0, rmax), np.clip(fdp_m - fdp_s, 0, rmax)[0]],
        np.r_[np.clip(fdp_m + fdp_s, 0, rmax), np.clip(fdp_m + fdp_s, 0, rmax)[0]],
        alpha=0.15,
    )

    (line_dit,) = ax.plot(angles_closed, dit_m_c, linewidth=2, label="DP-DiT")
    (line_fdp,) = ax.plot(angles_closed, fdp_m_c, linewidth=2, label="FDP")

    # Navy markers for both FDP types
    for a, r, t in zip(angles, fdp_m, tag):
        if t in ("pv", "vp") and not np.isnan(r):
            ax.scatter(
                [a],
                [r],
                marker=("^" if t == "pv" else "s"),
                s=81,  # medium size markers (points^2)
                zorder=5,
                facecolors="maroon",
                edgecolors="maroon",
            )

    # No title

    handles = [
        line_dit,
        line_fdp,
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="none",
            markersize=9,  # match medium scatter markers
            label="FDP: prop>vis",
            markerfacecolor="maroon",
            markeredgecolor="maroon",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markersize=9,  # match medium scatter markers
            label="FDP: vis>prop",
            markerfacecolor="maroon",
            markeredgecolor="maroon",
        ),
    ]
    # ax.legend(
    #     handles=handles, loc="upper right", bbox_to_anchor=(1.25, 1.10), fontsize=14
    # )

    plt.tight_layout()
    plt.savefig(outfile_png, bbox_inches="tight", dpi=300)
    plt.savefig(outfile_pdf, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    plot_radar(
        "10",
        "radar_10_demos.png",
        "radar_10_demos.pdf",
        rmax=100,
        tick_step=10,
    )
    plot_radar(
        "50",
        "radar_50_demos.png",
        "radar_50_demos.pdf",
        rmax=100,
        tick_step=10,
    )
