import matplotlib as mpl

mpl.rcParams.update(
    {
        "font.size": 14,  # Sets global font size
        "axes.titlesize": 16,  # Subplot title font
        "axes.labelsize": 14,  # Axis label font
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 13,
    }
)
import matplotlib.pyplot as plt

# Embed TrueType fonts in PDF/PS for better compatibility
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
import numpy as np

# Models and Colors
models = ["DiT", "UNet", "CFG", "POCO", "FDP"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:red"]

# X-axis: Number of demonstrations
x = np.array([10, 50, 100])

# RLBench Data: Mean and Std for 4 tasks, each with 5 models and 3 demo levels
rlbench_means = {
    "OpenBox": [
        [21.0, 86.0, 98.3],
        [7.5, 86.0, 93.0],
        [20.3, 86.0, 92.3],
        [27.7, 87.3, 98.3],
        [59.0, 90.0, 91.3],
    ],
    "CloseBox": [
        [25.7, 79.7, 85.7],
        [30.0, 70.0, 83.7],
        [19.7, 75.0, 88.7],
        [29.7, 79.7, 88.3],
        [71.7, 87.7, 88.3],
    ],
    "OpenDoor": [
        [24.7, 44.0, 44.7],
        [7.7, 11.3, 23.3],
        [12.7, 22.3, 60.0],
        [13.0, 38.0, 42.0],
        [42.0, 54.7, 65.0],
    ],
    "Basketball": [
        [1.7, 18.0, 38.7],
        [2.7, 17.0, 34.3],
        [1.7, 13.7, 46.0],
        [2.0, 20.7, 42.7],
        [10.7, 47.3, 63.3],
    ],
}
rlbench_stds = {
    "OpenBox": [
        [2.0, 1.7, 1.5],
        [0.7, 1.0, 1.0],
        [4.0, 2.6, 2.5],
        [4.9, 0.6, 1.5],
        [4.0, 2.6, 4.5],
    ],
    "CloseBox": [
        [5.9, 1.2, 1.5],
        [6.2, 3.6, 3.8],
        [4.7, 3.5, 1.5],
        [3.5, 1.2, 1.5],
        [6.8, 3.1, 2.9],
    ],
    "OpenDoor": [
        [4.2, 1.7, 4.2],
        [1.5, 3.5, 3.5],
        [1.5, 9.3, 0.0],
        [4.4, 5.0, 2.6],
        [5.2, 5.0, 2.6],
    ],
    "Basketball": [
        [1.5, 3.5, 4.2],
        [1.5, 1.0, 4.2],
        [1.2, 5.5, 4.0],
        [1.0, 4.2, 4.0],
        [2.5, 3.2, 3.8],
    ],
}

# Adroit: [mean, std] pairs for each task × model
adroit_data = {
    "Door": [(62.7, 4.7), (67.3, 4.7), (42.7, 5.5), (58.7, 4.6), (74.3, 3.1)],
    "Pen": [(55.3, 10.4), (63.3, 3.5), (67.7, 3.5), (57.3, 0.6), (62.3, 5.9)],
    "Hammer": [(39.0, 4.0), (47.3, 6.0), (40.7, 2.3), (40.7, 5.5), (51.7, 6.4)],
    "Relocate": [(88.7, 4.5), (56.0, 7.2), (1.3, 0.6), (82.3, 1.2), (63.0, 6.9)],
}
mm_values = {"OpenBox": 17.3, "CloseBox": 36, "OpenDoor": 18, "Basketball": 0.7}


# Modify plot with requested improvements
bar_width = 0.42  # Increased bar width
x_pos = np.arange(len(models))

# Updated model names
model_labels = ["DP-DiT", "DP-UNet", "CFG", "POCO", "FDP(Ours)"]
fig, axs = plt.subplots(2, 4, figsize=(20, 10), sharex=False, dpi=150)

# RLBench plots with grid and larger fonts
for idx, (task, means) in enumerate(rlbench_means.items()):
    ax = axs[0, idx]
    for i, model_means in enumerate(means):
        stds = rlbench_stds[task][i]
        ax.plot(
            x,
            model_means,
            label=model_labels[i],
            marker="o",
            color=colors[i],
            linewidth=2,
        )
        ax.fill_between(
            x,
            np.array(model_means) - np.array(stds),
            np.array(model_means) + np.array(stds),
            alpha=0.2,
            color=colors[i],
        )
    ax.set_title(f"RLBench: {task}", fontsize=14)
    ax.set_xticks(x)
    ax.set_ylim(0, 110)
    ax.grid(True, linestyle="--", alpha=0.6)
    if idx == 0:
        ax.set_ylabel("Performance", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.text(
        0.5,
        -15,
        "Demonstrations",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
    )
    ax.axhline(
        mm_values[task],
        linestyle=(0, (5, 5)),
        color="black",
        linewidth=2,
        label="Base Model (100 demos)",
    )


# Adroit bar plots with grid and larger fonts
model_labels_adr = ["DP-DiT", "DP-UNet", "CFG", "POCO", "FDP"]
for idx, (task, stats) in enumerate(adroit_data.items()):
    ax = axs[1, idx]
    for i in range(len(models)):
        mean, std = stats[i]
        ax.bar(
            x_pos[i],
            mean,
            yerr=std,
            capsize=10,
            width=bar_width,
            color=colors[i],
            edgecolor="black",
            linewidth=0.8,
        )
    ax.set_title(f"Adroit: {task}", fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_labels_adr, rotation=45, fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(True, linestyle="--", alpha=0.6)
    if idx == 0:
        ax.set_ylabel("Performance", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)

# Shared legend
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(models) + 1, fontsize=13)

fig.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
# plt.savefig("rlbench_adroit.png")
