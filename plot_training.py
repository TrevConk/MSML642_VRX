
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Configuration
INPUT = Path("models/td3_curriculum_v4/monitor.csv")
OUTPUT = Path("validation/report_figures")

WINDOW = 1000
DPI = 300

OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "figure.figsize": (10, 4.5),
})


# Load training data
with INPUT.open() as f:
    next(f)
    rows = list(csv.DictReader(f))

episode_lengths = np.array([
    int(row["l"]) for row in rows
])

steps = np.cumsum(episode_lengths)

rewards = np.array([
    float(row["r"]) for row in rows
])

success = np.array([
    row["success"].lower() == "true"
    for row in rows
], dtype=float)


def rolling_mean(values, window):
    result = np.empty(len(values))

    for i in range(len(values)):
        start = np.searchsorted(
            steps,
            steps[i] - window,
            side="right"
        )

        result[i] = np.mean(values[start:i + 1])

    return result


# Nominal curriculum boundaries
boundaries = [2000, 10000, 30000, 40000]

stages = [
    (0, 2000, "S1"),
    (2000, 10000, "S2"),
    (10000, 30000, "S3"),
    (30000, 40000, "S4"),
    (40000, 50000, "S5"),
]


def format_axis(ax):

    for boundary in boundaries:
        ax.axvline(
            boundary,
            color="black",
            linestyle="--",
            linewidth=0.9,
            alpha=0.6
        )

    for start, end, name in stages:
        ax.text(
            (start + end) / 2,
            1.02,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=10
        )

    ax.set_xlim(0, 50000)
    ax.set_xlabel("Training timesteps")
    ax.grid(alpha=0.25)


def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{name}.png",
        dpi=DPI,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# Figure 1: Training reward
fig, ax = plt.subplots()

ax.scatter(
    steps,
    rewards,
    s=8,
    color="tab:blue",
    alpha=0.20,
    label="Episode reward"
)

ax.plot(
    steps,
    rolling_mean(rewards, WINDOW),
    color="tab:blue",
    linewidth=1.8,
    label=f"{WINDOW}-step rolling average"
)

ax.set_ylabel("Episode reward")
ax.legend(loc="best")

format_axis(ax)
save_figure(fig, "training_reward")


# Figure 2: Training success rate
fig, ax = plt.subplots()

ax.plot(
    steps,
    rolling_mean(success, WINDOW) * 100,
    color="tab:blue",
    linewidth=1.8,
    label=f"{WINDOW}-step rolling average"
)

ax.set_ylabel("Success rate (%)")
ax.set_ylim(0, 105)
ax.legend(loc="lower left")

format_axis(ax)
save_figure(fig, "training_success")


print(f"Completed episodes: {len(rows)}")
print(f"Completed steps: {steps[-1]}")
print(f"Overall success: {success.mean() * 100:.1f}%")
print(f"Figures saved to: {OUTPUT}")
