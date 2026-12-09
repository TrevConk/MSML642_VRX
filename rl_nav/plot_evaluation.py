
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


INPUT = Path("validation/v4_final")
OUTPUT = Path("validation/report_figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

DPI = 300

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
})


# Load original evaluation results
results = {}

for file in INPUT.rglob("*_summary.csv"):
    with file.open() as f:
        for row in csv.DictReader(f):

            key = (
                row["task"],
                float(row["regime_mps"]),
                row["controller"]
            )

            results[key] = row


conditions = [
    ("waypoint", 0.0),
    ("waypoint", 0.6),
    ("waypoint", 1.2),
    ("wayfinding", 1.2),
    ("stationkeeping", 1.2)
]

labels = [
    "Waypoint\n0.0 m/s",
    "Waypoint\n0.6 m/s",
    "Waypoint\n1.2 m/s",
    "Wayfinding\n1.2 m/s",
    "Station keeping\n1.2 m/s"
]


def get_values(conditions, controller, metric):

    return [
        float(results[(task, speed, controller)][metric])
        for task, speed in conditions
    ]


def grouped_bars(ax, pd, td3, labels, ylabel,
                 decimals=1):

    x = np.arange(len(labels))
    width = 0.35

    bars_pd = ax.bar(
        x - width / 2,
        pd,
        width,
        label="PD",
        color="tab:blue"
    )

    bars_td3 = ax.bar(
        x + width / 2,
        td3,
        width,
        label="TD3",
        color="tab:orange"
    )

    ax.bar_label(
        bars_pd,
        fmt=f"%.{decimals}f",
        padding=3,
        fontsize=9
    )

    ax.bar_label(
        bars_td3,
        fmt=f"%.{decimals}f",
        padding=3,
        fontsize=9
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(max(pd), max(td3)) * 1.2)
    ax.legend()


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


# Figure 1: Evaluation success rate

fig, ax = plt.subplots(figsize=(10, 4.5))

grouped_bars(
    ax,
    get_values(conditions, "pd", "success_pct"),
    get_values(conditions, "td3", "success_pct"),
    labels,
    "Success rate (%)",
    decimals=0
)

ax.set_ylim(0, 115)

save_figure(fig, "evaluation_success")


# Figure 2: Navigation performance

nav_conditions = conditions[:4]
nav_labels = labels[:4]

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.5)
)

grouped_bars(
    axes[0],
    get_values(nav_conditions, "pd", "steps"),
    get_values(nav_conditions, "td3", "steps"),
    nav_labels,
    "Mean episode length (steps)"
)

axes[0].set_title("(a) Episode length")

grouped_bars(
    axes[1],
    get_values(nav_conditions, "pd", "mean_cte_m"),
    get_values(nav_conditions, "td3", "mean_cte_m"),
    nav_labels,
    "Mean cross-track error (m)",
    decimals=2
)

axes[1].set_title("(b) Cross-track error")

save_figure(fig, "navigation_performance")


# Figure 3: Station keeping performance

station = [("stationkeeping", 1.2)]
station_labels = ["1.2 m/s"]

fig, axes = plt.subplots(
    1, 2,
    figsize=(8, 4.5)
)

grouped_bars(
    axes[0],
    get_values(
        station, "pd", "hold_rms_position_error_m"
    ),
    get_values(
        station, "td3", "hold_rms_position_error_m"
    ),
    station_labels,
    "RMS position error (m)",
    decimals=2
)

axes[0].axhline(
    3.0,
    color="black",
    linestyle="--",
    label="Acceptance limit"
)

axes[0].set_title("(a) Position error")
axes[0].set_ylim(0, 7)
axes[0].legend()


grouped_bars(
    axes[1],
    get_values(
        station, "pd", "hold_mean_heading_error_deg"
    ),
    get_values(
        station, "td3", "hold_mean_heading_error_deg"
    ),
    station_labels,
    "Mean absolute heading error (deg)",
    decimals=2
)

axes[1].axhline(
    30.0,
    color="black",
    linestyle="--",
    label="Acceptance limit"
)

axes[1].set_title("(b) Heading error")
axes[1].set_ylim(0, 38)
axes[1].legend()

save_figure(fig, "stationkeeping_performance")


print("Evaluation figures saved to:", OUTPUT)
