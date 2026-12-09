"""Compile paired checkpoint results into report-ready Markdown tables."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


TASKS = {
    "waypoint": ("Waypoint navigation", "waypoint_paired_fixed_sweep", (0., 0.6, 1.2), 10),
    "wayfinding": ("VRX Wayfinding", "wayfinding_paired_fixed_c1.2", (1.2,), 5),
    "stationkeeping": ("VRX Station Keeping", "stationkeeping_paired_fixed_c1.2", (1.2,), 5),
}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def format_metric(row, key, decimals=2):
    value = row[key]
    return f"{float(value):.{decimals}f}" if value else "—"


def check_pairs(episodes, speeds, count, controllers):
    paired = defaultdict(dict)
    for row in episodes:
        point = float(row["regime_mps"]), int(row["seed"])
        if row["controller"] in paired[point]:
            raise ValueError(f"Duplicate rollout for {point} and {row['controller']}")
        paired[point][row["controller"]] = row
    if set(paired) != {(speed, seed) for speed in speeds for seed in range(42, 42 + count)}:
        raise ValueError("The rollout CSV is missing benchmark scenarios")
    for point, pair in paired.items():
        if set(pair) != controllers:
            raise ValueError(f"Missing controller in scenario {point}")
        currents = {(r["current_east_mps"], r["current_north_mps"]) for r in pair.values()}
        if len(currents) != 1 or any(not math.isclose(float(r["current_mps"]), point[0])
                                     for r in pair.values()):
            raise ValueError(f"Inconsistent current in scenario {point}")
        if len({(r.get("route_gps"), r.get("route_enu_m")) for r in pair.values()}) != 1:
            raise ValueError(f"Inconsistent waypoint route in scenario {point}")


def result_lines(root, task, spec, controllers):
    title, stem, speeds, count = spec
    episodes = read_csv(root / "eval" / f"{stem}_episodes.csv")
    summary = read_csv(root / "eval" / f"{stem}_summary.csv")
    check_pairs(episodes, speeds, count, controllers)
    if len(summary) != len(speeds) * len(controllers):
        raise ValueError(f"Incomplete summary for {title}")
    details = (
        "| Initial (m) | First 30 s RMS (m) | Full RMS (m) | Hold RMS (m) | Hold yaw error (°) | Holds completed |"
        if task == "stationkeeping" else "| Mean CTE (m) |"
    )
    extra_columns = 6 if task == "stationkeeping" else 1
    yield f"## {title}"
    yield ""
    yield f"| Current (m/s) | Controller | Success | Steps | Final distance (m) {details} Mean return |"
    yield "| " + " | ".join(["---:", "---"] + ["---:"] * (4 + extra_columns)) + " |"
    for row in summary:
        label = row["controller"]
        label = "PD" if label == "pd" else ("TD3 final" if label == "final" else label.replace("step_", "TD3 "))
        total = int(row["episodes"])
        successes = round(float(row["success_pct"]) * total / 100)
        values = [
            format_metric(row, "regime_mps", 1), label, f"{successes}/{total}",
            format_metric(row, "steps", 1), format_metric(row, "final_dist_m"),
        ]
        if task == "stationkeeping":
            values.extend(format_metric(row, key) for key in (
                "initial_dist_m", "first_30s_rms_m", "rms_position_error_m", "hold_rms_position_error_m",
                "hold_mean_heading_error_deg",
            ))
            values.append(f"{round(float(row['hold_completed']) * total)}/{total}")
        else:
            values.append(format_metric(row, "mean_cte_m"))
        values.append(format_metric(row, "reward"))
        yield "| " + " | ".join(values) + " |"
    yield ""
    links = [f"[Episode CSV](eval/{stem}_episodes.csv)", f"[Summary CSV](eval/{stem}_summary.csv)"]
    if any((root / "eval/png").glob(f"{task}_*.png")):
        links.append("[Individual trajectory PNGs](eval/png/)")
    else:
        links.extend(f"[{speed:g} m/s trajectories](eval/{task}_paired_fixed_c{speed:g}.png)" for speed in speeds)
    yield " · ".join(links)
    yield ""


def checkpoint_selection(root, controllers):
    """Rank unified models with equal weight on the three task success rates."""
    scores = defaultdict(float)
    hold_errors = {}
    for task, (_, stem, _, _) in TASKS.items():
        rows = read_csv(root / "eval" / f"{stem}_summary.csv")
        rates = defaultdict(list)
        for row in rows:
            label = row["controller"]
            rates[label].append(float(row["success_pct"]))
            if task == "stationkeeping":
                hold_errors[label] = float(row["hold_rms_position_error_m"] or "inf")
        for label, task_rates in rates.items():
            scores[label] += sum(task_rates) / len(task_rates) / len(TASKS)
    best = min(controllers - {"pd"}, key=lambda label: (-scores[label], hold_errors[label], label))
    path = "" if best == "final" else f"savepoints/{best}/"
    label = "Final TD3" if best == "final" else f"TD3 at {int(best.split('_')[1]):,} steps"
    return (
        f"[{label}]({path}td3_wamv.zip) has the highest balanced success score ({scores[best]:.1f}%). "
        "The score weights the three tasks equally, with the three currents averaged within "
        f"Waypoint. Post-arrival position RMS breaks ties. [Matching normalizer]({path}vec_normalize.pkl)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    root = args.model_dir
    controllers = {"pd", "final", *(path.name for path in (root / "savepoints").glob("step_*"))}
    lines = [
        "# Residual TD3 checkpoint comparison",
        "",
        "Waypoint scenarios use seeds 42–51 at each of three fixed current speeds. "
        "Wayfinding and Station Keeping use seeds 42–46 at 1.2 m/s. Each seed matches the goal "
        "scenario and horizontal current vector across all controllers. The core benchmarks "
        "use project scoring in Sydney Regatta. Wayfinding uses seeded routes or the VRX reference course.",
        "",
        "Station Keeping allows 60 simulated seconds to enter the 3 m target zone. "
        "The next 30 seconds define the hold, including excursions after arrival. Success requires "
        "a full collision-free hold with RMS position error at most 3 m and mean absolute yaw "
        "error at most 30°. Hold RMS is averaged across completed hold windows. Full RMS includes "
        "the approach. First-30-second RMS uses the original release-to-30-second window.",
        "",
    ]
    for task, spec in TASKS.items():
        lines.extend(result_lines(root, task, spec, controllers))
    lines.extend([
        "## Unified checkpoint selection",
        "",
        checkpoint_selection(root, controllers),
        "",
        "[Final model](td3_wamv.zip) · [Final observation normalization](vec_normalize.pkl) · "
        "[Learning curves](learning_curves.png) · [Benchmark protocol](../../rl_nav/BENCHMARKS.md)",
        "",
    ])
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
