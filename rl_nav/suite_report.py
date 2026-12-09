"""Collect the full validation suite into a per-trial CSV and a Markdown report."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


IDENTIFIERS = ("controller", "checkpoint", "task", "official", "regime_mps", "current_mode",
               "current_speed_mps", "seed", "episode")
METRICS = ("success", "collision", "steps", "sim_seconds", "wall_seconds", "path_length_m", "initial_dist_m", "final_dist_m",
           "mean_cte_m", "first_30s_rms_m", "rms_position_error_m", "hold_rms_position_error_m",
           "hold_mean_heading_error_deg", "hold_completed", "reward", "official_state",
           "official_release_elapsed_s", "official_elapsed_s", "official_score")


def read_trials(root, base_seed):
    trials = []
    seen = set()
    for path in sorted(root.glob("**/*_episodes.csv")):
        relative = path.relative_to(root)
        parts = relative.parts[2:] if relative.parts[0] == "workers" else relative.parts
        official = parts[0] == "official"
        with path.open(newline="", encoding="utf-8") as handle:
            for source in csv.DictReader(handle):
                label = source["controller"]
                checkpoint = ""
                if label != "pd":
                    checkpoint = parts[4] if official else source.get("checkpoint") or label
                row = dict(
                    controller="pd" if label == "pd" else "td3", checkpoint=checkpoint,
                    task=source["task"], official=official, regime_mps=float(source["regime_mps"]),
                    current_mode="fixed" if official or source["fixed_current"] == "True" else "sampled",
                    current_speed_mps=float(source["current_mps"]),
                    seed=int(source["seed"]), episode=int(source["seed"]) - base_seed + 1,
                )
                key = tuple(row[column] for column in IDENTIFIERS)
                if key in seen:
                    raise ValueError(f"Duplicate rollout {key} in {relative}")
                seen.add(key)
                row.update({key: value for key, value in source.items() if key not in row})
                row["source_csv"] = relative.as_posix()
                trials.append(row)
    return trials


def write_report(root, trials, complete):
    groups = defaultdict(list)
    for row in trials:
        label = row["checkpoint"] or "PD"
        groups[row["official"], row["task"], row["current_mode"], row["regime_mps"], label].append(row)
    lines = [
        "# Validation suite results",
        "",
        f"{len(trials)} trials {'completed' if complete else 'recorded so far'}. "
        "[Per-trial CSV](all_trials_summary.csv)",
        "",
        "| Mode | Task | Current (m/s) | Controller/checkpoint | Success | Mean steps | "
        "Mean final distance (m) | Mean CTE (m) | Hold RMS (m) | Hold yaw (°) | "
        "Mean return | Latest VRX score | Failure reasons |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    columns = ("steps", "final_dist_m", "mean_cte_m", "hold_rms_position_error_m",
               "hold_mean_heading_error_deg", "reward", "official_score")
    for (official, task, mode, speed, label), rows in sorted(groups.items()):
        values = []
        for column in columns:
            numeric = [float(row[column]) for row in rows if row.get(column, "") != ""]
            values.append(f"{mean(numeric):.2f}" if numeric else "—")
        successes = sum(row["success"] == "True" for row in rows)
        failures = Counter(row.get("termination_reason") or "unclassified"
                           for row in rows if row["success"] != "True")
        reasons = ", ".join(f"{reason}: {count}" for reason, count in sorted(failures.items()))
        current = f"0–{speed:g} sampled" if mode == "sampled" else f"{speed:g} fixed"
        cells = ["Official" if official else "Project", task, current, label,
                 f"{successes}/{len(rows)}", *values, reasons or "—"]
        lines.append("| " + " | ".join(cells) + " |")
    temporary = root / ".suite_report.md.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(root / "suite_report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--expected-trials", type=int)
    args = parser.parse_args()
    trials = read_trials(args.root, args.base_seed)
    if args.complete and not trials:
        parser.error("No completed rollouts found")
    if args.expected_trials is not None and len(trials) != args.expected_trials:
        parser.error(f"Expected {args.expected_trials} trials, found {len(trials)}")
    if args.complete and any(
        row["official"] and (row.get("official_state") != "finished" or
                            not row.get("official_release_elapsed_s") or
                            not 0 <= float(row["official_release_elapsed_s"]) <= 1.0 or
                            not row.get("official_score"))
        for row in trials
    ):
        parser.error("Official trials must start at VRX release and record a finished native score")
    extra_columns = sorted(set().union(*(row.keys() for row in trials)) - set(IDENTIFIERS + METRICS))
    temporary = args.root / ".all_trials_summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*IDENTIFIERS, *METRICS, *extra_columns])
        writer.writeheader()
        writer.writerows(trials)
    temporary.replace(args.root / "all_trials_summary.csv")
    write_report(args.root, trials, args.complete)


if __name__ == "__main__":
    main()
