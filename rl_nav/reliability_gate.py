"""Summarize reliability ablations and select on development data."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def ablation_gate(root, summarize_only):
    rows = []
    for path in sorted(root.glob("*/*/*/*_episodes.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise SystemExit("No ablation trials recorded")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "ablation_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    scenarios = defaultdict(list)
    for row in rows:
        groups[row["task"], row["regime_mps"], row["controller_profile"], row["controller"]].append(row)
        scenarios[row["task"], row["regime_mps"], row["seed"]].append(row)
    lines = ["# Paired reliability ablations", "",
             "| Task | Current (m/s) | Profile | Controller | Passes | Mean steps | Mean CTE (m) | "
             "Hold RMS (m) | Hold yaw (°) | Failure reasons |",
             "|---|---:|---|---|---:|---:|---:|---:|---:|---|"]
    for key, trials in sorted(groups.items()):
        successes = sum(trial["success"] == "True" for trial in trials)
        values = []
        for column in ("steps", "mean_cte_m", "hold_rms_position_error_m", "hold_mean_heading_error_deg"):
            numeric = [float(trial[column]) for trial in trials if trial.get(column)]
            values.append(f"{mean(numeric):.2f}" if numeric else "—")
        reasons = Counter(trial["termination_reason"] for trial in trials if trial["success"] != "True")
        reason_text = ", ".join(f"{name}: {count}" for name, count in sorted(reasons.items()))
        lines.append("| " + " | ".join(
            (*key, f"{successes}/{len(trials)}", *values, reason_text or "—")
        ) + " |")
    complete = len(scenarios) == 27 and all(
        len(pair) == 4
        and {(row["controller_profile"], row["controller"]) for row in pair}
        == {("baseline", "pd"), ("baseline", "td3"), ("reliability", "pd"), ("reliability", "td3")}
        and len({(row["current_east_mps"], row["current_north_mps"], row.get("route_gps")) for row in pair}) == 1
        for pair in scenarios.values()
    )
    failures = [r for r in rows if r["controller_profile"] == "reliability" and r["success"] != "True"]
    lines.extend(["", f"Gate: {'PASS' if complete and not failures else 'OPEN'}. "
                  f"{len(rows)} trials recorded and {len(failures)} candidate failures."])
    (root / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not summarize_only and (not complete or failures):
        raise SystemExit("Reliability gate remains open. Training was not launched.")


def select_checkpoint(root):
    cells = defaultdict(lambda: defaultdict(list))
    with (root / "all_trials_summary.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["controller"] == "td3" and row["official"] == "False":
                cells[row["checkpoint"]][row["task"], row["current_speed_mps"]].append(row)
    if len(cells) != 6 or any(len(groups) != 9 for groups in cells.values()):
        raise SystemExit("Incomplete development suite")
    scores = {}
    for checkpoint, groups in cells.items():
        rates = [mean(row["success"] == "True" for row in rows) for rows in groups.values()]
        rollouts = [row for rows in groups.values() for row in rows]
        scores[checkpoint] = (min(rates), mean(rates),
                              -mean(row["collision"] == "True" for row in rollouts),
                              -mean(float(row["steps"]) for row in rollouts))
    best = max(scores, key=scores.get)
    (root / "selected_checkpoint.txt").write_text(best + "\n", encoding="utf-8")
    print(f"Development-selected checkpoint: {best}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.select:
        select_checkpoint(args.root)
    else:
        ablation_gate(args.root, args.summarize)


if __name__ == "__main__":
    main()
