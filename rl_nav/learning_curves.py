"""Export Stable-Baselines3 TensorBoard rollout scalars as report figures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    events = sorted((args.model_dir / "tb_logs").rglob("events.out.tfevents.*"))
    if not events:
        parser.error("no TensorBoard event files in the model directory")
    metrics = {
        "rollout/ep_rew_mean": "Mean episode reward",
        "rollout/ep_len_mean": "Mean episode length (steps)",
        "rollout/success_rate": "Success rate",
    }
    fig, axes = plt.subplots(len(metrics), 1, sharex=True, figsize=(8, 8))
    for ax, (metric, label) in zip(axes, metrics.items()):
        for event in events:
            accumulator = EventAccumulator(str(event), size_guidance={"scalars": 0})
            accumulator.Reload()
            if metric in accumulator.Tags()["scalars"]:
                values = accumulator.Scalars(metric)
                ax.plot([v.step for v in values], [v.value for v in values])
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Training steps")
    fig.tight_layout()
    fig.savefig(args.model_dir / "learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
