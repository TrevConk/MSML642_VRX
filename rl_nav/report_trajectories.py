
import os
from pathlib import Path

os.environ["VRX_LEARN_APPROACH"] = "1"
os.environ["VRX_SLOW_APPROACH"] = "0"
os.environ["VRX_USE_LIDAR"] = "0"
os.environ["VRX_SHOW_GOALS"] = "0"
os.environ["VRX_SHOW_CURRENT"] = "0"

import matplotlib
matplotlib.use("Agg")

import numpy as np

from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_nav.wamv_env import WamvCurrentEnv
from rl_nav.eval_td3 import (
    run_episode,
    task_options,
    plot_paths,
    write_csv
)


MODEL_DIR = Path(
    "models/td3_curriculum_v4/savepoints/step_50000"
)

OUTPUT_DIR = Path("validation/report_figures")

SEEDS = [42, 43, 46]
CONTROLLERS = ("pd", "td3")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_task(task, speeds):

    model = TD3.load(
        MODEL_DIR / "td3_wamv.zip",
        device="cpu"
    )

    env = WamvCurrentEnv(
        waypoint_range=(15.0, 35.0),
        use_residual=True,
        max_steps=1500 if task == "wayfinding" else 350
    )

    dummy = DummyVecEnv([lambda: env])

    normalizer = VecNormalize.load(
        MODEL_DIR / "vec_normalize.pkl",
        dummy
    )

    normalizer.training = False
    normalizer.norm_reward = False

    predictors = {
        "pd": lambda obs: np.zeros(
            env.action_space.shape,
            dtype=np.float32
        ),
        "td3": lambda obs: model.predict(
            normalizer.normalize_obs(obs),
            deterministic=True
        )[0]
    }

    episodes = []
    rows = []
    trajectory_data = {}

    try:

        for speed in speeds:

            env.max_current_speed = speed

            options = task_options(task, 30.0, 60.0)
            options["fixed_current"] = True

            for seed in SEEDS:

                pair = []

                for controller in CONTROLLERS:

                    metrics, path, reset = run_episode(
                        env,
                        predictors[controller],
                        seed,
                        options
                    )

                    pair.append((metrics, path, reset))

                    rows.append({
                        "task": task,
                        "controller": controller,
                        "regime_mps": speed,
                        **metrics
                    })

                    key = f"c{speed:g}_seed{seed}_{controller}"

                    trajectory_data[key + "_xy"] = path
                    trajectory_data[key + "_time"] = reset["path_time_s"]
                    trajectory_data[key + "_goals"] = reset["goals_xy"]
                    trajectory_data[key + "_current"] = reset["hidden_current_xy"]
                    trajectory_data[key + "_origin"] = reset["origin_gps"]

                    print(
                        f"{task} | {controller.upper()} | "
                        f"Current: {metrics['current_mps']:.2f} m/s | "
                        f"Seed: {seed} | "
                        f"Success: {metrics['success']} | "
                        f"Steps: {metrics['steps']}",
                        flush=True
                    )

                    write_csv(
                        OUTPUT_DIR / f"{task}_examples.csv",
                        rows
                    )

                    np.savez_compressed(
                        OUTPUT_DIR / f"{task}_trajectories.npz",
                        **trajectory_data
                    )

                episodes.append(pair)

        plot_paths(
            OUTPUT_DIR / f"{task}_comparison.png",
            episodes,
            CONTROLLERS,
            env.goal_radius
        )

    finally:
        env.close()


if __name__ == "__main__":

    evaluate_task("stationkeeping", [1.2])

    print("\nReport figures saved to:", OUTPUT_DIR)
