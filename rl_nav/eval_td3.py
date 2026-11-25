import argparse
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_nav.wamv_env import WamvCurrentEnv


def pd_baseline_action(obs: np.ndarray, frame_dim: int = 16) -> np.ndarray:
    """Simple proportional-derivative heading controller (ignores currents)."""
    latest = obs[-frame_dim:]
    dist = float(latest[0]) * 50.0
    heading_err = math.atan2(float(latest[1]), float(latest[2]))
    yaw_rate = float(latest[5]) * 2.0

    surge = float(np.clip(dist / 8.0, 0.25, 0.85))
    turn = float(np.clip(1.5 * heading_err - 0.3 * yaw_rate, -1.0, 1.0))
    return np.array([surge, turn], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="models/td3_stage_2")
    parser.add_argument("--controller", type=str, default="td3", choices=["td3", "pd"])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--current-speed", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_env = WamvCurrentEnv(
        max_current_speed=args.current_speed,
        waypoint_range=(15.0, 35.0),
    )

    model = None
    vec_norm = None
    if args.controller == "td3":
        dummy = DummyVecEnv([lambda: raw_env])
        vec_norm = VecNormalize.load(os.path.join(args.model_dir, "vec_normalize.pkl"), dummy)
        vec_norm.training = False
        vec_norm.norm_reward = False
        model = TD3.load(os.path.join(args.model_dir, "td3_wamv.zip"), device="cpu")

    results = []
    trajectories = []

    try:
        for ep in range(args.episodes):
            obs, info = raw_env.reset(seed=args.seed + ep)
            goal_xy = np.array(info["goal_xy"], dtype=np.float32)
            current_xy = info["hidden_current_xy"]
            path = [raw_env._prev_xy.copy()]

            ep_rew = 0.0
            steps = 0
            done = False
            while not done:
                if args.controller == "td3":
                    obs_norm = vec_norm.normalize_obs(obs)
                    action, _ = model.predict(obs_norm, deterministic=True)
                else:
                    action = pd_baseline_action(obs, frame_dim=raw_env.frame_dim)

                obs, reward, terminated, truncated, step_info = raw_env.step(action)
                path.append(raw_env._prev_xy.copy())
                ep_rew += reward
                steps += 1
                done = terminated or truncated

            c_speed = math.hypot(*current_xy)
            outcome = "SUCCESS" if step_info["success"] else ("COLLISION" if step_info["collision"] else "TIMEOUT")
            print(
                f"Ep {ep + 1}/{args.episodes} [{outcome:9s}] | Steps: {steps:3d} | "
                f"Final Dist: {step_info['dist_to_goal']:5.2f} m | "
                f"Current: {c_speed:.2f} m/s | Reward: {ep_rew:7.2f}"
            )
            results.append((step_info["success"], step_info["collision"], steps, step_info["dist_to_goal"], ep_rew))
            trajectories.append((np.array(path), goal_xy, current_xy, outcome))
    finally:
        raw_env.close()

    # Summary stats
    n = len(results)
    succ_rate = 100.0 * sum(r[0] for r in results) / n
    coll_rate = 100.0 * sum(r[1] for r in results) / n
    mean_steps = np.mean([r[2] for r in results])
    mean_dist = np.mean([r[3] for r in results])
    print("-" * 72)
    print(
        f"SUMMARY ({args.controller.upper()}, max_current={args.current_speed} m/s) | "
        f"Success: {succ_rate:.1f}% | Collision: {coll_rate:.1f}% | "
        f"Avg Steps: {mean_steps:.1f} | Avg Final Dist: {mean_dist:.2f} m"
    )

    # Plot trajectories
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, (path, goal_xy, current_xy, outcome) in enumerate(trajectories):
        line, = ax.plot(path[:, 0], path[:, 1], label=f"Ep {i+1} ({outcome})")
        ax.scatter(goal_xy[0], goal_xy[1], color=line.get_color(), marker="*", s=160)
        # Draw current vector arrow at midpoint of path
        mid = path[len(path) // 2]
        ax.arrow(
            mid[0], mid[1], current_xy[0] * 4.0, current_xy[1] * 4.0,
            head_width=0.8, color=line.get_color(), alpha=0.5, length_includes_head=True
        )

    ax.scatter(0, 0, color="black", marker="o", s=80, label="Start (0, 0)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title(f"{args.controller.upper()} Trajectories (max current = {args.current_speed} m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    out_plot = os.path.join(args.model_dir, f"eval_{args.controller}_c{args.current_speed}.png")
    plt.tight_layout()
    plt.savefig(out_plot, dpi=150)
    print(f"Saved trajectory plot to {out_plot}")


if __name__ == "__main__":
    main()