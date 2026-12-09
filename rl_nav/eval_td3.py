import argparse
import csv
import json
import math
import secrets
from time import perf_counter
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from rl_nav.wamv_env import ProjectResetError, WamvCurrentEnv
from rl_nav.project_geometry import project_gps, seeded_wayfinding_route


VRX_WORLDS = Path(__file__).resolve().parents[1] / "src/vrx/vrx_gz/worlds"


def task_options(task, hold_seconds, transit_seconds=60.0):
    if task == "waypoint":
        return {}
    world = ET.parse(VRX_WORLDS / f"{task}_task.sdf")
    if task == "wayfinding":
        poses = world.findall(".//plugin/waypoints/waypoint/pose")
        return {"gps_targets": [tuple(map(float, p.text.split()[:2])) for p in poses]}
    lat, lon, yaw = map(float, world.findtext(".//plugin/goal_pose").split())
    # VRX compares this radian value directly to the vehicle's Gazebo world yaw.
    return {
        "gps_targets": [(lat, lon)], "station_yaw": yaw, "station_seconds": hold_seconds,
        "station_transit_seconds": transit_seconds,
    }


def run_episode(env, predict, seed, options):
    started_at = perf_counter()
    obs, reset = env.reset(seed=seed, options=options)
    path = [np.zeros(2)]
    reward_sum = 0.0
    official_status = {}
    telemetry = []
    distances, ctes, headings, durations, hold_durations = [], [], [], [], []
    while True:
        try:
            obs, reward, terminated, truncated, info = env.step(predict(obs))
        except RuntimeError:
            if options.get("official_task") and durations:
                official_status = env.node.get_task_status()
                if official_status.get("state") == "finished":
                    break
            raise
        path.append(info["xy"])
        reward_sum += reward
        distances.append(info["dist_to_goal"])
        ctes.append(info["cte"])
        durations.append(info["step_sim_s"])
        if info["yaw_error"] is not None:
            headings.append(abs(info["yaw_error"]))
            hold_durations.append(info["hold_step_s"])
        if options.get("official_task"):
            official_status = env.node.get_task_status()
        if "goal_index" in info:
            row = dict(
                step=len(distances), sim_seconds=info["elapsed_sim_s"],
                waypoint=info["goal_index"] + 1,
                arrived=info["arrived"], dist_to_goal_m=info["dist_to_goal"],
                termination_reason=info["termination_reason"],
                speed_mps=info["speed_mps"], min_lidar_m=info["min_lidar_m"],
                hull_grounded=info["hull_grounded"], station_yaw_error_rad=info["yaw_error"],
                left_azimuth_cmd_rad=info["left_azimuth_cmd_rad"], right_azimuth_cmd_rad=info["right_azimuth_cmd_rad"],
                left_azimuth_rad=info["left_azimuth_rad"], right_azimuth_rad=info["right_azimuth_rad"],
                east_m=info["xy"][0], north_m=info["xy"][1],
                goal_east_m=info["goal_xy"][0], goal_north_m=info["goal_xy"][1],
                heading_error_rad=info["heading_error_rad"],
                left_thrust=info["left_thrust"], right_thrust=info["right_thrust"],
            )
            if official_status:
                row["official_elapsed_s"] = official_status["elapsed"]
                if options["official_task"] == "wayfinding":
                    row["official_min_errors"] = " ".join(map(str, env.node.get_wayfinding_min_errors()))
            telemetry.append(row)
            if row["arrived"] and info["task"] == "wayfinding":
                print(f"Waypoint {row['waypoint']} reached at step {row['step']} "
                      f"({row['sim_seconds']:.2f} sim s, {row['dist_to_goal_m']:.2f} m)", flush=True)
        if terminated or truncated or official_status.get("state") == "finished":
            break
    if options.get("official_full_window") and official_status.get("state") != "finished":
        env.node.stop()
        official_status = env.node.wait_for_native_finish()

    metrics = dict(
        seed=seed, success=info["success"], collision=info["collision"],
        termination_reason=info["termination_reason"] or "official_finished",
        reset_attempts=reset["reset_attempts"],
        steps=len(ctes), sim_seconds=info["elapsed_sim_s"],
        initial_dist_m=reset["initial_dist_m"],
        final_dist_m=distances[-1], mean_cte_m=float(np.mean(ctes)),
        mean_position_error_m=None, rms_position_error_m=None,
        first_30s_rms_m=None, mean_heading_error_deg=None,
        arrival_sim_s=None, hold_seconds=None, hold_completed=None,
        hold_rms_position_error_m=None, hold_mean_heading_error_deg=None,
        current_east_mps=reset["hidden_current_xy"][0],
        current_north_mps=reset["hidden_current_xy"][1],
        current_mps=math.hypot(*reset["hidden_current_xy"]), reward=reward_sum,
    )
    if headings:
        squared = np.square(distances)
        first_30_weights = np.diff(np.minimum(np.r_[0.0, np.cumsum(durations)], 30.0))
        hold_seconds = sum(hold_durations)
        hold_completed = math.isclose(hold_seconds, options["station_seconds"], abs_tol=1e-6)
        metrics.update(
            mean_cte_m=None,
            mean_position_error_m=float(np.average(distances, weights=durations)),
            rms_position_error_m=math.sqrt(np.average(squared, weights=durations)),
            first_30s_rms_m=math.sqrt(np.average(squared, weights=first_30_weights)),
            mean_heading_error_deg=math.degrees(np.average(headings, weights=durations)),
            arrival_sim_s=info["arrival_sim_s"], hold_seconds=hold_seconds,
            hold_completed=hold_completed,
        )
        if hold_completed:
            metrics.update(
                hold_rms_position_error_m=math.sqrt(np.average(squared, weights=hold_durations)),
                hold_mean_heading_error_deg=math.degrees(np.average(headings, weights=hold_durations)),
            )
    if official_status:
        metrics.update(official_state=official_status["state"], official_elapsed_s=official_status["elapsed"],
                       official_score=official_status["score"],
                       official_release_elapsed_s=reset["official_release_elapsed_s"])
    reset["path_time_s"] = np.r_[0.0, np.cumsum(durations)]
    metrics["wall_seconds"] = perf_counter() - started_at
    metrics["path_length_m"] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    if telemetry:
        reset["telemetry"] = telemetry
    return metrics, np.asarray(path), reset


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def plot_trajectories(path, task, trials, goal_radius):
    metrics, _, first_reset = trials[0][1]
    origin_lat, origin_lon = first_reset["origin_gps"]
    fig, ax = plt.subplots(figsize=(6, 5))
    station = metrics["hold_completed"] is not None
    for label, (trial_metrics, track, reset) in trials:
        lat, lon = reset["origin_gps"]
        offset = 6378137.0 * np.radians([lon - origin_lon, lat - origin_lat])
        offset[0] *= math.cos(math.radians(origin_lat))
        xy = np.asarray(track) + offset
        line, = ax.plot(*xy.T, label=label.upper(), alpha=0.65 if station else 0.85)
        ax.scatter(*xy[0], color=line.get_color(), marker="o", s=20, zorder=4)
        if station and trial_metrics["arrival_sim_s"] is not None:
            times = np.asarray(reset["path_time_s"])
            arrival = trial_metrics["arrival_sim_s"]
            hold = (times >= arrival - 1e-6) & (times <= arrival + trial_metrics["hold_seconds"] + 1e-6)
            if hold.any():
                segment = xy[hold]
                ax.plot(*segment.T, color=line.get_color(), linewidth=2.2)
                ax.scatter(*segment[0], color=line.get_color(), marker="D", s=24, zorder=4)

    goals = np.asarray(first_reset["goals_xy"])
    ax.scatter(*goals.T, color="black", marker="*", s=75, zorder=5)
    if station:
        ax.add_patch(Circle(goals[0], goal_radius, fill=False, linestyle="--",
                            edgecolor="black", label=f"{goal_radius:.1f} m target radius"))
        fig.supxlabel("Dot = start   Diamond = first entry   Bold = scored hold", fontsize=9)
    else:
        for number, goal in enumerate(goals, start=1):
            ax.annotate(str(number), goal, xytext=(6, 5), textcoords="offset points")

    current = first_reset["hidden_current_xy"]
    if math.hypot(*current) > 0:
        ax.quiver(0, 0, *current, angles="xy", scale_units="xy", scale=0.2,
                  color="black", width=0.007)
        ax.update_datalim([(0.0, 0.0), (5 * current[0], 5 * current[1])])
        ax.autoscale_view()
    task_title = "Station Keeping" if station else task.title()
    ax.set_title(f'{task_title} | Seed {metrics["seed"]} | {metrics["current_mps"]:.2f} m/s')
    ax.set(xlabel="East (m)", ylabel="North (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/td3_stage_3"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--controller", default="td3", choices=["td3", "pd", "paired"])
    parser.add_argument("--all-savepoints", action="store_true",
                        help="In paired mode, compare PD with all savepoints and the final model")
    parser.add_argument("--task", default="waypoint", choices=["waypoint", "wayfinding", "stationkeeping"])
    parser.add_argument("--episodes", type=int,
                        help="Trials per controller and current speed (project: 10, official: 1)")
    parser.add_argument("--current-speed", type=float,
                        help="Project current upper bound in m/s (default 1.2)")
    parser.add_argument("--official", action="store_true",
                        help="Use the native VRX spawn and scorer, with a fresh launch for each trial")
    parser.add_argument("--official-full-window", action="store_true",
                        help="Collect the native score at the end of the official scoring window")
    parser.add_argument("--official-fresh-start", action="store_true",
                        help="Start the evaluator before launching Gazebo and require a fresh VRX release")
    parser.add_argument("--official-comparison-dir", type=Path,
                        help="Share trajectories across separate official PD and TD3 launches")
    parser.add_argument("--fixed-current", action="store_true", help="Use this magnitude in every episode")
    parser.add_argument("--sweep", action="store_true", help="Evaluate fixed 0.0, 0.6, and 1.2 m/s")
    parser.add_argument("--fixed-wayfinding-route", action="store_true",
                        help="Use the original SDF route in project Wayfinding")
    parser.add_argument("--hold-seconds", type=float, default=30.0)
    parser.add_argument("--transit-seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, help="First episode seed (random if omitted)")
    parser.add_argument("--no-residual", action="store_true", help="Match a model trained without PD")
    parser.add_argument("--controller-profile", choices=("baseline", "reliability"), default="reliability")
    parser.add_argument("--resume-project-batch", action="store_true",
                        help="Reuse completed rows and PD trajectories after a simulator reset failure")
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = 1 if args.official else 10
    if args.current_speed is None:
        args.current_speed = 0.0 if args.official else 1.2
    if not 0.0 <= args.current_speed <= 1.2:
        parser.error("--current-speed must be between 0.0 and 1.2 m/s")
    if args.official and args.current_speed != 0.0:
        parser.error("--official uses the stock VRX world at 0.0 m/s")
    if args.official and (args.task == "waypoint"
                          or args.controller == "paired" or args.sweep):
        parser.error("--official requires one controller and wayfinding or stationkeeping")
    if args.official_comparison_dir and not args.official:
        parser.error("--official-comparison-dir requires --official")
    if args.official_full_window and not args.official:
        parser.error("--official-full-window requires --official")
    if args.official_fresh_start and not args.official:
        parser.error("--official-fresh-start requires --official")
    if args.resume_project_batch and (args.official or args.sweep or args.controller != "paired"):
        parser.error("--resume-project-batch requires a single-speed paired project evaluation")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    if (args.episodes < 1 or not math.isfinite(args.hold_seconds) or args.hold_seconds <= 0
            or not math.isfinite(args.transit_seconds) or args.transit_seconds <= 0):
        parser.error("use positive episodes, hold and transit durations")
    if args.no_residual and args.controller != "td3":
        parser.error("--no-residual requires --controller td3")
    if args.all_savepoints and args.controller != "paired":
        parser.error("--all-savepoints requires --controller paired")
    speeds = (0.0, 0.6, 1.2) if args.sweep else (args.current_speed,)
    random_route = (args.task == "waypoint" or
                    args.task == "wayfinding" and not (args.official or args.fixed_wayfinding_route))
    options = ({} if random_route else
               task_options(args.task, args.hold_seconds, args.transit_seconds))
    random_seed = args.seed is None
    if random_seed:
        args.seed = secrets.randbits(32)
    seed_source = "randomly selected" if random_seed else "specified"
    print(f"Base seed: {args.seed} ({seed_source}); "
          f"episode seeds: {args.seed} through {args.seed + args.episodes - 1}", flush=True)
    if args.official:
        options["official_task"] = args.task
        options["official_full_window"] = args.official_full_window
        options["fresh_official_release"] = args.official_fresh_start
    output = args.output_dir or (Path("validation/official") if args.official else args.model_dir)
    output.mkdir(parents=True, exist_ok=True)
    png_dir = output / "png"
    png_dir.mkdir(exist_ok=True)

    model_dirs = {}
    if args.all_savepoints:
        for directory in sorted((args.model_dir / "savepoints").glob("step_*"),
                                key=lambda path: int(path.name.split("_")[1])):
            model_dirs[directory.name] = directory
        if not model_dirs:
            parser.error(f"no savepoints found in {args.model_dir}")
    if args.controller != "pd":
        model_dirs["final" if args.all_savepoints else "td3"] = args.model_dir
    models = {}
    if model_dirs:
        from stable_baselines3 import TD3
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        models = {label: TD3.load(directory / "td3_wamv.zip", device="cpu")
                  for label, directory in model_dirs.items()}

    env = WamvCurrentEnv(
        waypoint_range=(15.0, 35.0), use_residual=not args.no_residual,
        max_steps=1500 if args.task == "wayfinding" else 350,
        world_name=f"{args.task}_task" if args.official else None,
        reliability_controller=args.controller_profile == "reliability",
    )
    all_rows, summary = [], []
    try:
        predictors = {}
        if args.controller != "td3":
            predictors["pd"] = lambda _obs: np.zeros(env.action_space.shape, dtype=np.float32)
        if models:
            dummy = DummyVecEnv([lambda: env])
            for label, model in models.items():
                normalizer = VecNormalize.load(model_dirs[label] / "vec_normalize.pkl", dummy)
                normalizer.training = False
                normalizer.norm_reward = False
                predictors[label] = lambda obs, policy=model, norm=normalizer: policy.predict(
                    norm.normalize_obs(obs), deterministic=True
                )[0]
        controllers = tuple(predictors)

        for speed in speeds:
            env.max_current_speed = speed
            config = {**options, "fixed_current": args.fixed_current or args.sweep}
            suffix = "fixed" if config["fixed_current"] else "max"
            prefix = "official_" if args.official else ""
            stem = f"{prefix}{args.task}_{args.controller}_{suffix}"
            run_tag = f"{stem}_sweep" if args.sweep else f"{stem}_c{speed:g}"
            episode_csv = output / f"{run_tag}_episodes.csv"
            completed = set()
            if args.resume_project_batch and episode_csv.is_file():
                with episode_csv.open(newline="") as handle:
                    all_rows = list(csv.DictReader(handle))
                for row in all_rows:
                    if (row["controller"] not in predictors or row["task"] != args.task
                        or float(row["regime_mps"]) != speed
                        or row["controller_profile"] != args.controller_profile
                        or (row["fixed_current"] == "True") != config["fixed_current"]
                        or not args.seed <= int(row["seed"]) < args.seed + args.episodes):
                        raise ValueError("Existing project rows do not match the requested batch")
                    row["regime_mps"] = float(row["regime_mps"])
                    row["success"] = row["success"] == "True"
                    row["collision"] = row["collision"] == "True"
                    row["hold_completed"] = {"True": True, "False": False, "": None}[row["hold_completed"]]
                    completed.add((int(row["seed"]), row["controller"]))
            for seed in range(args.seed, args.seed + args.episodes):
                if args.official and seed != args.seed:
                    env.finish_official_trial()
                    input(f"Stop Gazebo in Terminal 1, then press Enter here before launching "
                          f"the next world for seed {seed}: ")
                    print("Launch a fresh copy of the same world in Terminal 1 now.", flush=True)
                    config["fresh_official_release"] = True
                episode_config = config.copy()
                if random_route:
                    route_enu = seeded_wayfinding_route(seed, env.start_pose, env.waypoint_range,
                                                       count=1 if args.task == "waypoint" else 3)
                    start_east, start_north = env.start_pose[:2]
                    episode_config["gps_targets"] = [
                        project_gps(start_east + east, start_north + north)
                        for east, north in route_enu
                    ]
                pd_trial = None
                comparison_dir = args.official_comparison_dir
                if args.resume_project_batch:
                    comparison_dir = output / "comparison"
                if comparison_dir:
                    reference = comparison_dir / f"{args.task}_pd_{suffix}_c{speed:g}_seed_{seed}.json"
                    if (args.controller == "td3" or (seed, "pd") in completed) and reference.is_file():
                        pd_trial = ("pd", json.loads(reference.read_text(encoding="utf-8")))
                for controller, predict in predictors.items():
                    if (seed, controller) in completed:
                        continue
                    print(f"Starting {args.task} {controller.upper()} at {speed:g} m/s, seed {seed}", flush=True)
                    try:
                        result = run_episode(env, predict, seed, episode_config)
                    except ProjectResetError as error:
                        path = output / "infrastructure_errors.csv"
                        new_file = not path.exists()
                        with path.open("a", newline="") as handle:
                            writer = csv.writer(handle)
                            if new_file:
                                writer.writerow(("task", "current_speed_mps", "seed", "controller", "error"))
                            writer.writerow((args.task, speed, seed, controller, str(error)))
                        raise
                    telemetry = result[2].get("telemetry")
                    if telemetry:
                        controller_tag = f"_{controller}" if args.controller == "paired" else ""
                        write_csv(output / f"{run_tag}{controller_tag}_seed_{seed}_telemetry.csv", telemetry)
                    metrics = result[0]
                    metrics["controller_profile"] = args.controller_profile
                    metrics["checkpoint"] = (model_dirs[controller].name if controller == "td3"
                                             else "" if controller == "pd" else controller)
                    if args.task == "wayfinding" or random_route:
                        metrics["route_gps"] = json.dumps(episode_config["gps_targets"])
                        if random_route:
                            metrics["route_enu_m"] = json.dumps(route_enu)
                    all_rows.append(dict(task=args.task, controller=controller, regime_mps=speed,
                                         fixed_current=config["fixed_current"], **metrics))
                    write_csv(episode_csv, all_rows)
                    label = f"td3_{model_dirs[controller].name}" if controller == "td3" else controller
                    png_name = f"{prefix}{args.task}_{label}_{suffix}_c{speed:g}_seed_{seed}.png"
                    trial = (label, result)
                    plot_trajectories(png_dir / png_name, args.task, [trial], env.goal_radius)
                    if controller == "pd":
                        pd_trial = trial
                        if comparison_dir:
                            _, track, reset = result
                            snapshot = {key: reset[key] for key in ("origin_gps", "goals_xy", "hidden_current_xy")}
                            snapshot["path_time_s"] = reset["path_time_s"].tolist()
                            reference.parent.mkdir(parents=True, exist_ok=True)
                            reference.write_text(json.dumps([metrics, track.tolist(), snapshot]), encoding="utf-8")
                    elif (pd_trial is not None
                          and pd_trial[1][0].get("route_gps") == metrics.get("route_gps")
                          and np.allclose(pd_trial[1][2]["hidden_current_xy"], result[2]["hidden_current_xy"])):
                        overlay = f"{prefix}{args.task}_pd_vs_{label}_{suffix}_c{speed:g}_seed_{seed}.png"
                        plot_trajectories(png_dir / overlay, args.task, [pd_trial, trial], env.goal_radius)
                    print(f"{args.task} {controller.upper()} {speed:g} m/s seed {seed} | {metrics}", flush=True)
            for controller in controllers:
                rows = [row for row in all_rows if row["controller"] == controller and row["regime_mps"] == speed]
                means = {}
                for key in (
                    "steps", "initial_dist_m", "final_dist_m", "mean_cte_m", "mean_position_error_m",
                    "rms_position_error_m", "first_30s_rms_m", "mean_heading_error_deg", "arrival_sim_s",
                    "hold_completed", "hold_rms_position_error_m", "hold_mean_heading_error_deg", "reward",
                ):
                    values = [float(row[key]) for row in rows if row[key] not in (None, "")]
                    means[key] = float(np.mean(values)) if values else None
                summary.append(dict(task=args.task, controller=controller, regime_mps=speed,
                                    episodes=len(rows), success_pct=100 * np.mean([r["success"] for r in rows]),
                                    collision_pct=100 * np.mean([r["collision"] for r in rows]), **means))
                print(summary[-1], flush=True)
            write_csv(output / f"{run_tag}_summary.csv", summary)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except ProjectResetError as error:
        print(error, flush=True)
        raise SystemExit(75) from error
