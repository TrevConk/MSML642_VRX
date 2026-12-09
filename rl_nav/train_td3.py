import argparse
import os
import shutil
import tempfile
from collections import defaultdict, deque
import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_nav.wamv_env import WamvCurrentEnv

STAGE_CONFIGS = {
    1: {"max_current_speed": 0.0, "waypoint_range": (10.0, 25.0)},  # Calm water
    2: {"max_current_speed": 0.6, "waypoint_range": (15.0, 35.0)},  # Moderate unknown currents
    3: {
        "max_current_speed": 1.2, "waypoint_range": (15.0, 35.0),
        "multitask_training": True, "max_steps": 750,
        "start_pose": (-492.0, 162.0, 0.1, 1.0),
    },
}


class TrainingProgressCallback(BaseCallback):
    """Log observed outcomes by task while training is still running."""

    def __init__(self):
        super().__init__()
        self.recent = defaultdict(lambda: deque(maxlen=10))

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            episode = info.get("episode")
            if episode is None:
                continue
            task = info["task"]
            window = self.recent[task]
            window.append((bool(info["success"]), float(episode["r"]), info["termination_reason"]))
            passed = sum(success for success, _, _ in window)
            mean_return = sum(reward for _, reward, _ in window) / len(window)
            terrain = sum(reason == "terrain_contact" for _, _, reason in window)
            timeouts = sum(reason in ("step_limit", "station_entry_timeout") for _, _, reason in window)
            print(f"[Progress] step={self.num_timesteps} task={task} "
                  f"outcome={info['termination_reason']} len={episode['l']} return={episode['r']:.2f} "
                  f"recent={passed}/{len(window)} mean_return={mean_return:.2f} "
                  f"terrain={terrain} timeouts={timeouts}", flush=True)
            if not info["success"]:
                print(f"[Failure] goal_xy={info['goal_xy'].tolist()} xy={info['xy'].tolist()} "
                      f"current_mps={info['hidden_current_xy']} yaw_error={info['yaw_error']}", flush=True)
        return True


def save_savepoint(
    model: TD3,
    vec_env: VecNormalize,
    tmp_dir: str,
    dest_dir: str,
    label: str = "final",
) -> None:
    """Write model weights and VecNormalize stats to /tmp, then copy to dest_dir."""
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(dest_dir, exist_ok=True)

    tmp_model_base = os.path.join(tmp_dir, "td3_wamv")
    tmp_model_zip = f"{tmp_model_base}.zip"
    tmp_vec_pkl = os.path.join(tmp_dir, "vec_normalize.pkl")

    model.save(tmp_model_base)
    vec_env.save(tmp_vec_pkl)

    shutil.copy2(tmp_model_zip, os.path.join(dest_dir, "td3_wamv.zip"))
    shutil.copy2(tmp_vec_pkl, os.path.join(dest_dir, "vec_normalize.pkl"))
    print(f"[Savepoint:{label}] Saved model and VecNormalize stats to {dest_dir}")


class PeriodicSavepointCallback(BaseCallback):
    """Writes a complete (model + VecNormalize) savepoint every `save_freq` timesteps."""

    def __init__(
        self,
        save_freq: int,
        tmp_dir: str,
        out_dir: str,
        vec_env: VecNormalize,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.tmp_dir = tmp_dir
        self.out_dir = out_dir
        self.vec_env = vec_env

    def _on_step(self) -> bool:
        if self.save_freq > 0 and self.num_timesteps > 0 and self.num_timesteps % self.save_freq == 0:
            step_tag = f"step_{self.num_timesteps}"
            save_savepoint(
                model=self.model,
                vec_env=self.vec_env,
                tmp_dir=os.path.join(self.tmp_dir, "savepoints", step_tag),
                dest_dir=os.path.join(self.out_dir, "savepoints", step_tag),
                label=step_tag,
            )
            monitor_snapshot = os.path.join(self.out_dir, ".monitor.csv.tmp")
            shutil.copy2(os.path.join(self.tmp_dir, "monitor.csv"), monitor_snapshot)
            os.replace(monitor_snapshot, os.path.join(self.out_dir, "monitor.csv"))
        return True


class ConsecutiveSuccessCallback(BaseCallback):
    """Stops training once the agent achieves `target_streak` consecutive successful episodes."""

    def __init__(self, target_streak: int = 10, min_timesteps: int = 2000, verbose: int = 1):
        super().__init__(verbose)
        self.target_streak = target_streak
        self.min_timesteps = min_timesteps
        self.streak = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is None or infos is None:
            return True

        if dones[0]:
            success = bool(infos[0].get("success", False))
            if self.num_timesteps < self.min_timesteps:
                self.streak = 0
                if self.verbose:
                    print(
                        f"[Streak] Warmup ({self.num_timesteps}/{self.min_timesteps} steps) | "
                        f"Ep outcome: {'SUCCESS' if success else 'FAIL'}"
                    )
                return True

            if success:
                self.streak += 1
            else:
                self.streak = 0

            if self.verbose:
                print(
                    f"[Streak] {self.streak}/{self.target_streak} consecutive successes "
                    f"(step {self.num_timesteps})"
                )

            if self.streak >= self.target_streak:
                if self.verbose:
                    print(f"[Streak] Target of {self.target_streak} reached! Stopping training.")
                return False

        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--timesteps", type=int, help="Max steps (Stage 3 default: 50000)")
    parser.add_argument("--load-dir", type=str, default=None, help="Path to previous stage model dir")
    parser.add_argument("--out-dir", default=None, help="Directory for model and learning artifacts")
    parser.add_argument("--seed", type=int, default=None, help="Seed for training and exploration")
    parser.add_argument("--save-freq", type=int, default=10000, help="Write a savepoint every N timesteps")
    parser.add_argument("--target-streak", type=int, help="Stop after N consecutive successes (Stage 3 default: 0)")
    parser.add_argument("--min-timesteps", type=int, default=2000, help="Minimum steps before streak can stop training")
    parser.add_argument("--no-residual", action="store_true", help="Disable PD base controller")
    parser.add_argument("--controller-profile", choices=("baseline", "reliability"), default="reliability",
                        help="Use the same controller profile as the selected evaluation ablation")
    args = parser.parse_args()
    if args.timesteps is None:
        args.timesteps = 50000 if args.stage == 3 else 100000
    if args.target_streak is None:
        args.target_streak = 0 if args.stage == 3 else 10

    cfg = STAGE_CONFIGS[args.stage]
    out_dir = args.out_dir or f"models/td3_stage_{args.stage}"
    if any(os.path.exists(os.path.join(out_dir, name))
           for name in ("td3_wamv.zip", "vec_normalize.pkl", "savepoints")):
        parser.error(f"Output directory already contains checkpoints: {out_dir}. Use a new --out-dir.")
    os.makedirs("/tmp/msml642_td3", exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=f"stage_{args.stage}_", dir="/tmp/msml642_td3")
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Training] Live monitor: {os.path.join(tmp_dir, 'monitor.csv')}", flush=True)

    def make_env():
        env = WamvCurrentEnv(**cfg, use_residual=not args.no_residual,
                            reliability_controller=args.controller_profile == "reliability")
        return Monitor(env, filename=os.path.join(tmp_dir, "monitor.csv"),
                       info_keywords=("task", "success", "collision", "termination_reason"))

    vec_env = DummyVecEnv([make_env])

    if args.load_dir:
        vec_env = VecNormalize.load(os.path.join(args.load_dir, "vec_normalize.pkl"), vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
        model = TD3.load(os.path.join(args.load_dir, "td3_wamv.zip"), env=vec_env, device="cpu")
        print(f"Resumed TD3 from {args.load_dir} for Stage {args.stage}")
    else:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        n_actions = vec_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.15 * np.ones(n_actions))

        model = TD3(
            "MlpPolicy",
            vec_env,
            action_noise=action_noise,
            learning_rate=1e-4,        # Slower, smoother policy updates
            buffer_size=50_000,
            learning_starts=1000,      # ~5 diverse episodes before first gradient step
            batch_size=128,
            train_freq=(1, "step"),
            gradient_steps=1,          # Avoid overfitting a small CPU replay buffer
            tau=0.005,
            gamma=0.99,
            policy_delay=2,
            target_policy_noise=0.25,  # Wider target smoothing for perturbation robustness
            target_noise_clip=0.5,
            policy_kwargs=dict(net_arch=[128, 128]),
            tensorboard_log=os.path.join(tmp_dir, "tb_logs"),
            seed=args.seed,
            device="cpu",
            verbose=1,
        )

        # Near-zero init on final actor layer so initial residual ≈ 0 (starts at PD baseline)
        if not args.no_residual:
            with torch.no_grad():
                for net in (model.actor.mu, model.actor_target.mu):
                    last_linear = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
                    last_linear.weight.mul_(0.01)
                    last_linear.bias.zero_()

    callbacks = [TrainingProgressCallback()]
    if args.save_freq > 0:
        callbacks.append(
            PeriodicSavepointCallback(
                save_freq=args.save_freq,
                tmp_dir=tmp_dir,
                out_dir=out_dir,
                vec_env=vec_env,
                verbose=1,
            )
        )
    if args.target_streak > 0:
        callbacks.append(
            ConsecutiveSuccessCallback(
                target_streak=args.target_streak,
                min_timesteps=args.min_timesteps,
                verbose=1,
            )
        )

    try:
        # Always reset_num_timesteps=True so learning_starts refills the replay buffer on stage resume
        model.learn(
            total_timesteps=args.timesteps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=True,
        )
    except KeyboardInterrupt:
        print("Training interrupted—saving current weights...")
    except Exception:
        vec_env.close()
        raise
    try:
        save_savepoint(model, vec_env, tmp_dir, out_dir, label=f"stage_{args.stage}_final")
        tb_dir = os.path.join(tmp_dir, "tb_logs")
        if os.path.isdir(tb_dir):
            shutil.copytree(tb_dir, os.path.join(out_dir, "tb_logs"), dirs_exist_ok=True)
        shutil.copy2(os.path.join(tmp_dir, "monitor.csv"), out_dir)
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
