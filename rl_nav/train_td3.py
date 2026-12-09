import argparse
import os
import shutil
import tempfile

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
        "multitask_training": True, "max_steps": 1000,
        "start_pose": (-532.0, 262.0, 0.1, 1.0),
    },
}


def save_savepoint(
    model: TD3,
    vec_env: VecNormalize,
    tmp_dir: str,
    dest_dir: str,
    label: str = "final",
) -> None:
    """Save the model, normalization statistics, and replay buffer."""
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(dest_dir, exist_ok=True)

    tmp_model_base = os.path.join(tmp_dir, "td3_wamv")
    tmp_model_zip = f"{tmp_model_base}.zip"
    tmp_vec_pkl = os.path.join(tmp_dir, "vec_normalize.pkl")

    model.save(tmp_model_base)
    vec_env.save(tmp_vec_pkl)

    model.save_replay_buffer(os.path.join(tmp_dir, "replay_buffer.pkl"))

    shutil.copy2(tmp_model_zip, os.path.join(dest_dir, "td3_wamv.zip"))
    shutil.copy2(tmp_vec_pkl, os.path.join(dest_dir, "vec_normalize.pkl"))
    shutil.move(os.path.join(tmp_dir, "replay_buffer.pkl"),
                os.path.join(dest_dir, "replay_buffer.pkl"))
    print(f"[Savepoint:{label}] Saved model, normalization and replay buffer to {dest_dir}", flush=True)


class PeriodicSavepointCallback(BaseCallback):
    """Save training checkpoints at regular intervals."""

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
        return True


class CurriculumCallback(BaseCallback):
    """Progress through navigation tasks during training."""

    def __init__(self, debug=False, verbose=1):
        super().__init__(verbose)

        self.stages = [
            (2000, "waypoint", 0.0),
            (10000, "waypoint", 1.2),
            (30000, "wayfinding", 1.2),
            (40000, "stationkeeping", 1.2),
            (50000, None, 1.2),
        ]

        if debug:
            self.stages = [
                (100, "waypoint", 0.0),
                (200, "waypoint", 1.2),
                (300, "wayfinding", 1.2),
                (400, "stationkeeping", 1.2),
                (500, None, 1.2),
            ]

        self.stage_index = 0

    def _on_training_start(self):
        self._apply_stage()

    def _apply_stage(self):
        end_step, task, current = self.stages[self.stage_index]

        self.training_env.env_method(
            "set_curriculum_stage", task, current
        )

        task_name = task if task is not None else "combined"

        print(
            f"[Curriculum] Stage {self.stage_index + 1} | "
            f"Task: {task_name} | "
            f"Max current: {current} m/s | "
            f"Target step: {end_step}",
            flush=True,
        )

    def _on_step(self) -> bool:
        while (
            self.stage_index < len(self.stages) - 1
            and self.num_timesteps >= self.stages[self.stage_index][0]
        ):
            self.stage_index += 1
            self._apply_stage()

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
    parser.add_argument("--curriculum", action="store_true", help="Enable curriculum training")
    parser.add_argument("--curriculum-debug", action="store_true", help="Test curriculum transitions in 500 steps")
    args = parser.parse_args()
    if args.curriculum_debug:
        args.curriculum = True
        args.timesteps = 500
        args.target_streak = 0
        if args.load_dir:
            parser.error("Use a fresh model for the curriculum debug test")
        if args.out_dir is None:
            args.out_dir = "models/td3_curriculum_debug"
    if args.curriculum and args.stage != 3:
        parser.error("Curriculum training requires --stage 3")
    if args.timesteps is None:
        args.timesteps = 50000 if args.stage == 3 else 100000
    if args.target_streak is None:
        args.target_streak = 0 if args.stage == 3 else 10

    cfg = STAGE_CONFIGS[args.stage].copy()
    if args.curriculum_debug:
        cfg["max_steps"] = 50
    os.makedirs("/tmp/msml642_td3", exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=f"stage_{args.stage}_", dir="/tmp/msml642_td3")
    out_dir = args.out_dir or f"models/td3_stage_{args.stage}"
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Training logs: {tmp_dir}", flush=True)

    def make_env():
        env = WamvCurrentEnv(**cfg, use_residual=not args.no_residual)
        if args.curriculum:
            env.set_curriculum_stage("waypoint", 0.0)
        return Monitor(
            env,
            filename=os.path.join(tmp_dir, "monitor.csv"),
            info_keywords=("task", "success", "collision", "current_speed"),
        )

    vec_env = DummyVecEnv([make_env])

    if args.load_dir:
        vec_env = VecNormalize.load(os.path.join(args.load_dir, "vec_normalize.pkl"), vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
        model = TD3.load(os.path.join(args.load_dir, "td3_wamv.zip"), env=vec_env, device="cuda")
        print(f"Loaded TD3 from {args.load_dir} for a new training run")
    else:
        vec_env = VecNormalize(
            vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.995
        )
        n_actions = vec_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.15 * np.ones(n_actions))

        model = TD3(
            "MlpPolicy",
            vec_env,
            action_noise=action_noise,
            learning_rate=1e-4,        # Slower, smoother policy updates
            buffer_size=50_000,
            learning_starts=1000,      # Random exploration before learning
            batch_size=128,
            train_freq=(1, "step"),
            gradient_steps=1,
            tau=0.005,
            gamma=0.995,
            policy_delay=2,
            target_policy_noise=0.25,  # Wider target smoothing for perturbation robustness
            target_noise_clip=0.5,
            policy_kwargs=dict(net_arch=[128, 128]),
            tensorboard_log=os.path.join(tmp_dir, "tb_logs"),
            seed=args.seed,
            device="cuda",
            verbose=1,
        )

        # Start the actor near zero residual; warmup still uses random actions.
        if not args.no_residual:
            with torch.no_grad():
                for net in (model.actor.mu, model.actor_target.mu):
                    last_linear = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
                    last_linear.weight.mul_(0.01)
                    last_linear.bias.zero_()

    callbacks = []
    if args.curriculum:
        callbacks.append(CurriculumCallback(debug=args.curriculum_debug))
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

    def save_logs():
        tb_dir = os.path.join(tmp_dir, "tb_logs")
        if os.path.isdir(tb_dir):
            shutil.copytree(tb_dir, os.path.join(out_dir, "tb_logs"), dirs_exist_ok=True)
        shutil.copy2(os.path.join(tmp_dir, "monitor.csv"), out_dir)

    try:
        try:
            # A loaded model starts a new run, not an exact checkpoint resume.
            model.learn(
                total_timesteps=args.timesteps,
                callback=CallbackList(callbacks),
                reset_num_timesteps=True,
            )
        except KeyboardInterrupt:
            print("Training interrupted; saving current model...")
        except Exception:
            # Keep emergency files separate from normal checkpoints.
            emergency_dir = os.path.join(out_dir, "emergency")
            try:
                save_savepoint(model, vec_env, tmp_dir, emergency_dir, label="emergency")
                save_logs()
            except Exception as error:
                print(f"Emergency save failed: {error}")
            raise

        save_savepoint(model, vec_env, tmp_dir, out_dir, label=f"stage_{args.stage}_final")
        save_logs()
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
