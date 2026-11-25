import argparse
import os
import shutil
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_nav.wamv_env import WamvCurrentEnv

STAGE_CONFIGS = {
    1: {"max_current_speed": 0.0, "waypoint_range": (10.0, 25.0)},  # Calm water
    2: {"max_current_speed": 0.6, "waypoint_range": (15.0, 35.0)},  # Moderate unknown currents
    3: {"max_current_speed": 1.2, "waypoint_range": (20.0, 45.0)},  # Strong unknown currents
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--timesteps", type=int, default=15000)
    parser.add_argument("--load-dir", type=str, default=None, help="Path to previous stage model dir")
    parser.add_argument("--no-residual", action="store_true", help="Disable PD base controller")
    args = parser.parse_args()

    cfg = STAGE_CONFIGS[args.stage]
    tmp_dir = f"/tmp/msml642_td3/stage_{args.stage}"
    out_dir = f"/mnt/c/Users/Trevor/PycharmProjects/MSML642_VRX/models/td3_stage_{args.stage}"
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    def make_env():
        env = WamvCurrentEnv(
            max_current_speed=cfg["max_current_speed"],
            waypoint_range=cfg["waypoint_range"],
            use_residual=not args.no_residual,
        )
        return Monitor(env, filename=os.path.join(tmp_dir, "monitor.csv"))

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
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.25 * np.ones(n_actions))

        model = TD3(
            "MlpPolicy",
            vec_env,
            action_noise=action_noise,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=500,
            batch_size=128,
            train_freq=(1, "step"),
            gradient_steps=2,
            tau=0.005,
            gamma=0.99,
            policy_kwargs=dict(net_arch=[64, 64]),
            tensorboard_log="/tmp/msml642_td3/tb_logs",
            device="cpu",
            verbose=1,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=5000,
        save_path=os.path.join(tmp_dir, "checkpoints"),
        name_prefix=f"td3_s{args.stage}",
    )

    try:
        # Always reset_num_timesteps=True so learning_starts refills the replay buffer on stage resume
        model.learn(total_timesteps=args.timesteps, callback=checkpoint_cb, reset_num_timesteps=True)
    except KeyboardInterrupt:
        print("Training interrupted—saving current weights...")
    finally:
        model.save(os.path.join(tmp_dir, "td3_wamv"))
        vec_env.save(os.path.join(tmp_dir, "vec_normalize.pkl"))

        shutil.copy2(os.path.join(tmp_dir, "td3_wamv.zip"), os.path.join(out_dir, "td3_wamv.zip"))
        shutil.copy2(os.path.join(tmp_dir, "vec_normalize.pkl"), os.path.join(out_dir, "vec_normalize.pkl"))
        print(f"Saved Stage {args.stage} model and VecNormalize stats to {out_dir}")
        vec_env.close()


if __name__ == "__main__":
    main()