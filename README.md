# MSML642 WAM-V Residual TD3 Navigation

A single task-aware **Residual TD3** policy controls the WAM-V Unmanned Surface Vehicle (USV) across **Waypoint navigation**, **VRX Wayfinding**, and **VRX Station Keeping** in Gazebo Harmonic with ROS 2 Jazzy. The observation space uses four stacked 15-feature frames (60 dimensions total) processed by a two-layer (`128 × 128`) MLP policy. Water current is applied strictly as a simulator disturbance and is **never** included in the policy's observations.

Project evaluation is scoped strictly to waypoint navigation, VRX Wayfinding, and VRX Station Keeping across calm (`0.0 m/s`), moderate (`0.6 m/s`), and strong (`1.2 m/s`) hidden current regimes. Perception, acoustic perception/tracking, wildlife encounter, path following, and scan/dock/deliver benchmarks are excluded.

---

## 1. Complete Setup (Ubuntu 24.04 / WSL2)

Run all commands from the repository root in Bash using a repository path without spaces.

### System Packages & ROS 2 Jazzy + Gazebo Harmonic
Install ROS 2 Jazzy, `ros_gz` (which supplies Gazebo Harmonic), `xacro`, and `colcon`:

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-rosdep python3-colcon-common-extensions \
  ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-xacro

if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
```

### Build Pinned VRX (`jazzy`) Source
Clone VRX on the `jazzy` branch, check out the tested commit `7609d1bd90ce7edb29d040a082f949e8b089c864`, install ROS dependencies, and build the workspace overlay:

```bash
mkdir -p src
git clone --branch jazzy https://github.com/osrf/vrx.git src/vrx
git -C src/vrx checkout --detach 7609d1bd90ce7edb29d040a082f949e8b089c864

source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/vrx --ignore-src --rosdistro jazzy -y
colcon build --merge-install --base-paths src/vrx
source install/setup.bash
```

### Python 3.12 Virtual Environment (`linux_venv_20261113`)
Create the virtual environment with `--system-site-packages` so it accesses ROS 2 / `ros_gz_interfaces` packages from `/opt/ros/jazzy` and `install/`, then install pinned Python dependencies from `requirements.txt`:

```bash
python3.12 -m venv --system-site-packages linux_venv_20261113
source linux_venv_20261113/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export VRX_PYTHON="$(command -v python)"
```

Repeat the ROS setup (`source /opt/ros/jazzy/setup.bash` and `source install/setup.bash`) and `source linux_venv_20261113/bin/activate` in every new terminal used for Gazebo, training, evaluation, or topic inspection.

---

## 2. Seeds, Checkpoints & Experiment Parameters

* **Model Checkpoints & Normalizers (`models/td3_stage_3/`):** Each directory contains paired `td3_wamv.zip` and `vec_normalize.pkl` files for the root `final` model and 10,000-step savepoints (`savepoints/step_10000` through `savepoints/step_50000`). The unified `step_10000` savepoint achieved the highest balanced score across tasks (98.9% balanced success), while `final` and all 10k savepoints are preserved for inspection. No file in the bundle exceeds 1.24 MB (no external download is required once cloned).
* **Random Seeds:**
  * Training default: `--seed 42`
  * Waypoint evaluation: `--seed 42` with `--episodes 10` (seeds `42–51` per current speed)
  * Wayfinding and Station Keeping evaluations: `--seed 42` with `--episodes 5` (seeds `42–46` at `1.2 m/s`)
* **Current Regimes & Drag Model:** Calm (`0.0 m/s`), moderate (`0.6 m/s`), and strong (`1.2 m/s`) horizontal currents. Hydrodynamic force magnitude is `350 * s + 450 * s^2` N for current speed `s` (m/s), applied via persistent Gazebo wrench and cleared on episode/environment cleanup.
* **TD3 & Environment Parameters:**
  * Control rate: `5 Hz` (`dt = 0.2 s`), `max_thrust = 4000.0 N`, `goal_radius = 3.0 m`, `collision_dist = 2.0 m`
  * Stage 3 multitask mix: `20%` Waypoint, `35%` Wayfinding, `45%` Station Keeping (`max_steps = 750` in Stage 3 training; `350` for Waypoint eval; `1500` for Wayfinding eval)
  * Station Keeping protocol: `60 s` maximum transit window to enter the `3.0 m` radius, followed by a `30 s` hold window (excursions after arrival remain in the hold window). Pass requires completing the full `30 s` collision-free hold with hold position RMS `<= 3.0 m` and hold mean absolute yaw error `<= 30°`.
  * TD3 architecture & hyperparameters: `MlpPolicy` (`net_arch=[128, 128]`), CPU execution (`device="cpu"`), `learning_rate=1e-4`, `buffer_size=50000`, `learning_starts=1000`, `batch_size=128`, `tau=0.005`, `gamma=0.99`, `policy_delay=2`, `target_policy_noise=0.25`, `target_noise_clip=0.5`, exploration `NormalActionNoise(sigma=0.15)`, `VecNormalize(norm_obs=True, norm_reward=True, clip_obs=10.0)`, and near-zero (`* 0.01`) final actor initialization.

---

## 3. How to Run Training

### Terminal 1 — Launch Current-Enabled Sydney Regatta World
```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source linux_venv_20261113/bin/activate
bash rl_nav/launch_navigation.sh extra_gz_args:=--headless-rendering
```

### Terminal 2 — Train Stage 3 Residual TD3
Stage 3 defaults to `50,000` timesteps (`--target-streak 0` so it runs the full budget and saves every `10,000` steps). Training writes to a unique `/tmp/msml642_td3/stage_3_*` folder first and copies artifacts into `--out-dir` (or `models/td3_stage_3` by default):

```bash
cd /mnt/c/Users/Trevor/PycharmProjects/MSML642_VRX
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source linux_venv_20261113/bin/activate
export VRX_PYTHON="$(command -v python)"

python -m rl_nav.train_td3 --stage 3 --seed 42
```

To train into a separate reproduction directory without altering `models/td3_stage_3`:

```bash
python -m rl_nav.train_td3 --stage 3 --seed 42 --out-dir models/td3_stage_3_reproduction
```

---

## 4. Unofficial / Paired Evaluation & Validation Plots

With the current-enabled `sydney_regatta_rl` world running in **Terminal 1**, run the paired PD vs. TD3 suite in **Terminal 2** (`--eval-only` evaluates all checkpoints against PD without retraining):

```bash
export VRX_PYTHON="$(command -v python)"
bash rl_nav/run_benchmarks.sh models/td3_stage_3 --eval-only
```

### Generating Validation Plots & CSVs to a Custom Output Folder
To run the individual paired evaluations and write plots and CSVs to a dedicated folder (such as `validation/paired`):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MODEL=models/td3_stage_3
OUT=validation/paired

# Waypoint sweep: fixed 0.0, 0.6, and 1.2 m/s (10 episodes each, seeds 42-51)
python -m rl_nav.eval_td3 --task waypoint --controller paired --all-savepoints \
  --sweep --episodes 10 --seed 42 --model-dir "$MODEL" --output-dir "$OUT"

# VRX Wayfinding: fixed 1.2 m/s (5 episodes, seeds 42-46)
python -m rl_nav.eval_td3 --task wayfinding --controller paired --all-savepoints \
  --fixed-current --current-speed 1.2 --episodes 5 --seed 42 \
  --model-dir "$MODEL" --output-dir "$OUT"

# VRX Station Keeping: fixed 1.2 m/s (5 episodes, seeds 42-46, 60s transit + 30s hold)
python -m rl_nav.eval_td3 --task stationkeeping --controller paired --all-savepoints \
  --fixed-current --current-speed 1.2 --episodes 5 --seed 42 --transit-seconds 60 \
  --hold-seconds 30 --model-dir "$MODEL" --output-dir "$OUT"
```

### What the Validation Plots & CSVs Show
* **Waypoint & Wayfinding:** CSVs report `success`, `steps`, `final_dist_m`, `mean_cte_m`, and `reward`. Trajectory plots display controller paths, start dots, numbered waypoint stars (`*`), and a current arrow (`1 m/s = 5 m` arrow length) for nonzero currents.
* **Station Keeping:** CSVs report `success`, `steps`, `initial_dist_m`, `final_dist_m`, `first_30s_rms_m`, `rms_position_error_m`, `hold_rms_position_error_m`, `hold_mean_heading_error_deg`, `hold_completed`, and `reward`. Trajectory plots mark the target with a star (`*`), draw a dashed **`3.0 m` target-radius circle**, mark first entry with a diamond (`D`), and highlight the scored hold window with a bold trajectory segment.

---

## 5. Official VRX Task Evaluation (`wayfinding_task` & `stationkeeping_task`)

Run **one world at a time** with a fresh simulator per trial, keeping `competition_mode:=False` so VRX score and metric bridges remain active. Each stock world has 10 s initialization, 10 s preparation, and a 300 s scoring window in simulation time.

### Launch One Official World (Terminal 1)
```bash
# Wayfinding official world:
VRX_WORLD=wayfinding_task bash rl_nav/launch_navigation.sh \
  competition_mode:=False extra_gz_args:=--headless-rendering

# Or Station Keeping official world (stop Wayfinding first):
VRX_WORLD=stationkeeping_task bash rl_nav/launch_navigation.sh \
  competition_mode:=False extra_gz_args:=--headless-rendering
```

### Run Controller in Official Mode (Terminal 2)
Start the controller before launching the world to capture the task release at 0 simulated seconds. `--official` waits for release without teleporting the vessel and exits on controller completion or native `finished`. Official Wayfinding writes a seed-specific `*_telemetry.csv` with the active waypoint, arrival flag, elapsed time, ENU position and target, distance, thrust commands, and the latest native minimum pose errors. The controller reduces surge on approach and advances on entry into the 3 m radius.

```bash
# Official Wayfinding (TD3 10k checkpoint)
python -m rl_nav.eval_td3 --official --task wayfinding --controller td3 --seed 42 \
  --model-dir models/td3_stage_3/savepoints/step_10000 --output-dir validation/official

# Official Station Keeping (TD3 10k checkpoint; stop Wayfinding world and launch Station Keeping world first)
python -m rl_nav.eval_td3 --official --task stationkeeping --controller td3 --seed 42 \
  --model-dir models/td3_stage_3/savepoints/step_10000 --output-dir validation/official
```
*(Use `--controller pd` for a separate PD baseline run in a fresh world launch.)*

### Inspect Live ROS 2 Sensor, Thruster & Official VRX Scoring Topics (Terminal 3)
```bash
ros2 topic echo /clock
ros2 topic echo /wamv/sensors/gps/gps/fix
ros2 topic echo /wamv/sensors/imu/imu/data
ros2 topic echo /wamv/joint_states
ros2 topic echo /wamv/thrusters/left/thrust
ros2 topic echo /wamv/thrusters/right/thrust
ros2 topic echo /wamv/thrusters/left/pos
ros2 topic echo /wamv/thrusters/right/pos
ros2 topic echo /vrx/task/info

# Wayfinding official error streams
ros2 topic echo /vrx/wayfinding/mean_error
ros2 topic echo /vrx/wayfinding/min_errors

# Station Keeping official error streams
ros2 topic echo /vrx/stationkeeping/pose_error
ros2 topic echo /vrx/stationkeeping/mean_pose_error
```

### Official World with Hidden Currents
Stock VRX task SDFs do not include a persistent wrench subscriber. To test with hidden currents (`0.6` or `1.2 m/s`) while keeping the official scoring plugin and world name:

```bash
world_dir="$(mktemp -d)"
python -m rl_nav.prepare_official_world stationkeeping "$world_dir"
VRX_WORLD="$world_dir/stationkeeping_task.sdf" bash rl_nav/launch_navigation.sh \
  competition_mode:=False extra_gz_args:=--headless-rendering
```
*(Use `wayfinding` and `wayfinding_task.sdf` for Wayfinding.)* Then pass `--current-speed 1.2 --fixed-current` (or `0.6`) to `eval_td3.py` in `--official` mode.

---
