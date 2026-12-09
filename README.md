# MSML642 WAM-V Residual TD3 Navigation

One Residual TD3 model controls a WAM-V in Waypoint navigation, Wayfinding, and Station Keeping. The simulator applies hidden water currents at 0.0, 0.6, or 1.2 m/s. The policy receives vessel and goal observations only.

## Setup

Use Ubuntu 24.04 or Ubuntu 24.04 under WSL2 with the ROS 2 Jazzy apt repository configured. Run the commands from the project root in Bash. Use a project path without spaces.

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-rosdep python3-colcon-common-extensions \
  ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-xacro
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then sudo rosdep init; fi
rosdep update

mkdir -p src
git clone --branch jazzy https://github.com/osrf/vrx.git src/vrx
git -C src/vrx checkout --detach 7609d1bd90ce7edb29d040a082f949e8b089c864

source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/vrx --ignore-src --rosdistro jazzy -y
colcon build --merge-install --base-paths src/vrx

python3.12 -m venv --system-site-packages linux_venv_20261113
source linux_venv_20261113/bin/activate
python -m pip install -r requirements.txt
```

The Jazzy `ros-gz` packages supply Gazebo Harmonic. The virtual environment uses system site packages to access the ROS Python bindings.

## Terminal 1 — Launch Gazebo

Set up the simulator terminal once.

```bash
source /opt/ros/jazzy/setup.bash
source "$PWD/install/setup.bash"
export GZ_SIM_RESOURCE_PATH="$PWD/rl_nav/worlds:$PWD/src/vrx/vrx_gz/models:$PWD/src/vrx/vrx_urdf/vrx_gazebo/models:$PWD/src/vrx/vrx_urdf:$PWD/install/share:$PWD/install/wamv_description/share:$PWD/install/wamv_gazebo/share:${GZ_SIM_RESOURCE_PATH:-}"
```

**For training and project validation**, launch Sydney Regatta. Once the WAM-V has spawned, run the Python command in Terminal 2. Leave this world running across project episodes.

```bash
ros2 launch vrx_gz competition.launch.py world:=sydney_regatta_rl paused:=False \
  headless:=True competition_mode:=False extra_gz_args:=--headless-rendering
```

**For official VRX validation**, stop Sydney Regatta and launch one of these worlds. Start the corresponding controller in Terminal 2 as soon as you launch, so it can subscribe before VRX releases the boat. You can also start the controller first and then launch the world to capture release at 0 s.

```bash
# Wayfinding
ros2 launch vrx_gz competition.launch.py world:=wayfinding_task paused:=False \
  headless:=True competition_mode:=False extra_gz_args:=--headless-rendering

# Station Keeping (stop Wayfinding first)
ros2 launch vrx_gz competition.launch.py world:=stationkeeping_task paused:=False \
  headless:=True competition_mode:=False extra_gz_args:=--headless-rendering
```

For a visible Gazebo window, use `headless:=False` and omit `extra_gz_args:=--headless-rendering`.

### Optional — Reduce headless rendering load

If the stock cameras slow the simulation, run this once in Terminal 1 before launching. It creates a temporary WAM-V URDF that keeps the stock links, joints, GPS, IMU, and LiDAR and removes only camera sensors.

```bash
wamv_urdf="$(mktemp --suffix=.urdf)"
xacro "$(ros2 pkg prefix --share wamv_gazebo)/urdf/wamv_gazebo.urdf.xacro" \
  namespace:=wamv locked:=true vrx_sensors_enabled:=true thruster_config:=H > "$wamv_urdf"
python3 - "$wamv_urdf" <<'PY'
import sys
from xml.etree import ElementTree as ET

robot = ET.parse(sys.argv[1])
for gazebo in robot.findall(".//gazebo"):
    for camera in gazebo.findall("sensor[@type='camera']"):
        gazebo.remove(camera)
robot.write(sys.argv[1], encoding="utf-8")
PY
```

After generating the file, append `urdf:="$wamv_urdf"` to the launch command in the same terminal. For example:

```bash
ros2 launch vrx_gz competition.launch.py world:=sydney_regatta_rl paused:=False \
  headless:=True competition_mode:=False extra_gz_args:=--headless-rendering urdf:="$wamv_urdf"
```

### Official worlds with hidden current

Stock task worlds run at zero injected current. To add the persistent wrench plugin while keeping the task scorer and bridge names, create a copy and launch it in Terminal 1.

```bash
world_dir="$(mktemp -d)"
python3 -m rl_nav.prepare_official_world wayfinding "$world_dir"
ros2 launch vrx_gz competition.launch.py world:="$world_dir/wayfinding_task.sdf" paused:=False \
  headless:=True competition_mode:=False extra_gz_args:=--headless-rendering
```

For Station Keeping, substitute `stationkeeping` and `stationkeeping_task.sdf`. In Terminal 2, add `--current-speed 1.2 --fixed-current` to the official evaluation command. Use `0.6` for moderate current. Reuse the copy when relaunching subsequent official trials.

## Terminal 2 — Train and evaluate

```bash
source /opt/ros/jazzy/setup.bash
source "$PWD/install/setup.bash"
source "$PWD/linux_venv_20261113/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

### Train Stage 3

With Sydney Regatta running, train to a new directory to preserve the supplied checkpoints.

```bash
python -u -m rl_nav.train_td3 --stage 3 --timesteps 50000 --save-freq 10000 \
  --target-streak 0 --seed 42 --controller-profile reliability --out-dir models/td3_stage_3_reliability_v1
python -m rl_nav.learning_curves models/td3_stage_3_reliability_v1
```

The trainer writes checkpoints to a unique directory under `/tmp/msml642_td3` and copies the model and normalizer into the output directory. Run training once per fresh output directory. The startup log gives the path to the live `monitor.csv`. Each completed episode also logs the latest per-task success, return, terrain contact, and timeout counts. The model directory gets a monitor snapshot at each savepoint.

### Run project validation

Keep Sydney Regatta running and choose a command below. `paired` runs PD and TD3 on each seed. `--all-savepoints` includes the final model and all five savepoints. Omit it to evaluate just the model pair in `--model-dir`.

Quick check with two randomly seeded episodes per controller.

```bash
python -m rl_nav.eval_td3 --task waypoint --controller paired --episodes 2 \
  --current-speed 0 --fixed-current --model-dir models/td3_stage_3 \
  --output-dir validation/quick
```

To reproduce the published benchmark, use the fixed-seed commands below.

```bash
MODEL=models/td3_stage_3
OUT=validation/paired

python -m rl_nav.eval_td3 --task waypoint --controller paired --all-savepoints \
  --sweep --episodes 10 --seed 42 --model-dir "$MODEL" --output-dir "$OUT"

python -m rl_nav.eval_td3 --task wayfinding --controller paired --all-savepoints \
  --fixed-wayfinding-route --current-speed 1.2 --fixed-current --episodes 5 --seed 42 \
  --model-dir "$MODEL" --output-dir "$OUT"

python -m rl_nav.eval_td3 --task stationkeeping --controller paired --all-savepoints \
  --current-speed 1.2 --fixed-current --episodes 5 --seed 42 \
  --transit-seconds 60 --hold-seconds 30 --model-dir "$MODEL" --output-dir "$OUT"
```

Each command writes episode and summary CSVs and one PNG per controller and episode under the output directory's `png/` folder. Paired evaluation also writes a `pd_vs_...` overlay for each TD3 model and seed. Filenames include the task, controller or checkpoint, current setting, and seed. Waypoint and Wayfinding plots show the targets, vessel path, and any current arrow. Station Keeping plots show the 3 m target boundary, first entry, and scored hold. The full runner refreshes the master CSV and the report after each task and current. Inspect the failure reasons and per-step telemetry before treating a batch as verified.

### Run official VRX validation

Launch the matching official world in Terminal 1 and run one command in Terminal 2. Official mode uses the VRX spawn and release clock. Each command selects one controller. Use `--controller pd` for a separate PD run.

```bash
MODEL=models/td3_stage_3/savepoints/step_10000

python -m rl_nav.eval_td3 --official --task wayfinding --controller td3 \
  --episodes 2 --model-dir "$MODEL" --output-dir validation/official

python -m rl_nav.eval_td3 --official --task stationkeeping --controller td3 \
  --episodes 1 --seed 42 --model-dir "$MODEL" --output-dir validation/official
```

For more than one official episode, the evaluator pauses between trials. **Stop Gazebo in Terminal 1, press Enter in Terminal 2, then relaunch the same world in Terminal 1.** Repeat when prompted. Each episode needs a fresh native scorer. The evaluator writes a combined episode CSV and summary CSV, plus one trajectory PNG per episode under `png/`. Official Wayfinding also writes one telemetry CSV per seed with per-step thrust, waypoint arrivals, and native minimum pose errors. CSVs capture the latest native score seen when the controller stops. Use `/vrx/task/info` to watch the scorer through its own `finished` state.

For a manual official overlay, run PD first and TD3 second in fresh worlds with the same seed and current settings. Pass the same `--official-comparison-dir validation/official/comparison` to both commands. The overlay is saved in the TD3 output's `png/` folder. The full validation script passes this option automatically.

The full validation script also uses `--official-full-window` and captures the native score at `finished`. Station Keeping continues controlling during that window. Its project pass still uses the first 30 seconds after arrival and the 60-second entry deadline.

### Episode counts and seeds

- `--episodes N` means N trials per controller and current speed. The defaults are **10** for project validation and **1** for official validation.
- Omit `--seed` to pick a random starting seed. The evaluator prints it and records each episode seed in the CSV. Pass the printed value as `--seed` to reproduce the episode sequence.
- `--seed 42 --episodes 5` uses 42 through 46. Project Wayfinding samples three fresh 15–35 m legs starting at the project spawn. Each leg heads generally north into open water. A paired comparison uses the same GPS targets and current vector for each controller at a given seed and current setting. The episode CSV records the exact GPS targets and the generated east/north coordinates in metres relative to the nominal spawn. Use `--fixed-wayfinding-route` for the original course from the published project benchmark. Official Wayfinding uses the native scorer's fixed course.

## Run the full checkpoint suite

Use a completed model directory containing the final model and all five savepoints. The runner launches the simulators itself, so close any simulator using the same ROS domain first.

```bash
BASE_MODEL_DIR=models/td3_stage_3_reliability_v1 OUT_ROOT=validation/reliability_holdout_v1 \
  CONTROLLER_PROFILE=reliability SEED=344 bash run_full_validation.sh
```

`OUT_ROOT` must be a new directory. The suite runs one PD baseline for each scenario per validation mode and compares it against all six TD3 models. It writes `all_trials_summary.csv` and `suite_report.md` to the output root and leaves the per-run CSVs and plots in their own folders.

Project resets verify that GPS and IMU have advanced and that the vessel has settled. If verification still fails after three attempts, the full runner restarts Gazebo once and resumes the same batch from completed rows. Infrastructure errors are logged separately. A confirmed hull–terrain contact terminates the episode with a collision penalty.

For a controller ablation, run the same paired task, seed, and current twice into different directories. Use `--controller-profile baseline` for the existing control law and `--controller-profile reliability` for the near-goal thrust recovery, southern-bank steering guard, and bounded Station Keeping hold compensation. Project Waypoint and Wayfinding use one-leg and three-leg variants of the same seeded northbound corridor. The corridor is provisional until its turn clearance is surveyed. Reset verification also checks that both thrusters have returned to their forward azimuth.

## Terminal 3 — Optional topic checks

```bash
source /opt/ros/jazzy/setup.bash
source "$PWD/install/setup.bash"
ros2 topic list
ros2 topic hz /wamv/sensors/gps/gps/fix
ros2 topic echo /vrx/task/info
```

In the matching official world, run one stream per terminal or stop it with Ctrl+C.

```bash
ros2 topic echo /vrx/wayfinding/mean_error
ros2 topic echo /vrx/wayfinding/min_errors
ros2 topic echo /vrx/stationkeeping/pose_error
ros2 topic echo /vrx/stationkeeping/mean_pose_error
```

For a manual thruster check in the simulator, stop the Python controller first. Send a small command and then zero it.

```bash
ros2 topic pub --once /wamv/thrusters/left/thrust std_msgs/msg/Float64 '{data: 100.0}'
ros2 topic pub --once /wamv/thrusters/left/thrust std_msgs/msg/Float64 '{data: 0.0}'
```

## Repository contents and benchmark settings

- `rl_nav/` contains the Gymnasium environment, training and evaluation modules, report tools, and current-enabled Sydney Regatta world. The upstream checkout and build outputs are local dependencies.
- Keep `td3_wamv.zip` and `vec_normalize.pkl` together for each checkpoint. Earlier local runs and retired wrappers are archived under `.archive/pre_final/`. Its `manifest.csv` records the original locations.
- Stage 3 uses a 20% Waypoint, 35% Wayfinding, and 45% Station Keeping mix with hidden currents sampled up to 1.2 m/s. The CPU TD3 network uses two 128-unit layers, a 50,000-transition replay buffer, learning rate `1e-4`, batch size 128, and `VecNormalize`. The controller runs at 5 Hz with four stacked 15-feature observations. The persistent wrench magnitude is `350s + 450s²` N for current speed `s` in m/s.
- The published sweep used seeds 42–51 at 0.0, 0.6, and 1.2 m/s for Waypoint and seeds 42–46 at 1.2 m/s for Wayfinding and Station Keeping. Project Station Keeping allows 60 s to arrive and requires a full 30 s hold with RMS position error at most 3.0 m and mean absolute yaw error at most 30°. Official VRX scores come from the native task topics.
