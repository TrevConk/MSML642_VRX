# MSML642 WAM-V Residual TD3 Navigation

Ryan Hutchens and Trevor Conklin

A single task-aware **Residual TD3** policy provides corrections to a PD controller for the WAM-V Unmanned Surface Vehicle (USV) across **Waypoint Navigation**, **Wayfinding**, and **Station Keeping** in Gazebo Harmonic with ROS 2 Jazzy.

The observation space uses eight stacked 22-feature frames (176 dimensions total) processed by a two-layer (128 × 128) MLP policy. Water current is applied as a simulator disturbance and is never included in the policy's observations.

---

## 1. Complete Setup (Ubuntu 24.04 / WSL2)

Run all commands from the repository root in Bash using a repository path without spaces.

### System Packages & ROS 2 Jazzy + Gazebo Harmonic

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-rosdep python3-colcon-common-extensions \
  ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-xacro

if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi

rosdep update
```

### Build VRX (`jazzy`) Source

```bash
mkdir -p src
git clone --branch jazzy https://github.com/osrf/vrx.git src/vrx
git -C src/vrx checkout --detach 7609d1bd90ce7edb29d040a082f949e8b089c864

source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/vrx --ignore-src --rosdistro jazzy -y
colcon build --merge-install --base-paths src/vrx
source install/setup.bash
```

### Python 3.12 Virtual Environment

```bash
python3.12 -m venv --system-site-packages linux_venv_20261113
source linux_venv_20261113/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The included model can be evaluated using CPU PyTorch. A GPU is not required.

Repeat the following in each new terminal:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source linux_venv_20261113/bin/activate
```

---

## 2. Model & Experiment Parameters

The final model was trained for 50,000 timesteps using a five-stage curriculum.

| Stage | Timesteps | Task | Current (m/s) |
|---|---|---|---|
| S1 | 0–2,000 | Waypoint | 0 |
| S2 | 2,000–10,000 | Waypoint | 0–1.2 |
| S3 | 10,000–30,000 | Wayfinding | 0–1.2 |
| S4 | 30,000–40,000 | Station Keeping | 0–1.2 |
| S5 | 40,000–50,000 | Combined | 0–1.2 |

The final trained model is included in:

`models/td3_curriculum_v4/savepoints/step_50000/`

- `td3_wamv.zip` — trained TD3 model
- `vec_normalize.pkl` — observation normalization parameters

The training log is located in `models/td3_curriculum_v4/monitor.csv`.

### Experiment Parameters

- Control rate: 5 Hz
- Maximum thrust: 4,000 N per thruster
- Goal radius: 3 m
- Observation space: 176 dimensions
- Action space: 3 dimensions (surge, turn, sway)
- Waypoint evaluation seeds: 42–51
- Wayfinding and Station Keeping evaluation seeds: 42–46
- LiDAR collision detection: disabled

Current force is calculated as:

`F = 350 * s + 450 * s^2`

where `s` is the current speed in m/s and `F` is the applied force in Newtons. This force is held constant throughout each episode.

---

## 3. Running the Simulation

### Terminal 1 — Launch Gazebo

For headless operation:

```bash
VRX_HEADLESS=True bash rl_nav/launch_navigation.sh
```

For operation with the GUI:

```bash
VRX_HEADLESS=False bash rl_nav/launch_navigation.sh
```

### Terminal 2 — Controller Configuration

```bash
export VRX_LEARN_APPROACH=1
export VRX_SLOW_APPROACH=0
export VRX_USE_LIDAR=0
export VRX_SHOW_GOALS=1
export VRX_SHOW_CURRENT=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

MODEL=models/td3_curriculum_v4/savepoints/step_50000
```

Goal and current markers can be disabled by setting
`VRX_SHOW_GOALS=0` and `VRX_SHOW_CURRENT=0`.

### Run a Wayfinding Demonstration

PD controller:

```bash
python -u -m rl_nav.eval_td3 --task wayfinding --controller pd \
  --fixed-current --current-speed 1.2 --episodes 1 --seed 42 \
  --model-dir "$MODEL" --output-dir validation/demo/pd
```

Residual TD3 controller:

```bash
python -u -m rl_nav.eval_td3 --task wayfinding --controller td3 \
  --fixed-current --current-speed 1.2 --episodes 1 --seed 42 \
  --model-dir "$MODEL" --output-dir validation/demo/td3
```

The task, current speed, and seed can be changed to evaluate
different scenarios.

Available tasks:

- `waypoint`
- `wayfinding`
- `stationkeeping`

Available controllers:

- `pd`
- `td3`
- `paired`

---

## 4. Paired Evaluation & Validation

The final model was evaluated against the PD baseline across
80 episodes. Wayfinding and station keeping use VRX-derived
targets and project-specific evaluation criteria rather than
official VRX scoring.

With Gazebo running and Terminal 2 configured as described above:

```bash
OUT=validation/v4_reproduction

# Waypoint: 0.0, 0.6, and 1.2 m/s
python -u -m rl_nav.eval_td3 --task waypoint --controller paired \
  --sweep --fixed-current --episodes 10 --seed 42 \
  --model-dir "$MODEL" --output-dir "$OUT/waypoint"

# Wayfinding: 1.2 m/s
python -u -m rl_nav.eval_td3 --task wayfinding --controller paired \
  --fixed-current --current-speed 1.2 --episodes 5 --seed 42 \
  --model-dir "$MODEL" --output-dir "$OUT/wayfinding"

# Station Keeping: 1.2 m/s
python -u -m rl_nav.eval_td3 --task stationkeeping --controller paired \
  --fixed-current --current-speed 1.2 --episodes 5 --seed 42 \
  --transit-seconds 60 --hold-seconds 30 \
  --model-dir "$MODEL" --output-dir "$OUT/stationkeeping"
```

Waypoint and wayfinding success requires reaching each
target within 3 m.

Station keeping success requires completing a 30-second
hold with RMS position error no greater than 3 m and
mean absolute heading error no greater than 30 degrees.

Simulation results may vary slightly between runs despite
using the same seeds.

---

## 5. Final Results

### Training Performance

| Task | Episodes | Success rate |
|---|---:|---:|
| Waypoint | 326 | 100.0% |
| Wayfinding | 185 | 99.5% |
| Station Keeping | 88 | 28.4% |
| Overall | 599 | 89.3% |

### Evaluation Performance

| Task | Current (m/s) | PD success | TD3 success | PD mean steps | TD3 mean steps |
|---|---:|---:|---:|---:|---:|
| Waypoint | 0.0 | 40% | 70% | 250.7 | 131.9 |
| Waypoint | 0.6 | 70% | 90% | 172.0 | 138.8 |
| Waypoint | 1.2 | 80% | 90% | 211.3 | 121.7 |
| Wayfinding | 1.2 | 100% | 100% | 833.2 | 685.4 |

Mean episode lengths include unsuccessful trials.

### Station Keeping

| Metric | PD | TD3 |
|---|---:|---:|
| Success rate | 0% | 0% |
| Hold completion | 100% | 100% |
| RMS position error (m) | 4.40 | 5.26 |
| Mean absolute heading error (deg) | 14.34 | 24.78 |

The addition of TD3 improved waypoint navigation success
and reduced wayfinding completion time but did not improve
station keeping.

Overall task-averaged success increased from 54.4% to 61.1%.

![Evaluation success](validation/report_figures/evaluation_success.png)

![Navigation performance](validation/report_figures/navigation_performance.png)

![Station keeping performance](validation/report_figures/stationkeeping_performance.png)

---

## 6. Project Files & Results

| File or Directory | Description |
|---|---|
| `rl_nav/wamv_env.py` | Environment, controllers, observations, and rewards |
| `rl_nav/wamv_io.py` | ROS 2 sensor and thruster interface |
| `rl_nav/gz_utils.py` | Gazebo utilities and current force application |
| `rl_nav/train_td3.py` | TD3 training and curriculum |
| `rl_nav/eval_td3.py` | Controller evaluation |
| `rl_nav/launch_navigation.sh` | Simulation launch |
| `rl_nav/worlds/` | Modified simulation world |
| `models/td3_curriculum_v4/` | Final model and training log |
| `validation/v4_final/` | Original evaluation results |
| `validation/report_figures/` | Final report figures |

The original Stage 3 models and results are retained for
reference in `models/td3_stage_3/`. These models are not
compatible with the updated V4 observation space.
