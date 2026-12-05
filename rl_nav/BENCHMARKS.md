# Residual TD3 multitask benchmark

Run from the repository root in Ubuntu 24.04 under WSL. Launch Gazebo in
one terminal and leave it running for training and evaluation.

```bash
bash rl_nav/launch_navigation.sh extra_gz_args:=--headless-rendering
```

In a second terminal, select the project Python environment and unified output
directory.

```bash
export VRX_PYTHON="$PWD/../virtual-enviornments/linux_venv_20261113/bin/python"
bash rl_nav/run_benchmarks.sh models/td3_stage_3
```

The workflow trains Stage 3 from scratch for 50,000 steps with streak stopping
disabled. It saves the model and observation normalizer at 10,000-step
intervals and at the end. Pass `--eval-only` after the output directory to
evaluate the saved models. The report is written to `RESULTS.md`.

## Training curriculum

Each reset has a 20% chance of one waypoint, a 35% chance of two or three
sequential waypoints, and a 45% chance of Station Keeping. The first
navigation bearing spans the full circle. Subsequent goals vary the turn angle
and retain the hull's momentum. Training uses a spawn 40 m east of the
benchmark spawn to give full-angle targets more open water. Station targets
start 0.5–8 m from the training spawn, with a random target yaw, signed surge,
and a 30-second episode. Station reward favors small position and yaw
errors and penalizes residual magnitude and changes.

One actor and critic with two 128-unit hidden layers cover all tasks. Four
15-feature frames contain signed body-frame displacement, Station Keeping
and Wayfinding indicators, and the unblended station yaw sine and cosine.
The yaw features are zero outside Station Keeping. The observation contains
no current values.
Current speed is sampled uniformly from 0 to 1.2 m/s during training.
Waypoint handoffs refill all four frames against the new target. Both
controllers reduce forward thrust as heading error grows past 60° and can
turn in place at 90° or more.

## Station Keeping control

VRX reads the yaw in `goal_pose` as radians and compares it with Gazebo world
yaw. The custom world is ENU with zero heading offset. IMU readings at Gazebo
headings 0 and π/2 matched those values. The old position-heading blend gave
the target yaw zero weight outside the 3 m station radius.

At zero azimuth the two aft thrusters supply longitudinal force and yaw
torque. They supply no direct lateral force at the target heading, so a
static equilibrium at zero velocity in a beam current requires a sway
actuator. Station Keeping uses the existing azimuth joints. Position PD
produces independent body-frame surge and sway and heading PD tracks the
fixed target yaw at every distance. The allocator counters the yaw moment
from aft-applied sway and tapers thrust while the joints turn. PD receives
no integral, feedforward, or current compensation signal. TD3 can add bounded
residual surge, sway, and yaw corrections.

In a dedicated 30-second probe starting at the target with a 1,068 N beam
load (the 1.2 m/s force magnitude), azimuth PD measured 2.63 m RMS position
error and 7.98° mean absolute yaw error. A separate seed-42 preflight using
the VRX target measured 2.99 m post-arrival RMS and 10.71° yaw error.

## Paired evaluation

A shared PD baseline and each checkpoint run the same seeds in each
scenario. The waypoint sweep uses seeds 42–51 at fixed 0.0, 0.6, and 1.2 m/s.
Wayfinding and Station Keeping each use seeds 42–46 at fixed 1.2 m/s. The
seed determines direction and scenario. The current vector is exported for
analysis and stays outside the policy's observation. Gazebo wave phase and
residual hull motion may vary between resets.

Wayfinding uses the three bundled VRX GPS targets in order, a 3 m acceptance
radius, and a 1,500-step cap. CTE is measured against the active leg's line.
The core tasks run in the current-enabled Sydney Regatta world and use
project scoring.

The bundled station target is approximately 5.9 m from the benchmark
spawn in the local WGS84 approximation. The CSV records the GPS-derived
initial distance after the reset settles. Each controller has 60 seconds
to reach the 3 m target zone and then 30 seconds to hold it. Departures
after arrival remain in the hold score. Success requires a full
collision-free hold with RMS position error at most 3 m and mean absolute
yaw error at most 30°. The CSV includes full-episode RMS, first-30-second
RMS, arrival time, and RMS for completed hold windows. Partial windows have
their elapsed hold time recorded and blank hold RMS values.
