#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source "$PWD/install/setup.bash"
export VENV_PATH="${VENV_PATH:-$PWD/linux_venv_20261113}"
source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-192}" GZ_PARTITION="${GZ_PARTITION:-msml642_reliability_expanded}"
export GZ_SIM_RESOURCE_PATH="$PWD/rl_nav/worlds:$PWD/src/vrx/vrx_gz/models:$PWD/src/vrx/vrx_urdf/vrx_gazebo/models:$PWD/src/vrx/vrx_urdf:$PWD/install/share:$PWD/install/wamv_description/share:$PWD/install/wamv_gazebo/share:${GZ_SIM_RESOURCE_PATH:-}"
out="${RELIABILITY_ABLATION_DIR:-validation/reliability_controller_v1/expanded_ablations}"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
urdf=$(mktemp --suffix=.urdf)
xacro "$(ros2 pkg prefix --share wamv_gazebo)/urdf/wamv_gazebo.urdf.xacro" namespace:=wamv locked:=true vrx_sensors_enabled:=true thruster_config:=H >"$urdf"
python - "$urdf" <<'PY'
import sys
import xml.etree.ElementTree as ET
robot = ET.parse(sys.argv[1])
for gazebo in robot.findall(".//gazebo"):
    for camera in gazebo.findall("sensor[@type='camera']"):
        gazebo.remove(camera)
robot.write(sys.argv[1], encoding="utf-8")
PY
sim=""
stop() {
  if [ -n "$sim" ]; then
    kill -TERM -- -"$sim" 2>/dev/null || true
    wait "$sim" || true
    sim=""
  fi
}
trap 'stop; rm -f -- "$urdf"' EXIT
launch() {
    setsid ros2 launch vrx_gz competition.launch.py world:=sydney_regatta_rl paused:=False headless:=True competition_mode:=False extra_gz_args:=--headless-rendering urdf:="$urdf" >>"$out/gazebo.log" 2>&1 &
    sim=$!
    timeout 180 ros2 topic echo /wamv/sensors/gps/gps/fix sensor_msgs/msg/NavSatFix --once >"$out/preflight.yaml"
}
launch
for speed in 1.2 0.6 0.0; do
  for task in stationkeeping waypoint wayfinding; do
    for profile in reliability baseline; do
      args=(--task "$task" --controller paired --episodes 3 --seed 144 --resume-project-batch
        --controller-profile "$profile" --current-speed "$speed" --fixed-current
        --model-dir models/td3_stage_3/savepoints/step_10000 --output-dir "$out/$profile/speed_$speed/$task")
      for attempt in 1 2 3; do
        if python -u -m rl_nav.eval_td3 "${args[@]}"; then break; else status=$?; fi
        if [ "$status" != 75 ] || [ "$attempt" = 3 ]; then exit "$status"; fi
        stop
        launch
      done
    done
  done
done
python -m rl_nav.reliability_gate "$out"
stop
model=models/td3_stage_3_reliability_v1
mkdir -- "$model"
launch
python -u -m rl_nav.train_td3 --stage 3 --timesteps 50000 --save-freq 10000 --target-streak 0 --seed 42 --controller-profile reliability --out-dir "$model" >"$model/training.log" 2>&1
stop
python -m rl_nav.learning_curves "$model"
export CONTROLLER_PROFILE=reliability BASE_MODEL_DIR="$model"
RUN_OFFICIAL_VAL=false OUT_ROOT=validation/reliability_controller_v1/development SEED=244 bash run_full_validation.sh
python -m rl_nav.reliability_gate --select validation/reliability_controller_v1/development
OUT_ROOT=validation/reliability_holdout_v1 SEED=344 bash run_full_validation.sh
