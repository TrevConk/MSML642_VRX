#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# CONFIGURATION HEADER
# ==============================================================================
SEED="${SEED-144}"                # Integer starting seed (or "" for a shared random seed)
RUN_PROJECT_VAL=true             # Run Sydney Regatta project validation
RUN_OFFICIAL_VAL="${RUN_OFFICIAL_VAL:-true}"  # Run Official VRX validation
HEADLESS=true                    # true = headless rendering, false = Gazebo GUI
STRIP_CAMERAS=true               # Remove camera sensors to speed up simulation

# Project Validation Settings (runs 0.0, 0.6, and 1.2 m/s across all tasks)
CURRENT_SPEEDS=("0.0" "0.6" "1.2")
PROJ_WAYPOINT_EPISODES="10"
PROJ_WAYFINDING_EPISODES="10"
PROJ_STATIONKEEPING_EPISODES="10"
TRANSIT_SECONDS="60"
HOLD_SECONDS="30"

# Official Validation Settings (auto-relaunches Gazebo per episode)
OFFICIAL_WAYFINDING_EPISODES="2"
OFFICIAL_STATIONKEEPING_EPISODES="1"
OFFICIAL_CURRENT_SPEEDS=("0.0" "0.6" "1.2")   # "0.0" uses stock world; >0 injects wrench

# Checkpoints & Paths
VENV_PATH="${VENV_PATH:-${VIRTUAL_ENV:-$PWD/linux_venv_20261113}}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-models/td3_stage_3}"
OUT_ROOT="${OUT_ROOT:-validation/full_suite}"
CONTROLLER_PROFILE="${CONTROLLER_PROFILE:-baseline}"
RESUME_PROJECT_VAL="${RESUME_PROJECT_VAL:-false}"
RESUME_OFFICIAL_VAL="${RESUME_OFFICIAL_VAL:-false}"

MODEL_DIRS=(
  "${BASE_MODEL_DIR}/savepoints/step_10000"
  "${BASE_MODEL_DIR}/savepoints/step_20000"
  "${BASE_MODEL_DIR}/savepoints/step_30000"
  "${BASE_MODEL_DIR}/savepoints/step_40000"
  "${BASE_MODEL_DIR}/savepoints/step_50000"
  "${BASE_MODEL_DIR}"
)
# ==============================================================================

# 1. Source ROS 2, Workspace, and Linux Python Venv on /mnt/c
set +u
source /opt/ros/jazzy/setup.bash
source "$PWD/install/setup.bash"
source "${VENV_PATH}/bin/activate"
set -u

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export GZ_SIM_RESOURCE_PATH="$PWD/rl_nav/worlds:$PWD/src/vrx/vrx_gz/models:$PWD/src/vrx/vrx_urdf/vrx_gazebo/models:$PWD/src/vrx/vrx_urdf:$PWD/install/share:$PWD/install/wamv_description/share:$PWD/install/wamv_gazebo/share:${GZ_SIM_RESOURCE_PATH:-}"

mkdir -p "$(dirname -- "$OUT_ROOT")"
if [[ "$RESUME_OFFICIAL_VAL" == "true" ]]; then
  if [[ "$RUN_OFFICIAL_VAL" != "true" || ! -d "$OUT_ROOT/project" || -e "$OUT_ROOT/official" ]]; then
    echo "Official resume requires completed project outputs and a fresh official directory." >&2
    exit 2
  fi
  project_trials=$(((${#MODEL_DIRS[@]} + 1) * ${#CURRENT_SPEEDS[@]} *
    (PROJ_WAYPOINT_EPISODES + PROJ_WAYFINDING_EPISODES + PROJ_STATIONKEEPING_EPISODES)))
  python -m rl_nav.suite_report "$OUT_ROOT" --base-seed "$SEED" --expected-trials "$project_trials"
elif [[ "$RESUME_PROJECT_VAL" == "true" ]]; then
  if [[ "$RUN_OFFICIAL_VAL" != "false" || ! -d "$OUT_ROOT/project" ]]; then
    echo "Project resume requires an existing project output directory and RUN_OFFICIAL_VAL=false." >&2
    exit 2
  fi
else
  mkdir -- "$OUT_ROOT"
fi
TMP_WORK_DIR="$(mktemp -d)"
GZ_PID=""
TRIAL_PID=""

cleanup() {
  if [[ -n "$TRIAL_PID" ]]; then
    kill "$TRIAL_PID" 2>/dev/null || true
    wait "$TRIAL_PID" 2>/dev/null || true
  fi
  stop_gazebo
  rm -rf "$TMP_WORK_DIR"
}
trap cleanup EXIT

stop_gazebo() {
  if [[ -n "${GZ_PID}" ]] && kill -0 "${GZ_PID}" 2>/dev/null; then
    echo "[SIM] Stopping Gazebo (PID ${GZ_PID})..."
    kill -TERM -- "-${GZ_PID}" 2>/dev/null || true
    wait "${GZ_PID}" 2>/dev/null || true
  fi
  GZ_PID=""
  sleep 2
}

wait_for_wamv() {
  echo "[SIM] Waiting for WAM-V GPS topic to publish..."
  python3 - <<'PY'
import time, rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix

rclpy.init()
node = Node("sim_ready_waiter")
received = False
def cb(_msg):
    global received
    received = True

sub = node.create_subscription(NavSatFix, "/wamv/sensors/gps/gps/fix", cb, 10)
deadline = time.time() + 90.0
while time.time() < deadline and not received:
    rclpy.spin_once(node, timeout_sec=0.5)
node.destroy_node()
rclpy.shutdown()
if not received:
    raise SystemExit("Timed out waiting for /wamv/sensors/gps/gps/fix")
print("[SIM] WAM-V is live.")
PY
}

launch_gazebo() {
  local world_arg="$1"
  stop_gazebo

  local launch_args=(
    "world:=${world_arg}"
    "paused:=False"
    "competition_mode:=False"
  )

  if [[ "$HEADLESS" == "true" ]]; then
    launch_args+=("headless:=True" "extra_gz_args:=--headless-rendering")
  else
    launch_args+=("headless:=False")
  fi

  if [[ -n "${WAMV_URDF:-}" && -f "${WAMV_URDF}" ]]; then
    launch_args+=("urdf:=${WAMV_URDF}")
  fi

  echo "[SIM] Launching world: ${world_arg}"
  setsid ros2 launch vrx_gz competition.launch.py "${launch_args[@]}" >> "${OUT_ROOT}/gazebo.log" 2>&1 &
  GZ_PID=$!
  wait_for_wamv
}

# 2. Optional Camera-Stripped URDF
WAMV_URDF=""
if [[ "$STRIP_CAMERAS" == "true" ]]; then
  WAMV_URDF="${TMP_WORK_DIR}/wamv_no_cam.urdf"
  xacro "$(ros2 pkg prefix --share wamv_gazebo)/urdf/wamv_gazebo.urdf.xacro" \
    namespace:=wamv locked:=true vrx_sensors_enabled:=true thruster_config:=H > "$WAMV_URDF"
  python3 - "$WAMV_URDF" <<'PY'
import sys
from xml.etree import ElementTree as ET
robot = ET.parse(sys.argv[1])
for gazebo in robot.findall(".//gazebo"):
    for camera in gazebo.findall("sensor[@type='camera']"):
        gazebo.remove(camera)
robot.write(sys.argv[1], encoding="utf-8")
PY
  echo "[SETUP] Generated camera-stripped URDF at ${WAMV_URDF}"
fi

if [[ -z "$SEED" ]]; then
  SEED="$(python -c 'import secrets; print(secrets.randbits(32))')"
fi
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer or empty." >&2
  exit 2
fi
echo "[SETUP] Suite base seed: $SEED. Project Wayfinding uses seeded routes; official VRX targets are fixed."
seed_args=(--seed "$SEED")

# ==============================================================================
# PART 1: PROJECT VALIDATION (0.0, 0.6, and 1.2 m/s across all checkpoints)
# ==============================================================================
if [[ "$RUN_PROJECT_VAL" == "true" && "$RESUME_OFFICIAL_VAL" != "true" ]]; then
  launch_gazebo "sydney_regatta_rl"
  for speed in "${CURRENT_SPEEDS[@]}"; do
    out_dir="${OUT_ROOT}/project/speed_${speed}"
    for task in waypoint wayfinding stationkeeping; do
      case "$task" in
        waypoint) episodes="$PROJ_WAYPOINT_EPISODES" ;;
        wayfinding) episodes="$PROJ_WAYFINDING_EPISODES" ;;
        stationkeeping) episodes="$PROJ_STATIONKEEPING_EPISODES" ;;
      esac
      echo "=== [PROJECT | ${speed} m/s] ${task} (${episodes} ep, PD and all checkpoints) ==="
      eval_args=(--task "$task" --controller paired --all-savepoints --resume-project-batch
        --controller-profile "$CONTROLLER_PROFILE"
        --current-speed "$speed" --fixed-current --episodes "$episodes"
        --transit-seconds "$TRANSIT_SECONDS" --hold-seconds "$HOLD_SECONDS"
        "${seed_args[@]}" --model-dir "$BASE_MODEL_DIR" --output-dir "$out_dir")
      if python -u -m rl_nav.eval_td3 "${eval_args[@]}"; then
        :
      else
        status=$?
        if [[ "$status" != 75 ]]; then
          exit "$status"
        fi
        printf '%s,%s,project_reset_failed\n' "$task" "$speed" >> "$OUT_ROOT/infrastructure_retries.csv"
        launch_gazebo "sydney_regatta_rl"
        python -u -m rl_nav.eval_td3 "${eval_args[@]}"
      fi
      python -m rl_nav.suite_report "$OUT_ROOT" --base-seed "$SEED"
    done
  done
  stop_gazebo
fi

# ==============================================================================
# PART 2: OFFICIAL VRX VALIDATION (Fresh Gazebo launch per episode)
# ==============================================================================
if [[ "$RUN_OFFICIAL_VAL" == "true" ]]; then
  # Pre-build wrench-enabled official worlds once
  python3 -m rl_nav.prepare_official_world wayfinding "$TMP_WORK_DIR"
  python3 -m rl_nav.prepare_official_world stationkeeping "$TMP_WORK_DIR"

  run_official_trial() {
    local world="$1" output="$2" started_at=$SECONDS
    shift 2
    mkdir -p "$output"
    echo "[OFFICIAL] Preparing evaluator for $output"
    python -u -m rl_nav.eval_td3 --official --official-full-window --official-fresh-start \
      --output-dir "$output" "$@" >"$output/evaluator.log" 2>&1 &
    TRIAL_PID=$!
    until grep -q '^Starting ' "$output/evaluator.log"; do
      if ! kill -0 "$TRIAL_PID" 2>/dev/null || ((SECONDS - started_at >= 180)); then
        cat "$output/evaluator.log" >&2
        echo "Official evaluator did not become ready: $output" >&2
        return 1
      fi
      sleep 1
    done
    launch_gazebo "$world"
    if ! wait "$TRIAL_PID"; then
      cat "$output/evaluator.log" >&2
      return 1
    fi
    TRIAL_PID=""
    cat "$output/evaluator.log"
    stop_gazebo
  }

  run_official_task() {
    local task="$1" num_episodes="$2" stock_world="$3" wrench_world="$4"
    local speed ep model_dir checkpoint world
    local -a current_args
    for speed in "${OFFICIAL_CURRENT_SPEEDS[@]}"; do
      world="$stock_world"
      current_args=()
      if [[ "$speed" != "0.0" && "$speed" != "0" ]]; then
        world="$wrench_world"
        current_args=(--current-speed "$speed" --fixed-current)
      fi
      for ((ep=0; ep<num_episodes; ep++)); do
        local seed="$((10#$SEED + ep))"
        local scenario="${OUT_ROOT}/official/speed_${speed}/${task}"
        run_official_trial "$world" "$scenario/pd/ep_${ep}" --task "$task" --controller pd --episodes 1 \
          --controller-profile "$CONTROLLER_PROFILE" \
          --seed "$seed" "${current_args[@]}" --official-comparison-dir "$scenario/comparison" \
          --transit-seconds "$TRANSIT_SECONDS" --hold-seconds "$HOLD_SECONDS"
        for model_dir in "${MODEL_DIRS[@]}"; do
          checkpoint="$(basename "$model_dir")"
          [[ "$model_dir" == "$BASE_MODEL_DIR" ]] && checkpoint="final"
          run_official_trial "$world" "$scenario/td3/$checkpoint/ep_${ep}" --task "$task" --controller td3 --episodes 1 \
            --controller-profile "$CONTROLLER_PROFILE" \
            --seed "$seed" "${current_args[@]}" --official-comparison-dir "$scenario/comparison" \
            --transit-seconds "$TRANSIT_SECONDS" --hold-seconds "$HOLD_SECONDS" \
            --model-dir "$model_dir"
        done
        python -m rl_nav.suite_report "$OUT_ROOT" --base-seed "$SEED"
      done
    done
  }

  run_official_task "wayfinding" "$OFFICIAL_WAYFINDING_EPISODES" "wayfinding_task" "${TMP_WORK_DIR}/wayfinding_task.sdf"
  run_official_task "stationkeeping" "$OFFICIAL_STATIONKEEPING_EPISODES" "stationkeeping_task" "${TMP_WORK_DIR}/stationkeeping_task.sdf"
fi

expected=0
controllers_per_scenario=$((${#MODEL_DIRS[@]} + 1))
if [[ "$RUN_PROJECT_VAL" == "true" ]]; then
  expected=$((expected + controllers_per_scenario * ${#CURRENT_SPEEDS[@]} *
    (PROJ_WAYPOINT_EPISODES + PROJ_WAYFINDING_EPISODES + PROJ_STATIONKEEPING_EPISODES)))
fi
if [[ "$RUN_OFFICIAL_VAL" == "true" ]]; then
  expected=$((expected + controllers_per_scenario * ${#OFFICIAL_CURRENT_SPEEDS[@]} *
    (OFFICIAL_WAYFINDING_EPISODES + OFFICIAL_STATIONKEEPING_EPISODES)))
fi
python -m rl_nav.suite_report "$OUT_ROOT" --base-seed "$SEED" --complete --expected-trials "$expected"
echo "All requested validation runs complete. Results saved under: ${OUT_ROOT}"
