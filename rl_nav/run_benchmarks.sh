#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

source /opt/ros/jazzy/setup.bash
source install/setup.bash

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

export VRX_LEARN_APPROACH=1
export VRX_SLOW_APPROACH=0
export VRX_USE_LIDAR=0
export VRX_SHOW_GOALS=0
export VRX_SHOW_CURRENT=0

python_bin=${VRX_PYTHON:-python}
model_dir=models/td3_curriculum_v4/savepoints/step_50000
out_dir=${1:-validation/v4_reproduction}

mkdir -p -- "$out_dir"

# Waypoint evaluation
"$python_bin" -u -m rl_nav.eval_td3 \
    --controller paired --task waypoint \
    --sweep --fixed-current --seed 42 --episodes 10 \
    --model-dir "$model_dir" \
    --output-dir "$out_dir/waypoint"

# Wayfinding and Station Keeping evaluation
for task in wayfinding stationkeeping; do
    "$python_bin" -u -m rl_nav.eval_td3 \
        --controller paired --task "$task" \
        --current-speed 1.2 --fixed-current \
        --seed 42 --episodes 5 \
        --model-dir "$model_dir" \
        --output-dir "$out_dir/$task"
done