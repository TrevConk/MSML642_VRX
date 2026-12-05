#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python_bin=${VRX_PYTHON:-python}
out_dir=${1:-models/td3_stage_3}
mkdir -p -- "$out_dir"

case ${2:-} in
    '')
        "$python_bin" -u -m rl_nav.train_td3 --stage 3 --timesteps 50000 --target-streak 0 \
            --save-freq 10000 --seed 42 --out-dir "$out_dir"
        ;;
    --eval-only) ;;
    *) printf 'Usage: %s [output-dir] [--eval-only]\n' "$0" >&2; exit 2 ;;
esac

"$python_bin" -m rl_nav.learning_curves "$out_dir"
"$python_bin" -u -m rl_nav.eval_td3 --controller paired --all-savepoints --task waypoint --sweep \
    --seed 42 --episodes 10 --model-dir "$out_dir" --output-dir "$out_dir/eval"

for task in wayfinding stationkeeping; do
    "$python_bin" -u -m rl_nav.eval_td3 --controller paired --all-savepoints --task "$task" \
        --current-speed 1.2 --fixed-current --seed 42 --episodes 5 \
        --model-dir "$out_dir" --output-dir "$out_dir/eval"
done
"$python_bin" -m rl_nav.checkpoint_report "$out_dir"
