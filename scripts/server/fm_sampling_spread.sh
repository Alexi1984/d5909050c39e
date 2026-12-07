#!/usr/bin/env bash
# Measure prediction spread. Arguments: TRAIN_RUN STEP WINDOWS NOISE_DRAWS SAMPLING_SETTINGS.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
source "$CODE/scripts/server/env_openwam.sh"
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
[[ $# -eq 5 ]] || { echo "用法见文件头" >&2; exit 2; }
train=$1 step=$2 windows=$3 noises=$4 settings=$5
T=$AG_RUNS/$train
ckpts=("$T"/outputs/checkpoints/*/checkpoint_step_"$step".safetensors)
[[ ${#ckpts[@]} -eq 1 && -f ${ckpts[0]} ]] || { echo "checkpoint 不唯一或不存在：${ckpts[*]}" >&2; exit 3; }
[[ -f $T/outputs/history_stats.npy ]] || { echo "缺 $T/outputs/history_stats.npy" >&2; exit 3; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENWAM_CODE
cd "$OPENWAM_CODE"
python "$CODE/scripts/server/fm_sampling_spread.py" --ckpt-dir "$(dirname "${ckpts[0]}")" \
  --ckpt-name "checkpoint_step_$step.safetensors" --dataset-dir "$OPENWAM_LIBERO_DATA" \
  --history-stats "$T/outputs/history_stats.npy" --num-windows "$windows" --num-noises "$noises" \
  --settings "$settings" --output "$AG_RUN_DIR/outputs/spread.json"
