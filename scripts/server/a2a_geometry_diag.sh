#!/usr/bin/env bash
# Compare checkpoints on matched windows. Arguments: EUCLIDEAN_RUN SO3_RUN STEP WINDOWS [SOLVER:STEPS].
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
source "$CODE/scripts/server/env_openwam.sh"
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
[[ $# -eq 4 || $# -eq 5 ]] || { echo "用法见文件头" >&2; exit 2; }
euclid=$1 manifold=$2 step=$3 windows=$4 setting=${5:-euler:1}
[[ $step =~ ^[0-9]+$ && $windows =~ ^[1-9][0-9]*$ ]] || { echo "步数或窗口数不对" >&2; exit 2; }
[[ $setting =~ ^(euler|midpoint):[1-9][0-9]*$ ]] || { echo "采样设置不对：$setting" >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$OPENWAM_CODE"
for pair in "euclidean:$euclid" "so3:$manifold"; do
  tag=${pair%%:*} train=${pair#*:}
  T=$AG_RUNS/$train
  ckpts=("$T"/outputs/checkpoints/*/checkpoint_step_"$step".safetensors)
  [[ ${#ckpts[@]} -eq 1 && -f ${ckpts[0]} ]] || { echo "$train 的 step $step checkpoint 不唯一或不存在：${ckpts[*]}" >&2; exit 3; }
  [[ -f $T/outputs/history_stats.npy ]] || { echo "缺 $T/outputs/history_stats.npy" >&2; exit 3; }
  echo "$(date -u +%FT%TZ) $tag：${ckpts[0]}，$windows 个窗口，$setting"
  python scripts/action_policy/sampling_diagnostics.py --ckpt-dir "$(dirname "${ckpts[0]}")" \
    --ckpt-name "checkpoint_step_$step.safetensors" --dataset-dir "$OPENWAM_LIBERO_DATA" \
    --history-stats "$T/outputs/history_stats.npy" --num-windows "$windows" --window-seed 0 --noise-seed 0 \
    --settings "$setting" --batch-size 16 --device cuda:0 \
    --output "$AG_RUN_DIR/outputs/$tag.json" --save-arrays "$AG_RUN_DIR/outputs/$tag.npz"
done
python scripts/action_policy/compare_a2a_geometry.py --euclidean "$AG_RUN_DIR/outputs/euclidean.npz" \
  --so3 "$AG_RUN_DIR/outputs/so3.npz" --setting "${setting/:/_}" --output "$AG_RUN_DIR/outputs/compare.json"
echo DIAG_DONE
