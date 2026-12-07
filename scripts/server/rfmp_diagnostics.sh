#!/usr/bin/env bash
# Compute integration diagnostics for one checkpoint at multiple action sampling resolutions.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
source "$CODE/scripts/server/env_openwam.sh"
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
[[ $# -ge 2 ]] || { echo "用法见文件头" >&2; exit 2; }
settings=$1
shift
[[ $settings =~ ^(euler|midpoint):[1-9][0-9]*(,(euler|midpoint):[1-9][0-9]*)*$ ]] || { echo "采样设置不对：$settings" >&2; exit 2; }
for item in "$@"; do
  IFS=: read -r train step short extra <<< "$item"
  [[ -n $train && $step =~ ^[0-9]+$ && $short =~ ^[a-z0-9-]+$ && -z $extra ]] || { echo "条目不对：$item" >&2; exit 2; }
  [[ -d $AG_RUNS/$train/logs ]] || { echo "没有训练运行：$AG_RUNS/$train" >&2; exit 3; }
  [[ ! -e $AG_RUN_DIR/outputs/$short.json ]] || { echo "输出已存在：$AG_RUN_DIR/outputs/$short.json" >&2; exit 3; }
done
saved() { grep -a -q "Saved.*checkpoint_step_${2}\.safetensors" "$AG_RUNS/$1/logs/run.log" 2>/dev/null; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$OPENWAM_CODE"
for item in "$@"; do
  IFS=: read -r train step short <<< "$item"
  T=$AG_RUNS/$train
  echo "$(date -u +%FT%TZ) 等 $train 的 step $step"
  until saved "$train" "$step"; do
    if [[ -f $T/logs/exit_code ]] && ! saved "$train" "$step"; then
      echo "$(date -u +%FT%TZ) $train 已结束（exit $(cat "$T/logs/exit_code")），没有 step $step 的 checkpoint" >&2
      exit 4
    fi
    sleep 60
  done
  ckpts=("$T"/outputs/checkpoints/*/checkpoint_step_"$step".safetensors)
  [[ ${#ckpts[@]} -eq 1 && -f ${ckpts[0]} ]] || { echo "step $step 的 checkpoint 不唯一或不存在：${ckpts[*]}" >&2; exit 4; }
  [[ -f $T/outputs/history_stats.npy ]] || { echo "缺 $T/outputs/history_stats.npy" >&2; exit 4; }
  echo "$(date -u +%FT%TZ) $short：${ckpts[0]}，设置 $settings"
  python scripts/action_policy/sampling_diagnostics.py --ckpt-dir "$(dirname "${ckpts[0]}")" \
    --ckpt-name "checkpoint_step_$step.safetensors" --dataset-dir "$OPENWAM_LIBERO_DATA" \
    --history-stats "$T/outputs/history_stats.npy" --num-windows 1024 --window-seed 0 --noise-seed 0 \
    --settings "$settings" --batch-size 16 --device cuda:0 --output "$AG_RUN_DIR/outputs/$short.json"
  echo "$(date -u +%FT%TZ) $short 完成"
done
echo DIAG_DONE
