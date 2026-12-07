#!/usr/bin/env bash
# Evaluate a reference FM-DiT checkpoint. Arguments: CHECKPOINT STEPS.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
source_ckpt=${1:?用法见文件头}
steps=${2:?用法见文件头}
[[ $source_ckpt == /* && -f $source_ckpt ]] || { echo "checkpoint 须是存在的绝对路径：$source_ckpt" >&2; exit 2; }
[[ $steps =~ ^[1-9][0-9]*$ ]] || { echo "步数不对：$steps" >&2; exit 2; }
target=$AG_RUN_DIR/outputs/il_outputs/fm_dit/libero_4suite/checkpoints/$(basename "$source_ckpt")
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$CODE/scripts/server/with_ode_env.sh" python \
  "$CODE/scripts/server/make_reference_steps_ckpt.py" "$source_ckpt" "$target" "$steps"
exec "$CODE/scripts/server/eval_reference_libero.sh" "$target"
