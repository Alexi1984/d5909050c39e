#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
: "${AG_RUN_DIR:?Use launch_run.sh}"
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'Select one GPU'; exit 2; }
dataset=$1 geometry=$2 port=$3
[[ $geometry == euclidean || $geometry == so3 ]] || exit 2
test -f "$dataset/meta/READY.json"
exec timeout --signal=TERM --kill-after=20s 880s bash "$CODE/scripts/server/with_openwam_env.sh" \
  bash "$CODE/scripts/server/train_a2a_dit_libero.sh" 42 "$port" \
  dataloader.dataset_dir="$dataset" dataloader.history_rotation_scale=command_range \
  model.architecture.flow_geometry="$geometry" \
  training.debug=false training.max_steps=20 training.stop_at_epoch=null \
  training.checkpoint_epochs=null training.save_steps=null training.log_step_json=true
