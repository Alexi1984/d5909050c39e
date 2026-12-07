#!/usr/bin/env bash
# Exercise the real queue/launcher with a random checkpoint and --dry-run only.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
: "${AG_RUN_DIR:?Use launch_run.sh}" "${AG_RUN_ID:?}"
checkpoint=$1
fixture=$AG_RUN_DIR/outputs/checkpoints/probe
mkdir -p "$fixture"
for file in config.yaml normalization_stats.npy checkpoint_step_0.safetensors; do
  ln -s "$checkpoint/$file" "$fixture/$file"
done
echo "Saved queue-test fixture checkpoint_step_0.safetensors (random, no training)"
export EVAL_EXTRA_ARGS=--dry-run
bash "$CODE/scripts/server/eval_queue_libero.sh" 1 1 1 19810 "$AG_RUN_ID:0:l4q-default"
bash "$CODE/scripts/server/eval_queue_libero.sh" --official128 1 1 1 19820 "$AG_RUN_ID:0:l4q-official128"
