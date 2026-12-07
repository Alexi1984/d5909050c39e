#!/usr/bin/env bash
# Run VLABench evaluation once a training run has completed successfully.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
[[ $# -ge 7 && -d $1/logs ]] || { sed -n '2,7p' "$0" >&2; exit 2; }
run=$1 name=$2 gpus=$3 port=$4 tracks=$5 tasks=$6 episodes=$7
shift 7
log=$run/logs/chain_eval_launch.log
until [[ -s $run/logs/exit_code ]]; do sleep 60; done
rc=$(cat "$run/logs/exit_code")
if [[ $rc != 0 ]]; then echo "$(date -u +%FT%TZ) 训练 exit $rc，不启动评测" | tee -a "$log"; exit 1; fi
shopt -s nullglob
ckpts=("$run"/outputs/checkpoints/*/config.yaml)
if [[ ${#ckpts[@]} != 1 ]]; then
  echo "$(date -u +%FT%TZ) checkpoint 目录应恰有一个，实有 ${#ckpts[@]} 个，不启动评测" | tee -a "$log"; exit 3
fi
ckpt=$(dirname "${ckpts[0]}")
echo "$(date -u +%FT%TZ) 训练 exit 0，评测 $ckpt" | tee -a "$log"
"$CODE/scripts/server/launch_run.sh" "$name" "$gpus" -- \
  scripts/server/vlabench_eval.sh "$ckpt" "$port" "$tracks" "$tasks" "$episodes" "$@" 2>&1 | tee -a "$log"
