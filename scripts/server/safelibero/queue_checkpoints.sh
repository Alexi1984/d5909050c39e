#!/usr/bin/env bash
# 训练结束后，每个套件和障碍等级单独登记，在给定的共享 GPU 上评测。
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
gpus=$1 base_port=$2 step=$3
shift 3
[[ $gpus =~ ^[0-9]+(,[0-9]+)*$ && $base_port =~ ^[0-9]+$ && $step =~ ^[1-9][0-9]*$ && $# -gt 0 ]]
IFS=, read -ra cards <<< "$gpus"
suites=(safelibero_spatial safelibero_object safelibero_goal safelibero_long)
for item in "$@"; do
    arm=${item%%:*}
    train=$AG_RUNS/${item#*:}
    [[ $arm =~ ^(a0|a0-2|a|b|b-arm|c|b-arm-1|a0-2-75|b-arm-75|b-arm-mid)$ && -d $train/logs ]]
    until [[ -s $train/logs/exit_code ]]; do sleep 45; done
    [[ $(cat "$train/logs/exit_code") == 0 ]]
    weights=("$train"/outputs/checkpoints/*/"checkpoint_step_$step.safetensors")
    [[ ${#weights[@]} == 1 && -s ${weights[0]} ]]
    runs=()
    for level in I II; do
        for suite in "${suites[@]}"; do
            index=${#runs[@]}
            gpu=${cards[index % ${#cards[@]}]}
            port=$((base_port + index))
            run=$(bash "$CODE/scripts/server/launch_run.sh" "rq2-safe-$arm-${suite#safelibero_}-${level,,}" "$gpu" -- \
                env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
                scripts/server/with_openwam_env.sh python -u scripts/server/safelibero/eval_checkpoint.py \
                "${weights[0]}" "$suite" "$level" "$port")
            runs+=("$run")
            printf '%s\t%s\t%s\t%s\n' "$arm" "$suite" "$level" "$run" >> "$AG_RUN_DIR/outputs/children.tsv"
        done
    done
    failed=0
    for run in "${runs[@]}"; do
        until [[ -s $AG_RUNS/$run/logs/exit_code ]]; do sleep 30; done
        if [[ $(cat "$AG_RUNS/$run/logs/exit_code") != 0 ]]; then echo "Failed: $run" >&2; failed=1; fi
    done
    [[ $failed == 0 ]] || exit 1
done
