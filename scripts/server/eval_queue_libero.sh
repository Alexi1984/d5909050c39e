#!/usr/bin/env bash
# Evaluate saved LIBERO checkpoints in order.
# Arguments: [--contact-counting] [--official128] ACTIVE_GPUS FINAL_GPUS REPLICAS PORT RUN:STEP:LABEL[:SOLVER:STEPS] ...
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
# Optional leading flags (either order); preserve the original queue otherwise.
contact_args=""
policy_config=policy_config_ode_policy.yml
while [[ ${1:-} == --contact-counting || ${1:-} == --official128 ]]; do
  case $1 in
    --contact-counting)
      contact_args="--contact-rules $CODE/scripts/server/libero_eval/rules.json"
      export PYTHONPATH="$CODE:${PYTHONPATH:-}" ;;
    --official128) policy_config=policy_config_official128.yml ;;
  esac
  shift
done
[[ $# -ge 5 ]] || { echo "用法见文件头" >&2; exit 2; }
gpus_during=$1 gpus_after=$2 replicas=$3 port=$4
shift 4
for g in "$gpus_during" "$gpus_after"; do
  [[ $g =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "GPU 写成 2 或 0,1,2：$g" >&2; exit 2; }
done
[[ $replicas =~ ^[1-3]$ && $port =~ ^[0-9]{4,5}$ ]] || { echo "副本数（1–3）或端口不对：$replicas $port" >&2; exit 2; }
trains=()
for item in "$@"; do
  IFS=: read -r train step short solver nsteps extra <<< "$item"
  [[ -n $train && $step =~ ^[0-9]+$ && $short =~ ^[a-z0-9-]+$ && -z $extra ]] || { echo "条目不对：$item" >&2; exit 2; }
  if [[ -n $solver || -n $nsteps ]]; then
    [[ $solver =~ ^(euler|midpoint)$ && $nsteps =~ ^[1-9][0-9]*$ ]] || { echo "求解器或步数不对：$item" >&2; exit 2; }
    : "${AG_RUN_DIR:?少步评测的视图写在队列运行目录里，用 launch_run.sh 启动}"
  fi
  [[ -d $AG_RUNS/$train/logs ]] || { echo "没有训练运行：$AG_RUNS/$train" >&2; exit 3; }
  trains+=("$train")
done
trainings_done() { local r; for r in "${trains[@]}"; do [[ -f $AG_RUNS/$r/logs/exit_code ]] || return 1; done; }

saved() { grep -a -q "Saved.*checkpoint_step_${2}\.safetensors" "$AG_RUNS/$1/logs/run.log" 2>/dev/null; }
failed=0
for item in "$@"; do
  IFS=: read -r train step short solver nsteps extra <<< "$item"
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
  dir=$(dirname "${ckpts[0]}")
  if trainings_done; then gpu=$gpus_after; else gpu=$gpus_during; fi
  if [[ -n $solver ]]; then
    view=$AG_RUN_DIR/outputs/views/$short
    mkdir -p "$(dirname "$view")"
    "$CODE/scripts/server/with_openwam_env.sh" python "$CODE/third_party/OpenWAM/scripts/action_policy/make_sampling_view.py" \
      --ckpt-dir "$dir" --ckpt-name "checkpoint_step_$step.safetensors" --solver "$solver" --steps "$nsteps" --output "$view"
    echo "$(date -u +%FT%TZ) 视图 $view：$solver $nsteps 步"
    dir=$view
  fi
  [[ -f $dir/config.yaml && -f $dir/normalization_stats.npy ]] || { echo "$dir 缺 config.yaml 或 normalization_stats.npy" >&2; exit 4; }
  # EVAL_EXTRA_ARGS 原样追加在评测命令末尾，例如 --dry-run，用来先把整条队列路径走一遍。
  inner=$(cat <<EOF
set -euo pipefail
cd "\$OPENWAM_CODE"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GPUS=$gpu REPLICAS_PER_GPU=$replicas BASE_PORT=$port
export POLICY_CONFIG_PATH="\$OPENWAM_CODE/benchmarks/libero/$policy_config"
export OUTPUT_DIR="\$AG_RUN_DIR/outputs/libero"
if [[ -n '$contact_args' ]]; then export PYTHONPATH="$CODE:\$PYTHONPATH"; fi
bash benchmarks/libero/run_eval.sh '$dir' checkpoint_step_$step.safetensors --protocol ode_policy --suites object,spatial,goal,long --num-trials 20 --trial-start 0 --render-gpus $gpu --inference-mode sync --inference-horizon 8 --compile-enabled false --extra-deploy-arg optimization.dit_cache.enabled=false --extra-deploy-arg optimization.decode_video=false $contact_args ${EVAL_EXTRA_ARGS:-}
if [[ -n '$contact_args' ]]; then python '$CODE/scripts/server/libero_eval/summarize.py' "\$OUTPUT_DIR/summary.json"; fi
echo EVAL_DONE
EOF
)
  eval_run=$("$CODE/scripts/server/launch_run.sh" "eval-$short" "$gpu" -- "$CODE/scripts/server/with_openwam_env.sh" bash -c "$inner" | head -1)
  echo "$(date -u +%FT%TZ) $train step $step -> $eval_run"
  until [[ -f $AG_RUNS/$eval_run/logs/exit_code ]]; do sleep 30; done
  code=$(cat "$AG_RUNS/$eval_run/logs/exit_code")
  echo "$(date -u +%FT%TZ) $eval_run exit=$code"
  grep -a -E "^(libero_[a-z0-9]+|overall) " "$AG_RUNS/$eval_run/logs/run.log" | tail -n 5 || true
  [[ $code == 0 ]] || failed=1
done
exit $failed
