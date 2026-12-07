#!/usr/bin/env bash
# Evaluate a checkpoint in VLABench.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
[[ $# -ge 5 && -f $1/config.yaml && $2 =~ ^[0-9]{4,5}$ && $5 =~ ^[0-9]+$ ]] || { echo "用法见文件头" >&2; exit 2; }
ckpt=$1 port0=$2 tracks=$3 tasks=$4 episodes=$5
shift 5
ls "$ckpt"/checkpoint_step_*.safetensors > /dev/null
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?launch_run.sh 须给出 GPU}"

servers=() ports=()
cleanup() { for s in "${servers[@]}"; do kill -TERM -- "-$s" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT
for i in "${!gpus[@]}"; do
  port=$((port0 + i)); ports+=("$port")
  CUDA_VISIBLE_DEVICES=${gpus[$i]} setsid "$CODE/scripts/server/with_openwam_env.sh" bash -c \
    'cd "$OPENWAM_CODE" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 && exec bash scripts/deploy.sh "$@"' \
    deploy "$ckpt" --device cuda:0 --port "$port" "$@" > "$AG_RUN_DIR/logs/server_gpu${gpus[$i]}.log" 2>&1 &
  servers+=($!)
done

for i in "${!gpus[@]}"; do
  ready=0
  for _ in $(seq 360); do
    kill -0 "${servers[$i]}" 2>/dev/null || { echo "GPU ${gpus[$i]} 的服务端提前退出" >&2; tail -n 30 "$AG_RUN_DIR/logs/server_gpu${gpus[$i]}.log" >&2; exit 4; }
    if (exec 3<>"/dev/tcp/127.0.0.1/${ports[$i]}") 2>/dev/null; then ready=1; break; fi
    sleep 5
  done
  [[ $ready == 1 ]] || { echo "等了 30 分钟端口 ${ports[$i]} 还没开" >&2; exit 4; }
done
echo "$(date -u +%FT%TZ) ${#gpus[@]} 个服务端就绪，端口 ${ports[*]}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

rc=0
GPUS=$(IFS=,; echo "${gpus[*]}") "$CODE/scripts/server/with_vlabench_env.sh" \
  bash "$CODE/third_party/OpenWAM/benchmarks/vlabench/multi_eval.sh" \
  "$tracks" "$tasks" "$episodes" "$(IFS=,; echo "${ports[*]}")" || rc=$?
echo "$(date -u +%FT%TZ) multi_eval.sh 退出码 $rc"
for g in "${gpus[@]}"; do echo "--- GPU $g 服务端日志末尾"; tail -n 5 "$AG_RUN_DIR/logs/server_gpu$g.log"; done
echo VLABENCH_EVAL_DONE
exit $rc
