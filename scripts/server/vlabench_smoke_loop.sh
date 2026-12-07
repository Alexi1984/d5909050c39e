#!/usr/bin/env bash
# Check that the VLABench simulator and policy can exchange observations and actions.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
: "${AG_RUN_DIR:?用 launch_run.sh 启动}"
[[ $# -ge 2 && -f $1/config.yaml && $2 =~ ^[0-9]{4,5}$ ]] || { echo "用法见文件头" >&2; exit 2; }
ckpt=$1 port=$2 task=${3:-select_fruit} steps=${4:-8}
ls "$ckpt"/checkpoint_step_*.safetensors > /dev/null

server_log=$AG_RUN_DIR/logs/server.log
# compile 关掉：冒烟只跑几步，不值得等编译（README 部署自训 checkpoint 的例子也是 --compile-enabled false）。
setsid "$CODE/scripts/server/with_openwam_env.sh" bash -c \
  'cd "$OPENWAM_CODE" && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 && exec bash scripts/deploy.sh "$0" --device cuda:0 --port "$1" --compile-enabled false' \
  "$ckpt" "$port" > "$server_log" 2>&1 &
server=$!
trap 'kill -TERM -- -$server 2>/dev/null || true; wait $server 2>/dev/null || true' EXIT

for _ in $(seq 180); do
  kill -0 $server 2>/dev/null || { echo "服务端提前退出，见 $server_log" >&2; tail -n 30 "$server_log" >&2; exit 4; }
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then ready=1; break; fi
  sleep 5
done
[[ ${ready:-0} == 1 ]] || { echo "等了 15 分钟端口 $port 还没开" >&2; tail -n 30 "$server_log" >&2; exit 4; }
echo "$(date -u +%FT%TZ) 服务端就绪，端口 $port"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}"

"$CODE/scripts/server/with_vlabench_env.sh" bash "$CODE/third_party/OpenWAM/benchmarks/vlabench/run_smoke.sh" \
  loop "$task" "$steps" "127.0.0.1:$port"
echo "--- 服务端日志末尾"
tail -n 15 "$server_log"
echo SMOKE_LOOP_DONE
