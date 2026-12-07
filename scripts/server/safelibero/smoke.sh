#!/usr/bin/env bash
# launch_run.sh l4-safe-socket-smoke 1 -- bash .../safelibero/smoke.sh
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
port=${1:-18941}
CUDA_VISIBLE_DEVICES="" "$CODE/scripts/server/with_openwam_env.sh" python -u "$CODE/scripts/server/safelibero/scripted_server.py" --port "$port" > "$AG_RUN_DIR/logs/scripted_server.log" 2>&1 &
server_pid=$!
trap 'kill -TERM "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
# A bounded socket probe; the actual canonical adapter performs the real ping.
for i in $(seq 1 60); do
  if (echo > /dev/tcp/127.0.0.1/"$port") 2>/dev/null; then break; fi
  kill -0 "$server_pid" || { cat "$AG_RUN_DIR/logs/scripted_server.log"; exit 3; }
  sleep 1
done
bash "$CODE/scripts/server/safelibero/run.sh" "$CODE/scripts/server/safelibero/evaluate.py" --policy openwam --smoke --port "$port"
