#!/usr/bin/env bash
# Run the pinned ODE-POLICY code in its reference environment.
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,5p' "$0" >&2; exit 2; }
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env_ode_policy.sh"
: "${AG_RUN_DIR:?要用 launch_run.sh 启动}"
W=$AG_RUN_DIR/outputs/ODE-POLICY
mkdir -p "$AG_RUN_DIR/outputs"
cp -rL "$CODE/third_party/ODE-POLICY" "$W"
cd "$W"
script=$1; shift
exec bash "scripts/$script" "$@"
