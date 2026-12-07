#!/usr/bin/env bash
# Launch an isolated run from a code checkout or a stamped snapshot.
# Usage: launch_run.sh NAME GPU_LIST_OR_none -- COMMAND [ARG ...].
set -euo pipefail

usage() { sed -n '2,3p' "$0" >&2; exit 2; }
[[ $# -ge 4 ]] || usage
name=$1; gpus=$2; shift 2
[[ ${1:-} == -- ]] || usage
shift
[[ $# -ge 1 ]] || usage
[[ $name =~ ^[a-z0-9][a-z0-9_-]{0,48}$ ]] || { echo "名称只用小写字母、数字、- 和 _：$name" >&2; exit 2; }
if [[ $gpus == none ]]; then gpus=""; elif ! [[ $gpus =~ ^[0-9]+(,[0-9]+)*$ ]]; then echo "Use a comma-separated GPU list or none：$gpus" >&2; exit 2; fi

CODE=$(cd "$(dirname "$0")/../.." && pwd)
SNAP=$(dirname "$CODE")
if [[ -f $SNAP/SNAPSHOT_ID && -f $SNAP/COMMIT && -f $SNAP/MANIFEST.txt ]]; then
  snapshot_id=$(cat "$SNAP/SNAPSHOT_ID")
else
  SNAP=$CODE
  snapshot_id=$(git -C "$CODE" rev-parse --verify HEAD)
fi
source "$CODE/scripts/server/env.sh"

run_id=$(date -u +%Y%m%dT%H%M%SZ)-$name
RUN=$AG_RUNS/$run_id
mkdir -p "$AG_RUNS"
mkdir "$RUN"
mkdir "$RUN/logs" "$RUN/outputs"
if [[ $SNAP == "$CODE" ]]; then
  echo "$snapshot_id" > "$RUN/SNAPSHOT_ID"
  echo "$snapshot_id" > "$RUN/COMMIT"
  git -C "$CODE" ls-tree -r "$snapshot_id" > "$RUN/MANIFEST.txt"
else
  cp "$SNAP/SNAPSHOT_ID" "$SNAP/COMMIT" "$SNAP/MANIFEST.txt" "$RUN/"
fi
printf '%q ' "$@" > "$RUN/command.txt"; echo >> "$RUN/command.txt"
{
  echo '#!/usr/bin/env bash'
  echo 'set -uo pipefail'
  for var in AG_ROOT AG_WORKSPACES AG_ENVS AG_DATA AG_MODELS AG_RUNS AG_CACHE; do
    printf 'export %s=%q\n' "$var" "${!var}"
  done
  for var in FLOW_MIN_FREE_BYTES FLOW_MAX_OUTPUT_BYTES FLOW_TIME_LIMIT_SECONDS OPENWAM_ENV ODE_ENV ODE_DATA LIBERO_PYTHON LIBERO_PATH SAFELIBERO_ROOT SAFELIBERO_PYTHON VLABENCH_PATH VLABENCH_PYTHON AG_LIBERO_SCENE_DATA AG_LIBERO_ODE_DATA AG_LIBERO_ZARR AG_LIBERO_STATS AG_LIBERO_REPORT OPENWAM_HISTORY_REFERENCE TOY_PYTHON; do
    if [[ -n ${!var:-} ]]; then printf 'export %s=%q\n' "$var" "${!var}"; fi
  done
  printf 'export AG_CODE_ROOT=%q\n' "$CODE"
  echo "source '$CODE/scripts/server/env.sh'"
  echo "export CUDA_VISIBLE_DEVICES='$gpus'"
  echo "export AG_RUN_DIR='$RUN'"
  echo "export AG_RUN_ID='$run_id'"
  echo "export AG_SNAPSHOT='$SNAP'"
  echo "export PYTHONPATH='$CODE/src'\${PYTHONPATH:+:\$PYTHONPATH}"
  echo "cd '$CODE'"
  cat "$RUN/command.txt"
} > "$RUN/logs/run.sh"
date -u +%Y-%m-%dT%H:%M:%SZ > "$RUN/logs/start_time"

account=$(id -un)
clean_env=$(printf 'HOME=%q USER=%q LOGNAME=%q' "$HOME" "$account" "$account")
tmux new-session -d -s "ag-$run_id" \
  "env -i $clean_env LANG=C.UTF-8 TERM=xterm PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin bash '$RUN/logs/run.sh' > '$RUN/logs/run.log' 2>&1; echo \$? > '$RUN/logs/exit_code'; date -u +%Y-%m-%dT%H:%M:%SZ > '$RUN/logs/end_time'"

echo "$run_id"
echo "快照：$snapshot_id" >&2
echo "运行目录：$RUN" >&2
echo "tmux 会话：ag-${run_id}（tmux attach -t ag-$run_id 查看）" >&2
