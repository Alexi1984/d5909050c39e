#!/usr/bin/env bash
# 给 OpenWAM 的 VLABench 客户端脚本（third_party/OpenWAM/benchmarks/vlabench/*.sh）准备环境变量后执行一条命令。
# 用法：launch_run.sh <名称> <GPU> -- scripts/server/with_vlabench_env.sh \
#          bash third_party/OpenWAM/benchmarks/vlabench/run_smoke.sh env select_fruit
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
export VLABENCH_PATH=${VLABENCH_PATH:-$AG_WORKSPACES/third_party/VLABench}
export VLABENCH_PYTHON=${VLABENCH_PYTHON:-$AG_ENVS/vlabench/bin/python}
[[ -d $VLABENCH_PATH/VLABench/assets/obj && -x $VLABENCH_PYTHON ]] || { echo "Set VLABENCH_PATH and VLABENCH_PYTHON to an installed VLABench environment" >&2; exit 3; }
# 客户端脚本自己把 VLABENCH_PATH 和脚本目录加进 PYTHONPATH；这里清掉继承来的，免得别的环境的包混进来。
unset PYTHONPATH
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
# 评测结果写进本次运行目录，不写快照。
if [[ -n ${AG_RUN_DIR:-} ]]; then export VLABENCH_SAVE_DIR=$AG_RUN_DIR/outputs/vlabench_eval; fi
exec "$@"
