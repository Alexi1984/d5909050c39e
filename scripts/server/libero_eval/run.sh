#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LIBERO_PATH=${LIBERO_PATH:-$AG_WORKSPACES/third_party/LIBERO}
export PYTHONPATH=$CODE:$LIBERO_PATH:$CODE/scripts/server/libero_scene:$CODE/third_party/OpenWAM:$CODE/third_party/OpenWAM/benchmarks/libero${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=$AG_RUN_DIR/libero_config
export LIBERO_CONFIG_ROOT=$LIBERO_CONFIG_PATH
mkdir "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $LIBERO_PATH/libero/libero
bddl_files: $LIBERO_PATH/libero/libero/bddl_files
init_states: $LIBERO_PATH/libero/libero/init_files
datasets: $AG_DATA/libero-official-hdf5
assets: $LIBERO_PATH/libero/libero/assets
YAML
export MUJOCO_GL=glx
exec "${LIBERO_PYTHON:-$AG_ENVS/libero/bin/python}" -u "$@"
