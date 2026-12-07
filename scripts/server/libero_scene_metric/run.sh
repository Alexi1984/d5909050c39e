#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LIBERO_PATH=${LIBERO_PATH:-$AG_WORKSPACES/third_party/LIBERO}
export PYTHONPATH=$CODE/src:$CODE:$CODE/scripts/server/libero_scene_metric:$CODE/scripts/server/libero_scene:$LIBERO_PATH${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=$AG_RUN_DIR/libero_config
export MUJOCO_GL=glx
mkdir "$LIBERO_CONFIG_PATH"
set -o noclobber
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $LIBERO_PATH/libero/libero
bddl_files: $LIBERO_PATH/libero/libero/bddl_files
init_states: $LIBERO_PATH/libero/libero/init_files
datasets: $AG_DATA/libero-official-hdf5
assets: $LIBERO_PATH/libero/libero/assets
YAML
mode=$1
shift
if [[ $mode == collect || $mode == exact || $mode == upgrade_geometry || $mode == geometry_tests || $mode == export_geometry || $mode == audit_export_exact ]]; then
    exec "${LIBERO_PYTHON:-$AG_ENVS/libero/bin/python}" -u "$CODE/scripts/server/libero_scene_metric/$mode.py" "$@"
fi
if [[ $mode == calibrate_penalty ]]; then
    source "$CODE/scripts/server/env_openwam.sh"
fi
exec "$AG_ENVS/openwam/bin/python" -u "$CODE/scripts/server/libero_scene_metric/$mode.py" "$@"
