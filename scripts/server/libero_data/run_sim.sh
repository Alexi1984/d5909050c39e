#!/usr/bin/env bash
# CPU simulation, optionally software-only rendering; always use launch_run.sh.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=glx
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export LIBERO_PATH=${LIBERO_PATH:-$AG_WORKSPACES/third_party/LIBERO}
export PYTHONPATH=$CODE:$LIBERO_PATH:$CODE/scripts/server/libero_scene${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=$AG_RUN_DIR/libero_config
mkdir "$LIBERO_CONFIG_PATH"
set -o noclobber
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $LIBERO_PATH/libero/libero
bddl_files: $LIBERO_PATH/libero/libero/bddl_files
init_states: $LIBERO_PATH/libero/libero/init_files
datasets: $AG_DATA/libero-official-hdf5
assets: $LIBERO_PATH/libero/libero/assets
YAML
if [[ ${1:-} == --software-render ]]; then
  shift
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
fi
exec "${LIBERO_PYTHON:-$AG_ENVS/libero/bin/python}" -u "$@"
