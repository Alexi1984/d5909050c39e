#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
export SAFELIBERO_ROOT=${SAFELIBERO_ROOT:-$AG_WORKSPACES/third_party/SafeLIBERO}
export LIBERO_PATH=$SAFELIBERO_ROOT/safelibero
export PYTHONPATH=$CODE:$CODE/src:$LIBERO_PATH:$CODE/third_party/OpenWAM:$CODE/third_party/OpenWAM/benchmarks/libero
export LIBERO_CONFIG_PATH=$AG_RUN_DIR/safelibero_config
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Upstream init files are trusted, pinned numpy pickles, not weights. PyTorch >=2.6 changed its default.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
if [[ ${L4_SOFTWARE_RENDER:-0} == 1 ]]; then
  export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
else
  export MUJOCO_EGL_DEVICE_ID=${L4_RENDER_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
  [[ $MUJOCO_EGL_DEVICE_ID =~ ^[0-9]+$ ]] || { echo 'Select one rendering GPU' >&2; exit 2; }
fi
mkdir "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $LIBERO_PATH/libero/libero
bddl_files: $LIBERO_PATH/libero/libero/bddl_files
init_states: $LIBERO_PATH/libero/libero/init_files
datasets: $AG_DATA/libero-official-hdf5
assets: $LIBERO_PATH/libero/libero/assets
YAML
exec "${SAFELIBERO_PYTHON:-$AG_ENVS/safelibero/bin/python}" -u "$@"
