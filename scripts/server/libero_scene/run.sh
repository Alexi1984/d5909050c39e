#!/usr/bin/env bash
# Run from an immutable snapshot through launch_run.sh <name> none -- bash .../run.sh <script> [args].
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=glx
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export LIBERO_PATH=${LIBERO_PATH:-$AG_WORKSPACES/third_party/LIBERO}
export PYTHONPATH=$LIBERO_PATH${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=$AG_RUN_DIR/libero_config
mkdir "$LIBERO_CONFIG_PATH"
# Config is unique to this run; no global or upstream configuration is changed.
set -o noclobber
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $LIBERO_PATH/libero/libero
bddl_files: $LIBERO_PATH/libero/libero/bddl_files
init_states: $LIBERO_PATH/libero/libero/init_files
datasets: $AG_DATA/libero-official-hdf5
assets: $LIBERO_PATH/libero/libero/assets
YAML
script=$1
shift
exec "${LIBERO_PYTHON:-$AG_ENVS/libero/bin/python}" -u "$CODE/scripts/server/libero_scene/$script.py" "$@"
