#!/usr/bin/env bash
# Run the CPU toy-scene simulator, training loop or tests.
set -euo pipefail
: "${AG_RUN_DIR:?Use launch_run.sh}"
: "${AG_SNAPSHOT:?Use launch_run.sh}"
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || { echo 'CPU-only: launch with GPU argument none' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
TOY_PYTHON=${TOY_PYTHON:-$AG_ENVS/openwam/bin/python}
[[ -x $TOY_PYTHON ]] || { echo "Missing existing environment: $TOY_PYTHON" >&2; exit 3; }
mode=${1:?Expected tests or smoke}
shift
case "$mode" in
  tests) exec "$TOY_PYTHON" tests/toy_scene_metric/run_tests.py "$@" ;;
  smoke) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.run --config configs/toy_scene_metric/t1_smoke.json "$@" ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
