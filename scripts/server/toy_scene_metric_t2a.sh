#!/usr/bin/env bash
# Run the toy discrete-geodesic solver and its validation.
set -euo pipefail
: "${AG_RUN_DIR:?Use launch_run.sh}"
: "${AG_SNAPSHOT:?Use launch_run.sh}"
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || { echo 'CPU only: GPU argument must be none' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
TOY_PYTHON=${TOY_PYTHON:-$AG_ENVS/openwam/bin/python}
mode=${1:?Expected tests, data, baseline, diagnostics or audit}
shift
case "$mode" in
  tests) exec "$TOY_PYTHON" tests/toy_scene_metric/run_tests.py "$@" ;;
  data|baseline) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2a --mode "$mode" "$@" ;;
  diagnostics) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.diagnostics "$@" ;;
  audit) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.audit "$@" ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
