#!/usr/bin/env bash
# Run the toy flow-policy pipeline with configurable solver and sampling settings.
set -euo pipefail
: "${AG_RUN_DIR:?Use launch_run.sh}"
: "${AG_SNAPSHOT:?Use launch_run.sh}"
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || { echo 'CPU only: GPU argument must be none' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
TOY_PYTHON=${TOY_PYTHON:-$AG_ENVS/openwam/bin/python}
mode=${1:?Expected tests or convergence}
shift
case "$mode" in
  tests) exec "$TOY_PYTHON" tests/toy_scene_metric/run_tests.py "$@" ;;
  convergence) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_convergence "$@" ;;
  data|paths|calibrate|train|evaluate|select) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_run "$mode" "$@" ;;
  report) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_report "$@" ;;
  audit) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_cache_audit "$@" ;;
  cost) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_cost "$@" ;;
  reproduce) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_reproduce "$@" ;;
  thread-probe) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_thread_probe "$@" ;;
  queue) exec "$TOY_PYTHON" -m f7vt25v5.toy_scene_metric.t2b_queue "$@" ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
