#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
source "$CODE/scripts/server/env.sh"
source "$CODE/scripts/server/env_openwam.sh"
: "${AG_RUN_DIR:?Use launch_run.sh}"
export PYTHONPATH=$CODE:$PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=$AG_RUN_DIR/outputs/matplotlib
exec python -u "$@"
