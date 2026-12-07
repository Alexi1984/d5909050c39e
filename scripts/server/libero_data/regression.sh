#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
: "${AG_RUN_DIR:?Use launch_run.sh}"
: "${OPENWAM_HISTORY_REFERENCE:?Set the comparison checkout for the compatibility tests}"
export OPENWAM_HISTORY_REFERENCE
exec bash "$CODE/scripts/server/libero_data/run_openwam.sh" -m pytest -q -p no:cacheprovider \
  --basetemp="$AG_RUN_DIR/outputs/pytest" \
  "$CODE/third_party/OpenWAM/tests/dataloader/test_libero_history_reference_windows.py" \
  "$CODE/third_party/OpenWAM/tests/dataloader/test_libero_history_validation.py" \
  "$CODE/third_party/OpenWAM/tests/test_action_history.py"
