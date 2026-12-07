#!/usr/bin/env bash
# Execute a command in the configured OpenWAM environment.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
source "$CODE/scripts/server/env_openwam.sh"
exec "$@"
