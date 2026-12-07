#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "$0")/../.." && pwd)
source "$CODE/scripts/server/env.sh"
source "$CODE/scripts/server/env_ode_policy.sh"
exec "$@"
