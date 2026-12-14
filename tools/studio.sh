#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source tools/env.sh
exec "$PY" apps/studio.py "$@"
