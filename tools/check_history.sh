#!/usr/bin/env bash
set -euo pipefail
: "${TACTILE_HISTORY_ROOT:?Set the read-only historical root explicitly}"
: "${TACTILE_HISTORY_SUMS:?Set its frozen SHA256 manifest explicitly}"
cd "$TACTILE_HISTORY_ROOT"
sha256sum -c "$TACTILE_HISTORY_SUMS"
