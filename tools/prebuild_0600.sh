#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
check="$root/../tactile_delivery_check_20261210/0600"
mkdir -p "$check/source"
trap 'printf "FAILED_exit_%s\n" "$?" > "$root/runs/overnight_clock/0600_status.txt"' ERR
cd "$root"
git archive HEAD | tar -xf - -C "$check/source"
cp -a toolchain "$check/source/"
git rev-parse HEAD > "$check/source/SOURCE_COMMIT"
unset PYTHONPATH LD_LIBRARY_PATH PY
python3 -m venv "$check/venv"
timeout 600 "$check/venv/bin/python" -m pip install -r "$root/requirements-lock.txt"
cd "$check/source"
export PY="$check/venv/bin/python" CUDAARCHS=86
timeout 900 bash apps/build.sh
# GPU tests are intentionally deferred until the stage-4 exclusive window.
printf '%s\n' 'COMPILE_PASS_GPU_TESTS_PENDING' > "$root/runs/overnight_clock/0600_status.txt"

