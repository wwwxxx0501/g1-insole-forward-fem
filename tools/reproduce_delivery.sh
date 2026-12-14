#!/usr/bin/env bash
# Run with the release venv and a read-only copy of the archived runs.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
out="/tmp/tactile_reproduce_$(date +%Y%m%d_%H%M%S)_$$"
case "$#" in
  0) ;;
  2) [[ "$1" == --out-dir && -n "$2" ]] || exit 64; out=$2 ;;
  *) echo 'Usage: tools/reproduce_delivery.sh [--out-dir EMPTY_DIR]' >&2; exit 64 ;;
esac
out=$(realpath -m "$out")
case "$out/" in "$root/"*) echo 'Use an output directory outside the checkout.' >&2; exit 64 ;; esac
mkdir -p "$out"
[[ -z "$(ls -A "$out")" ]] || { echo 'Output directory must be empty.' >&2; exit 64; }
venv="$root/../tactile_delivery_check_20261210/venv/bin/python"
if [[ -z ${PY:-} ]]; then
  if [[ -x "$venv" ]]; then PY=$venv; else PY=$(command -v python3); fi
fi
export PY=$(command -v "$PY")
history=$(realpath "${TACTILE_RUNS_ROOT:-$root/runs}")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONOPTIMIZE PYTEST_ADDOPTS
export PATH="$(dirname "$PY"):$root/toolchain/bin:$PATH"
echo "$out"
cd "$root"
"$PY" -u tools/reproduce_delivery.py "$out" "$history"
