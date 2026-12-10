#!/usr/bin/env bash
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ -z "${PY:-}" ]]; then
  if [[ -x "$root/.venv/bin/python" ]]; then PY="$root/.venv/bin/python"; else PY=$(command -v python3); fi
fi
export PY PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUPY_CACHE_DIR="$root/cache/cupy" CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/cache/tmp"
export PYTHONPATH="$root/adapters/python:$root/apps/verification:$root/apps/controllers"
tactile_libs=$("$PY" - <<'PY'
from pathlib import Path
import sysconfig,importlib.util
site=Path(sysconfig.get_paths()['purelib'])
paths=list((site/'nvidia').glob('*/lib'))
spec=importlib.util.find_spec('mujoco')
if spec and spec.origin: paths.append(Path(spec.origin).parent)
print(':'.join(map(str,paths)))
PY
)
export LD_LIBRARY_PATH="$root/build:$tactile_libs:${LD_LIBRARY_PATH:-}"
if [[ -x "$root/toolchain/bin/nvcc" ]]; then
 export CUDA_PATH="$root/toolchain"
 export PATH="$root/toolchain/bin:$PATH"
fi
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
