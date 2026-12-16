#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source tools/env.sh
# Optional user-local zlib development package on unprivileged servers.
if [[ -f "$PWD/.deps/usr/include/zlib.h" ]]; then
 export CPATH="$PWD/.deps/usr/include${CPATH:+:$CPATH}"
 export CMAKE_PREFIX_PATH="$PWD/.deps/usr${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
fi
mj_root=$("$PY" -c 'import pathlib,mujoco;print(pathlib.Path(mujoco.__file__).parent)')
nvidia_root=$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"]+"/nvidia")')
dss_include=$(find "$nvidia_root" -path '*/include/cudss.h' -print -quit)
dss_lib=$(find "$nvidia_root" -name 'libcudss.so.0' -print -quit)
cupti_include=$(find "$nvidia_root" -path '*/include/cupti.h' -print -quit)
cupti_lib=$(find "$nvidia_root" -name 'libcupti.so.12' -print -quit)
if [[ -n "${TACTILE_CUDA_ROOT:-}" ]]; then
 cupti_include="$TACTILE_CUDA_ROOT/extras/CUPTI/include/cupti.h"
 cupti_lib="$TACTILE_CUDA_ROOT/extras/CUPTI/lib64/libcupti.so.12"
fi
mj_lib=$(find "$mj_root" -maxdepth 1 -name 'libmujoco.so.*' -print -quit)
[[ -n "$dss_include" && -n "$dss_lib" && -n "$mj_lib" && -f "$cupti_include" && -f "$cupti_lib" ]] || { echo "Missing cuDSS, MuJoCo or CUPTI. Check the selected toolkit and Python environment." >&2; exit 1; }
nvcc=$(command -v nvcc || true)
[[ -n "$nvcc" ]] || { echo "CUDA 12.3+ nvcc required (CUDA 12.x)." >&2; exit 1; }
cuda_root=$(cd "$(dirname "$nvcc")/.." && pwd)
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
 -DCMAKE_CUDA_ARCHITECTURES="${CUDAARCHS:-native}" \
 -DTACTILE_BUILD_MUJOCO=ON -DTACTILE_PTXAS_REPORT="${TACTILE_PTXAS_REPORT:-OFF}" \
 -DTACTILE_MJ_INCLUDE="$mj_root/include" -DTACTILE_MJ_LIBRARY="$mj_lib" \
 -DTACTILE_DSS_INCLUDE="$(dirname "$dss_include")" -DTACTILE_DSS_LIBRARY="$dss_lib" \
 -DCUPTI_HEADERS="$(dirname "$cupti_include")" -DCUPTI_LIB="$cupti_lib"
cmake --build build --parallel "${BUILD_JOBS:-6}"
