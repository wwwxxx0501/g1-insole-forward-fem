#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source tools/env.sh
mj_root=$("$PY" -c 'import pathlib,mujoco;print(pathlib.Path(mujoco.__file__).parent)')
nvidia_root=$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"]+"/nvidia")')
dss_include=$(find "$nvidia_root" -path '*/include/cudss.h' -print -quit)
dss_lib=$(find "$nvidia_root" -name 'libcudss.so.0' -print -quit)
cupti_include=$(find "$nvidia_root" -path '*/include/cupti.h' -print -quit)
cupti_lib=$(find "$nvidia_root" -name 'libcupti.so.12' -print -quit)
mj_lib=$(find "$mj_root" -maxdepth 1 -name 'libmujoco.so.*' -print -quit)
[[ -n "$dss_include" && -n "$dss_lib" && -n "$mj_lib" && -n "$cupti_lib" ]] || { echo "Missing native dependencies: pip install -r requirements.txt" >&2; exit 1; }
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
