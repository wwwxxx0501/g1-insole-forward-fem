#!/usr/bin/env bash
# Run the bundled three-body fixtures from a Linux CUDA build.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/env.sh
export PYTHONPATH="$PWD:$PWD/apps:$PYTHONPATH"
export TACTILE_PAIRED_METRICS=1 TACTILE_STREAM_CHECKPOINT=1 TACTILE_POOL_TRIM=0
export TACTILE_FACTOR_MIB=256 TACTILE_AUTOTUNE=0 TACTILE_SERIAL_PAD_SOLVES=0
export TACTILE_MESH_PURE_IPC=1 TACTILE_CAPTURE_SKIN=1 DUAL_PAD=1
unset TACTILE_EXPERIMENTAL_PARALLEL_MESH_MG
out=$(mktemp -d "$TMPDIR/multi-stl.XXXXXXXX")
echo "Output: $out"
files=(examples/multi_stl/{five_holes,fluted_cup,trefoil}.stl)
for fixture in finger grip; do
    "$PY" apps/multi_mesh_demo.py "$fixture" "$out/$fixture" "${files[@]}" \
        --scale .3125 .19047619047619 .30120481927710846
done
"$PY" apps/multi_mesh_demo.py insole "$out/insole" "${files[@]}" --scale 1 1 1 --steps 31
"$PY" apps/verification/multi_mesh_cpu.py "$out"/{finger,grip,insole}
