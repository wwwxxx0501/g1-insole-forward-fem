#!/usr/bin/env bash
# Run an ABBA comparison against a separately built reference tree.
set -eo pipefail
cd "$(dirname "$0")/.."
here=$PWD
baseline=$(cd "${1:?pass the path of a built baseline checkout}" && pwd)
[[ "$baseline" != "$here" && -s "$baseline/build/libtactile_mujoco.so" ]] || exit 1
source tools/env.sh
if [[ ${2:-} == --fixed ]]; then
    # Hold the diagnostic mode, I/O, pad scheduling and LU pool constant.
    unset TACTILE_SERIAL_PAD_SOLVES TACTILE_PURE_REUSE_STATIONARY
    export TACTILE_AUTOTUNE=0 TACTILE_FACTOR_MIB=256 TACTILE_PAIRED_METRICS=1 TACTILE_STREAM_CHECKPOINT=1
else
    "$PY" apps/autotune.py fr3
fi
batch=$(date +%s%N)
tags=()
for label in fastA oldA oldB fastB; do
    tag="${label}_$batch"
    tags+=("$tag")
    (
        if [[ $label == old* ]]; then cd "$baseline"; fi
        source tools/env.sh
        mkdir -p "$here/runs/$tag"
        /usr/bin/time -f '%e' -o "$here/runs/$tag.sec" "$PY" apps/fr3_grasp.py smoke 1700 \
            --mesh-file tests/assets/stl/cylinder256.stl --mass-kg .05 --mesh-half-mm 5 5 31.25 \
            --output "$here/runs/$tag" >"$here/runs/$tag/run.log" 2>&1
    )
done
"$PY" tools/compare_studio.py "${tags[@]}" | tee "runs/ab_$batch.json"
