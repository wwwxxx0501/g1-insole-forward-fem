#!/usr/bin/env bash
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
system=$1
run=$2
source "$root/tools/env.sh"
dest="$root/deliverables/phase1a_20261208/$run"
mkdir "$dest"
cd "$WAVE"
gpu_state(){ nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader >>"$dest/gpu_history.csv"; }
python_run(){
 for h in B3 G5; do
  gpu_state; RUN_TAG="_${run}_$1" timeout -k 3 300 "$PY" -u run_frames.py "$h" B >"$dest/py_${h}_$1.log" 2>&1
  cp "run_B_${h}_sp1_${run}_$1.json" "$dest/py_${h}_$1.json"
 done
}
gpu_state
for h in B3 G5; do timeout 120 env LD_LIBRARY_PATH="$root/toolchain/lib:$LD_LIBRARY_PATH" "$root/build/fr3_gate1a" "$root/tests/fixtures/phase1a/fr3_legacy_${h,,}_${system}.json" "$dest/warm_$h.json" timed >"$dest/warm_$h.log";done
for i in 1 2 3;do python_run "$i";done
for i in 1 2 3;do for h in B3 G5;do
 gpu_state
 timeout -k 2 120 env LD_LIBRARY_PATH="$root/toolchain/lib:$LD_LIBRARY_PATH" "$root/build/fr3_gate1a" "$root/tests/fixtures/phase1a/fr3_legacy_${h,,}_${system}.json" "$dest/cpp_${h}_$i.json" timed >"$dest/cpp_${h}_$i.log" 2>&1
done;done
python_run 4
gpu_state
for h in B3 G5; do timeout 120 env LD_LIBRARY_PATH="$root/toolchain/lib:$LD_LIBRARY_PATH" "$root/build/fr3_gate1a" "$root/tests/fixtures/phase1a/fr3_legacy_${h,,}_${system}.json" "$dest/export_$h.json" witness >"$dest/export_$h.log";done

