"""Record CUDA phase times separately from uninstrumented wall-time runs."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("geometry residual tangent analysis factor backsolve witness sources hall transfer "
          "direct_host lagged_host rounds_d rounds_l linear_d linear_l passes_d passes_l "
          "callback ccd ccd_enqueue lagged_sync").split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("steps", type=int, nargs="?", default=230)
    args = parser.parse_args()
    if args.steps <= 10:
        parser.error("Allow more than 10 warm-up steps")
    folder = args.output.resolve()
    os.environ.update(TACTILE_PROFILE_STAGES="1", TACTILE_AUTOTUNE="0", TACTILE_PAIRED_METRICS="1")
    sys.path.insert(0, str(ROOT / "apps"))
    import fr3_grasp

    original = fr3_grasp.NativePair.paired_metrics
    samples = []

    def record(pair):
        result = original(pair)
        data = np.zeros((2, len(STAGES)))
        for side in range(2):
            for name, start in [("native_stage_times", 0), ("native_ccd_time_ms", 19)]:
                fn = getattr(pair.lib, name)
                fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
                if fn(pair.data._address, side, data[side, start:].ctypes.data):
                    raise RuntimeError(name)
        samples.append(data)
        return result

    opts = fr3_grasp.parser().parse_args([
        "smoke", str(args.steps), "--mesh-file", str(ROOT / "tests/assets/stl/cylinder256.stl"),
        "--mass-kg", ".05", "--mesh-half-mm", "5", "5", "31.25", "--output", str(folder)])
    fr3_grasp.NativePair.paired_metrics = record
    try:
        report = fr3_grasp.run(opts, return_result=True)
    finally:
        fr3_grasp.NativePair.paired_metrics = original
    if not report["complete"] or len(samples) != args.steps:
        raise RuntimeError("Profile did not cover all steps")
    np.save(folder / "times.npy", samples)
    cost = dict(zip(STAGES, np.mean(samples[10:], axis=(0, 1)).tolist()))
    (folder / "mean_per_pad.json").write_text(json.dumps(cost, indent=2, allow_nan=False))
    print(json.dumps(cost, indent=2))


if __name__ == "__main__":
    main()
