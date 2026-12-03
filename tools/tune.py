"""Compare CPU launch/BLAS threading on the selected GPU, with a regression gate per setting."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

from run import PRESETS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=PRESETS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ROOT / "assets")
    parser.add_argument("--steps", type=int, default=121)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--omp", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--blas", nargs="+", type=int, default=[1])
    args = parser.parse_args()
    if args.steps < 21 or min(args.repeats, *args.omp, *args.blas) < 1:
        parser.error("At least 21 steps and positive thread/repeat counts required")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for omp in dict.fromkeys(args.omp):
        for blas in dict.fromkeys(args.blas):
            base = args.out / f"omp{omp}-blas{blas}"
            call = [sys.executable, str(ROOT / "tools/run.py"), args.variant, "--assets", str(args.assets),
                    "--omp-threads", str(omp), "--blas-threads", str(blas)]
            subprocess.run(call + ["--steps", "21", "--out", str(base / "gate")], check=True)
            subprocess.run([sys.executable, str(ROOT / "tools/check.py"), str(base / "gate")], check=True)
            rates = []
            step_p95 = []
            for i in range(args.repeats):
                dest = base / f"repeat-{i+1}"
                subprocess.run(call + ["--steps", str(args.steps), "--out", str(dest)], check=True)
                info = json.loads((dest / "run.json").read_text())
                rates.append(info["loop_steps_per_s"])
                with (dest / "per_step.csv").open() as f:
                    step_p95.append(float(np.percentile([1000 * float(r["step_wall_s"]) for r in csv.DictReader(f)], 95)))
            results.append(dict(omp_threads=omp, blas_threads=blas, loop_steps_per_s=rates,
                                median_steps_per_s=statistics.median(rates), mj_step_p95_ms=step_p95))
            print(json.dumps(results[-1]), flush=True)
            (args.out / "summary.json").write_text(json.dumps(sorted(results, key=lambda r: -r["median_steps_per_s"]), indent=2))


if __name__ == "__main__":
    main()
