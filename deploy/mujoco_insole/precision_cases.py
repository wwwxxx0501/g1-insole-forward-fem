"""Prepare and solve the T1 lateral controls or T2 five-level full-FEM load matrix."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lateral_diagnostic import evaluate as lateral
from mesh_accuracy import CASES, EDGES

ROOT = Path(__file__).resolve().parent


def run(stage, base, bench, lib, previous_E, workers):
    mesh_dir = base / "mesh"
    mesh_dir.mkdir(exist_ok=True, parents=True)
    (base / "output").mkdir(exist_ok=True)

    def cmd(*args):
        subprocess.run(
            [sys.executable, str(ROOT / "precision_fem.py"), *map(str, args)],
            check=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )

    if stage == "T2" and not (base / "output/T1.json").exists():
        raise FileNotFoundError("evaluate the lateral controls before building T2")
    cases = (
        [
            ("plain", 5),
            ("plain", 4),
            ("plain", 3),
            ("flat", 5),
            ("jitter", 5),
            ("rings", 5),
            ("refined", 5),
        ]
        if stage == "T1"
        else [("refined", h) for h in EDGES]
    )
    for variant, h in cases:
        tag = f"{variant}{h}"
        mesh = mesh_dir / (tag + ".npz")
        if not mesh.exists():
            cmd(
                "volume",
                "--variant",
                variant,
                "--edge",
                h,
                "--bench",
                bench,
                "--out",
                mesh,
            )
        for suffix, E in (
            [("_ati", previous_E)]
            if stage == "T1" and variant == "refined"
            else [("", 0.13), ("_ati", previous_E)]
            if stage == "T1"
            else [("", 0.13)]
        ):
            dest = base / "tasks" / (tag + suffix)
            solver = "direct" if stage == "T2" else "auto"
            if not (dest / "mesh.json").exists():
                cmd(
                    "setup",
                    "--volume",
                    mesh,
                    "--out",
                    dest,
                    "--E",
                    E,
                    "--linear-solver",
                    solver,
                )
            info = json.loads((dest / "mesh.json").read_text())
            if info["E_MPa"] != E or info["linear_solver"] != solver:
                raise ValueError(f"incompatible existing fixture {dest}")
            angles = [0, 90, 180, 270] if stage == "T1" and tag == "plain5" else [0]

            def solve(case):
                cmd(
                    "solve",
                    "--lib",
                    lib,
                    "--out",
                    dest,
                    "--bench",
                    bench,
                    "--cases",
                    case,
                    "--yaw",
                    *angles,
                )
                for yaw in angles:
                    if not (dest / f"{case}_yaw{yaw}.npz").is_file():
                        raise RuntimeError(f"unconverged {dest} {case} {yaw}")

            with ThreadPoolExecutor(workers) as pool:
                list(
                    pool.map(solve, CASES if stage == "T2" else map(str, range(1, 12)))
                )
    if stage == "T1":
        result = lateral(base / "tasks", bench, base / "output/T1_forces.npz")
        (base / "output/T1.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["T1", "T2"])
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--lib", type=Path, default=ROOT / "libinsole.so")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--previous-E",
        type=float,
        default=0.05783247924312901,
        help="archived log-law ATI fit used in T1",
    )
    a = p.parse_args()
    run(a.stage, a.base, a.bench, a.lib, a.previous_E, a.workers)
