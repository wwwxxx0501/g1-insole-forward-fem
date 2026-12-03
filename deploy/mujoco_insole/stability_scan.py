"""Run independent G1 walks. --screen rejects a candidate at its first failed frame."""

import argparse
import csv
import json
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import subprocess
import sys


def scan(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest_file = out / "scan_manifest.json"
    base = args.base.resolve()
    plugin = base if (base / "libinsole.so").is_file() else base / "plugin"
    inputs = [
        plugin / "libinsole.so",
        plugin / "settings.json",
        args.policy / "policy.onnx",
        args.policy / "deploy.yaml",
        args.walk,
    ]
    manifest = dict(
        solver=args.solver,
        screen=args.screen,
        support_only=args.support_only,
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    )
    if args.resume:
        if (
            not manifest_file.exists()
            or json.loads(manifest_file.read_text()) != manifest
        ):
            raise ValueError(
                "resume requires the identical recorded build, settings, policy and walk driver"
            )
    elif any(out.iterdir()):
        raise ValueError("choose an empty scan directory or use --resume")
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")

    def run(case):
        dt, zeta = case
        tag = f"dt{dt:g}_z{zeta:g}"
        work = out / tag
        work.mkdir(exist_ok=args.resume)
        cmd = [
            sys.executable,
            str(args.walk.resolve()),
            "--base",
            str(args.base.resolve()),
            "--policy-dir",
            str(args.policy.resolve()),
            "--mode",
            "coupled",
            "--solver",
            args.solver,
            "--out",
            str(work),
            "--dt",
            str(dt / 1000),
            "--zeta",
            str(zeta),
            "--duration",
            "6",
        ]
        if args.screen:
            cmd.append("--stop-on-failure")
        if args.support_only:
            cmd.append("--support-only")
        if args.resume and (work / "completed_case.json").is_file():
            return json.loads((work / "completed_case.json").read_text())
        with (work / "log.txt").open("w") as f:
            rc = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            ).returncode
        data = (
            json.loads((work / "stability.json").read_text())
            if (work / "stability.json").exists()
            else {}
        )
        complete = rc == 0 and data.get("time_s", 0) >= 6.0
        failed = sum(data["failed_foot_frames"]) if data else None
        row = dict(
            dt_ms=dt,
            zeta=zeta,
            solver=args.solver,
            reached_s=data.get("time_s"),
            first_failed_s=data.get("first_failed_frame_s"),
            observed_failed_foot_frames=failed,
            full_run_failed_foot_frames=failed if complete else None,
            median_observed_step_ms=data.get("median_step_ms"),
            min_J=data.get("min_J"),
            six_seconds=complete,
            stable=complete and failed == 0 and data.get("min_J", 0) > 0,
            exit_code=rc,
        )
        if complete:
            tmp = work / "completed_case.tmp"
            tmp.write_text(json.dumps(row) + "\n")
            tmp.replace(work / "completed_case.json")
        return row

    with (
        ThreadPoolExecutor(args.jobs) as pool,
        (out / "stability.csv").open("w", newline="") as f,
    ):
        writer = None
        jobs = [
            pool.submit(run, point)
            for point in product((1.0, 0.5, 0.25), (0.3, 0.1, 0.5, 0.7, 0.9))
        ]
        for job in as_completed(jobs):
            row = job.result()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("walk", "base", "policy", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed cases only for a matching build",
    )
    p.add_argument("--screen", action="store_true")
    p.add_argument(
        "--support-only",
        action="store_true",
        help="time coupled support separately from the sampled Hall FEM",
    )
    p.add_argument(
        "--solver", choices=["full", "grid_nonlinear"], default="grid_nonlinear"
    )
    scan(p.parse_args())
