"""Run the paired full-readout walks after the completed three-mode smoke gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from smoke_matrix import dump

PAIRS = [(1.5, 0.1601), (3.0, 0.1023), (5.0, 0.0576)]


def run(a):
    root = a.out.resolve()
    gate = json.loads((root / "smoke.json").read_text())
    lib = a.base / "plugin/libinsole.so"
    if (
        gate["status"] != "passed"
        or gate["plugin_sha256"] != hashlib.sha256(lib.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "the three modes and held-pose Hall test must pass on this binary"
        )
    result = dict(attempts=[], status="running")
    dump(root / "trials.json", result)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        MKL_THREADING_LAYER="GNU",
    )
    for edge, E in PAIRS:
        mesh = a.mesh / f"refined{edge:g}.npz"
        cfg = json.loads((a.base / "plugin/settings.json").read_text())
        cfg["silicone_E_MPa"] = E
        cfg["mesh"].update(
            silicone_edge_mm=edge,
            film_edge_mm=edge,
            solver="full",
            linear_solver="direct",
        )
        cfg["contact"].update(
            fem_solver="grid_nonlinear", damping_ratio=0.1, fem_timestep_s=0.001
        )
        cfg["hall"]["rate_Hz"] = 50
        work = a.base / "runs" / f"edge{edge:g}"
        work.mkdir(parents=True, exist_ok=True)
        config = work / "fixture.json"
        dump(config, cfg)
        rejected = False
        for mode in ("coupled", "observer"):
            dest = work / f"{mode}_h{edge:g}"
            dest.mkdir(exist_ok=True)
            cmd = [
                sys.executable,
                "-u",
                str(a.walk),
                "--base",
                str(a.base),
                "--volume",
                str(mesh),
                "--config",
                str(config),
                "--policy-dir",
                str(a.policy),
                "--out",
                str(dest),
                "--mode",
                mode,
                "--duration",
                "6",
                "--dt",
                ".001",
                "--rate",
                "50",
                "--audit",
                "--record-replay",
                "--stop-on-failure",
            ]
            if mode == "coupled":
                cmd += ["--trial-seconds", "2"]
            entry = dict(
                mode=mode,
                edge_mm=edge,
                silicone_E_MPa=E,
                mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),
                directory=str(dest.resolve()),
                status="running",
            )
            result["attempts"].append(entry)
            dump(root / "trials.json", result)

            def prioritize_study_child():
                Path("/proc/self/oom_score_adj").write_text("900")

            start = time.monotonic()
            with (dest / "walk.log").open("w") as log:
                p = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    preexec_fn=prioritize_study_child,
                )
                while p.poll() is None:
                    mem = int(
                        Path("/proc/meminfo")
                        .read_text()
                        .split("MemAvailable:")[1]
                        .split()[0]
                    )
                    if mem < 1800 * 1024:
                        p.terminate()
                        p.wait()
                        raise RuntimeError(
                            f"host memory reserve reached in {dest}, {mem} KiB free"
                        )
                    time.sleep(2)
            entry.update(wall_s=time.monotonic() - start, returncode=p.returncode)
            ap = dest / "audit.json"
            if ap.exists():
                entry.update(json.loads(ap.read_text()))
            entry["trial_2s"] = (
                json.loads((dest / "trial.json").read_text())
                if (dest / "trial.json").exists()
                else None
            )
            if p.returncode:
                logtext = (dest / "walk.log").read_text()
                entry.update(status="failed", reason=logtext.strip().splitlines()[-1])
                dump(root / "trials.json", result)
                if mode == "coupled" and (
                    "FEM diagnostic failed" in logtext
                    or "nonconverged foot" in logtext
                    or "stability trial failed" in logtext
                    or "G1 fell" in logtext
                ):
                    rejected = True
                    break
                raise RuntimeError(f"{mode}: {entry['reason']}")
            assert (
                entry["steps"] == 6000
                and entry["min_J"] > 0
                and max(entry["support_failures"] + entry["hall_failures"]) == 0
            )
            if mode == "coupled":
                assert entry["trial_2s"]["status"] == "passed"
            entry["status"] = "passed"
            dump(root / "trials.json", result)
        if not rejected:
            result.update(status="passed", selected_edge_mm=edge, selected_E_MPa=E)
            dump(root / "trials.json", result)
            return
    result.update(status="all_coupled_pairs_failed")
    dump(root / "trials.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "walk", "policy", "out", "mesh"]:
        p.add_argument("--" + k, required=True, type=Path)
    run(p.parse_args())
