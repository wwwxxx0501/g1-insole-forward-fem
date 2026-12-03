"""Run independent full-FEM force curves on the T2 meshes and fit all measured depths."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mesh_accuracy import EDGES
from mesh_modulus import LAWS, evaluate

ROOT = Path(__file__).resolve().parent


def bracket(rows, targets, h, law):
    # T2 nominal curves locate the force scale. These two E values are only
    # trial inputs. Actual Fz at every site and every measured depth is solved.
    observed, simulated = [], []
    for v in rows:
        if v["edge_mm"] == h and v["case"].isdigit():
            key = (int(v["case"]), v["depth_mm"])
            observed.append(targets[key])
            simulated.append(v["Fz_N"])
    f = np.asarray(simulated)
    center = 0.13 * f.dot(observed) / f.dot(f)
    if law == "stable_neo_hookean":
        center *= 1.15
    return [round(center * k, 6) for k in (0.65, 1.35)]


def sweep(base, bench, lib, workers, site_threads):
    t2 = json.loads((base / "output/T2.json").read_text())
    if not t2["checks"]["complete"]:
        raise RuntimeError("complete all T2 loads and integration orders first")
    with bench.open() as stream:
        targets = {
            (int(v["point"]), float(v["target_mm"])): float(v["local_fz_n"])
            for v in csv.DictReader(stream)
        }
    logs = base / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": str(site_threads),
        "OMP_NUM_THREADS": str(site_threads),
    }

    def run(args, log, threads=1):
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "precision_fem.py"), *map(str, args)],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **env,
                "MKL_NUM_THREADS": str(threads),
                "OMP_NUM_THREADS": str(threads),
            },
        )

    def solve_site(folder, site, h, law):
        seeds = [
            other
            for other in folder.parent.glob(f"{law}_h{h}_E*")
            if other != folder
            and (other / f"{site}_yaw0.npz").exists()
            and (other / f"{site}_seeds.npy").exists()
        ]
        seed_args = ["--seed-folders", *seeds] if seeds else []
        threads = site_threads if h <= 2 else 1
        with (logs / f"{folder.name}_{site}.log").open("a") as log:
            run(
                [
                    "solve",
                    "--force-only",
                    "--predictor",
                    "--cache-seeds",
                    *seed_args,
                    "--depths",
                    "all",
                    "--lib",
                    lib,
                    "--out",
                    folder,
                    "--bench",
                    bench,
                    "--cases",
                    site,
                ],
                log,
                threads,
            )
        if not (folder / f"{site}_yaw0.npz").is_file():
            raise RuntimeError(
                f"unconverged FEM: {folder} site {site}; see saved diagnostics"
            )

    def modulus(h, law, e, pool):
        folder = base / "moduli" / f"{law}_h{h}_E{e:.8g}"
        folder.mkdir(exist_ok=True, parents=True)
        if not (folder / "mesh.json").exists():
            with (logs / f"{folder.name}_setup.log").open("a") as log:
                run(
                    [
                        "setup",
                        "--volume",
                        base / "mesh" / f"refined{h}.npz",
                        "--out",
                        folder,
                        "--law",
                        law,
                        "--E",
                        e,
                        "--linear-solver",
                        "direct",
                    ],
                    log,
                )
        return [
            pool.submit(solve_site, folder, i, h, law)
            for i in range(1, 12)
            if not (folder / f"{i}_yaw0.npz").exists()
        ]

    def checkpoint():
        result = evaluate(base, bench)
        target = base / "output/T3.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(target)
        return result

    for h in EDGES:
        # The finest mesh uses 1.4–1.9 GiB per concurrent sparse factor on this host.
        lanes = min(workers, 3 if h <= 1.5 else 5 if h <= 2 else workers)
        with ThreadPoolExecutor(lanes) as pool:
            jobs = []
            for law in LAWS:
                for e in bracket(t2["quantities"], targets, h, law):
                    jobs.extend(modulus(h, law, e, pool))
            for j in jobs:
                j.result()
            result = checkpoint()
            for law in LAWS:
                # Resolve the bracket if the fitted value sits on the boundary.
                for _ in range(4):
                    v = result["laws"][law]["meshes"][str(h)]
                    if not v["at_boundary"]:
                        break
                    e = v["E_MPa"] * (0.6 if v["E_MPa"] == v["E_grid_MPa"][0] else 1.5)
                    for j in modulus(h, law, e, pool):
                        j.result()
                    result = checkpoint()
                v = result["laws"][law]["meshes"][str(h)]
                # Include an independently calculated curve near the interpolated optimum.
                if (
                    len(v["E_grid_MPa"]) < 3
                    or min(abs(np.array(v["E_grid_MPa"]) - v["E_MPa"]))
                    > 0.015 * v["E_MPa"]
                ):
                    for j in modulus(h, law, round(v["E_MPa"], 7), pool):
                        j.result()
                    result = checkpoint()
                print(
                    h, law, result["laws"][law]["meshes"][str(h)]["E_MPa"], flush=True
                )
    return checkpoint()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "bench", "lib"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--site-threads", type=int, default=1)
    p.add_argument("--wait-for-t2", action="store_true")
    a = p.parse_args()
    if a.workers < 1 or a.site_threads < 1:
        p.error("positive worker and thread counts required")
    if a.wait_for_t2:
        while True:
            q = a.base / "output/T2.json"
            if q.is_file() and json.loads(q.read_text())["checks"]["complete"]:
                break
            time.sleep(25)
    sweep(a.base, a.bench, a.lib, a.workers, a.site_threads)
