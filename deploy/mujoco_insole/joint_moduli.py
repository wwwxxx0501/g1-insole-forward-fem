"""Full-FEM material trials paired to the finest log-law T3 indentation fixture."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LAW = "log_neo_hookean"
EDGE = 1.5
OLD_FILM = 0.330


@contextmanager
def study_slot(study):
    """Bound resident full-mesh workers across all sweeps of this study."""
    while True:
        for i in range(3):
            lock = (study / f".worker-{i}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            mem = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
            if int(mem) >= 4 * 1024**2:
                try:
                    yield
                finally:
                    lock.close()
                return
            lock.close()
            break
        time.sleep(3)


def material(folder):
    config = json.loads((folder / "settings.json").read_text())
    return np.array([config["silicone_E_MPa"], config["layers"][0]["E_MPa"]])


def same_fixture(folder, reference):
    a, b = [json.loads((d / "settings.json").read_text()) for d in (folder, reference)]
    for cfg in (a, b):
        cfg.pop("silicone_E_MPa")
        cfg["layers"][0].pop("E_MPa")
    if a != b or a["constitutive"] != LAW or a["poisson"] != 0.49:
        raise ValueError(f"material controls differ from T3 in {folder}")
    for key in ("mesh_sha256", "sizes", "thickness_mm"):
        v, w = [
            json.loads((d / "metadata.json").read_text())[key]
            for d in (folder, reference)
        ]
        if v != w:
            raise ValueError(f"{key} differs from T3")


def trial(base, study, es, ef, sites, library, workers, threads, series="trials"):
    archive = sorted((base / "moduli").glob("log_neo_hookean_h1.5_E*"))
    assert len(archive) == 3 and all(material(p)[1] == OLD_FILM for p in archive)
    folder = study / series / f"s{es:.9g}_f{ef:.9g}"
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder / "mesh.json").exists():
        from precision_fem import setup

        setup(base / "mesh/refined1.5.npz", folder, es, LAW, "direct", ef)
    same_fixture(folder, archive[0])
    np.testing.assert_allclose(material(folder), [es, ef], rtol=5e-9)
    candidates = [
        p
        for p in [
            *archive,
            *sorted((study / "trials").glob("s*_f*")),
            *sorted((study / "checks").glob("s*_f*")),
        ]
        if p != folder
        and (p / "settings.json").is_file()
        and (p / "mesh.json").is_file()
    ]
    candidates.sort(key=lambda p: np.linalg.norm(np.log(material(p) / [es, ef])))
    bench = (
        base / "data/experiments/forefoot_deep_20261129_complete_mhew8vor/summary.csv"
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        MKL_THREADING_LAYER="GNU",
        INSOLE_STUDY_WORKER="1",
    )

    def solve(site):
        target = folder / f"{site}_yaw0.npz"
        if not target.exists():
            available = [p for p in candidates if (p / f"{site}_seeds.npy").is_file()]
            if ef == OLD_FILM:
                axis = "silicone"
                seeds = [p for p in available if material(p)[1] == OLD_FILM][:2]
            else:
                axis = "log-ratio"
                # Interpolate warm displacements along the layer stiffness ratio.
                # The previous equilibrium residual is never used for acceptance.
                ratios = {p: np.log(material(p)[1] / material(p)[0]) for p in available}
                target_ratio = np.log(ef / es)
                seeds = sorted(available, key=lambda p: abs(ratios[p] - target_ratio))[
                    :2
                ]
                below = [p for p in available if ratios[p] <= target_ratio]
                above = [p for p in available if ratios[p] > target_ratio]
                if below and above:
                    seeds = [max(below, key=ratios.get), min(above, key=ratios.get)]
            args = [
                sys.executable,
                str(ROOT / "precision_fem.py"),
                "solve",
                "--lib",
                str(library),
                "--out",
                str(folder),
                "--depths",
                "all",
                "--force-only",
                "--predictor",
                "--cache-seeds",
                "--seed-coordinate",
                axis,
                "--seed-folders",
                *map(str, seeds),
                "--bench",
                str(bench),
                "--cases",
                str(site),
            ]
            with study_slot(study), (folder / f"{site}.log").open("a") as log:
                subprocess.run(
                    args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT
                )
        if not target.exists():
            raise RuntimeError(f"missing converged solution in {folder}, site {site}")
        with np.load(target) as t:
            d = t["diagnostics"]
            assert d.shape == (32, 6) and np.isfinite(d).all() and not np.any(d[:, 4])
            assert d[:, 2].min() > 0 and d[:, 0].max() <= 1.00001e-5
            assert np.all(t["solverinfo"] == [178098, 1])
            print(folder.name, site, round(float(t["wrench"][-1, 2]), 5), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(solve, sites))
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument(
        "--pair",
        nargs=2,
        type=float,
        action="append",
        required=True,
        metavar=("SILICONE", "FILM"),
    )
    p.add_argument("--sites", type=int, nargs="+", default=list(range(1, 12)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--series", choices=["trials", "checks"], default="trials")
    a = p.parse_args()
    for es, ef in a.pair:
        trial(a.base, a.study, es, ef, a.sites, a.lib, a.workers, a.threads, a.series)
