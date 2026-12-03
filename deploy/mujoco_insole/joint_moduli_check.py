"""Replay each all-data and held-out fitted pair in the native full solver."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from joint_moduli import LAW, OLD_FILM, trial


def parameters(base, design, model):
    if model == "fixed":
        arch = json.loads((base / "output/T3.json").read_text())["laws"][LAW]["meshes"][
            "1.5"
        ]
        return (arch["E_MPa"], OLD_FILM), [
            (s, OLD_FILM) for s in arch["held_out_E_MPa"]
        ]
    pars = lambda v: (v["silicone_MPa"], v["film_MPa"])
    return pars(design["fit"]), list(map(pars, design["folds"]))


def check_folder(study, p):
    return study / "checks" / f"s{p[0]:.9g}_f{p[1]:.9g}"


def check(base, study, library, design, model, workers, threads, sites, phases):
    entire, held = parameters(base, design, model)
    if "all" in phases:
        trial(base, study, *entire, sites, library, workers, threads, "checks")
    if "held" in phases:

        def one(i):
            trial(base, study, *held[i - 1], [i], library, 1, threads, "checks")

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, sites))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "study", "lib"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--design", type=Path)
    p.add_argument("--model", choices=["fixed", "joint"], required=True)
    p.add_argument(
        "--phases", nargs="+", choices=["all", "held"], default=["all", "held"]
    )
    p.add_argument("--sites", nargs="+", type=int, default=list(range(1, 12)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    d = (
        json.loads((a.design or a.study / "design.json").read_text())
        if a.model == "joint"
        else {}
    )
    check(a.base, a.study, a.lib, d, a.model, a.workers, a.threads, a.sites, a.phases)
