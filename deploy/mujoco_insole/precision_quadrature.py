"""Integrate each static load at each quadrature order, then write the T2 gate."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from fit_proxy import save_case
from mesh_accuracy import CASES, EDGES, evaluate
from precision_field import FilmField


def integrate(base, lib, wait):
    while True:
        missing = 0
        for h in EDGES:
            folder = base / "tasks" / f"refined{h}"
            dest = base / "fields" / folder.name
            dest.mkdir(parents=True, exist_ok=True)
            for q in [4, 1, 2, 6]:
                engine = None
                for case in CASES:
                    path = dest / f"{case}_q{q}.npz"
                    if path.exists():
                        continue
                    source = folder / f"{case}_yaw0.npz"
                    if not source.exists():
                        missing += 1
                        continue
                    if engine is None:
                        engine = FilmField(folder, q, lib)
                    with np.load(source) as src:
                        diag = src["diagnostics"]
                        if (
                            not np.isfinite(diag).all()
                            or (diag[:, 4] != 0).any()
                            or diag[:, 2].min() <= 0
                        ):
                            raise ValueError(f"Unconverged FEM in {source}")
                        save_case(
                            path,
                            hall_uT=[engine.delta(u) for u in src["film_u"]],
                            wrench=src["wrench"],
                            depths=src["depths"],
                            solverinfo=src["solverinfo"],
                        )
        result = evaluate(base)
        target = base / "output/T2.json"
        tmp = target.with_suffix(".new")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(target)
        print(
            result["status"],
            len(result["quantities"]),
            len(result["quadrature"]),
            missing,
            flush=True,
        )
        if not wait or result["checks"]["complete"]:
            return
        time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument(
        "--lib", type=Path, help="optional CUDA double-precision volume integrator"
    )
    p.add_argument(
        "--wait",
        action="store_true",
        help="process each completed mechanics case until the matrix is complete",
    )
    a = p.parse_args()
    integrate(a.base, a.lib, a.wait)
