"""Relaxed lower bound for a fixed layout of monotone, local normal springs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def feasibility(proxy, directories, precision):
    points = np.asarray(json.loads(proxy.read_text())["points"])[:, :4]
    cases = []
    for directory in directories:
        for path in sorted(directory.glob("group_*.npz")):
            with np.load(path) as d:
                diag = d["diagnostics"]
                if (diag[:, 4] != 0).any() or diag[:, 2].min() <= 0:
                    raise ValueError(f"Unconverged FEM case in {path}")
                for k in range(len(d["depths"])):
                    R = d["R"][k]
                    x = points[:, :3] @ R.T + d["translation_mm"][k]
                    radius = float(d["sphere_mm"])
                    if radius:
                        length = np.linalg.norm(x, axis=1)
                        delta = np.maximum(0, radius - length)
                        normals = (x / length[:, None]) @ R
                    else:
                        delta = np.maximum(0, -x[:, 2])
                        normals = np.tile(R[2], (len(x), 1))
                    if precision is not None:
                        delta = np.round(delta, precision)
                    f = normals * points[:, 3, None]
                    W = np.c_[f, np.cross(points[:, :3], f) * 0.001].T
                    cases.append(
                        (
                            delta,
                            W,
                            d["wrench"][k],
                            str(d["kind"]),
                        )
                    )
    depths = np.asarray([c[0] for c in cases])
    # The unknown pressure at each observed positive penetration is free,
    # subject only to nonnegativity and monotonicity at that same region.
    levels = [np.unique(col[col > 0]) for col in depths.T]
    starts = np.r_[0, np.cumsum([len(v) for v in levels])]
    size = starts[-1]
    row_ids = []
    column_ids = []
    coefficients = []
    rhs = []

    def row(cols, coeff, upper):
        row_ids.extend([len(rhs)] * len(cols))
        column_ids.extend(cols)
        coefficients.extend(coeff)
        rhs.append(upper)

    for i, lev in enumerate(levels):
        for k in range(len(lev) - 1):
            j = int(starts[i] + k)
            row([j, j + 1], [1.0, -1.0], 0.0)
    for delta, W, ref, kind in cases:
        active = np.flatnonzero(delta > 0)
        cols = [starts[i] + np.searchsorted(levels[i], delta[i]) for i in active]
        for axis in [2] if kind == "uniform" else [2, 3, 4]:
            bound = (
                (0.02 if kind == "uniform" else 0.05 if kind == "point" else 0.03)
                if axis == 2
                else (0.15 if kind == "point" else 0.1)
            )
            denom = abs(ref[axis])
            weights = (W[axis, active] / denom).tolist()
            for sign in (1, -1):
                row(
                    [*cols, size],
                    [*[sign * w for w in weights], -bound],
                    sign * ref[axis] / denom,
                )
    mat = coo_matrix(
        (coefficients, (row_ids, column_ids)), shape=(len(rhs), size + 1)
    ).tocsr()
    sol = linprog(
        np.r_[np.zeros(size), 1.0], A_ub=mat, b_ub=rhs, bounds=(0, None), method="highs"
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return dict(
        layout_points=len(points),
        cases=len(cases),
        independent_pressure_values=int(size),
        depth_rounding_mm_decimals=precision,
        minimum_tolerance_multiplier=float(sol.fun),
        primal_constraint_violation=float(max(0, (mat @ sol.x - rhs).max())),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--proxy", type=Path, required=True)
    arg.add_argument("--design", type=Path, nargs="+", required=True)
    arg.add_argument("--out", type=Path, required=True)
    v = arg.parse_args()

    out = dict(
        proxy_sha256=sha256(v.proxy.read_bytes()).hexdigest(),
        test="force/moment only; per-region pressures arbitrary at each observed depth under monotonicity",
        results=[feasibility(v.proxy, v.design, r) for r in (None, 9)],
    )
    v.out.write_text(json.dumps(out, indent=2) + "\n")
    print(out)
