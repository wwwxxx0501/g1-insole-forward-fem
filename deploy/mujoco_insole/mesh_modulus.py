"""Fit the archived 352 force records separately on each converged full-FEM material grid."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from bench_compare import modulus_fit
from mesh_accuracy import EDGES, order_from_three

LAWS = ("log_neo_hookean", "stable_neo_hookean")


def curve(folder, depths):
    out = []
    min_j, max_residual = 1.0, 0.0
    library_counts = Counter()
    for site in range(1, 12):
        with np.load(folder / f"{site}_yaw0.npz") as a:
            np.testing.assert_allclose(a["depths"], depths, rtol=0, atol=1e-9)
            diag = a["diagnostics"]
            assert diag.shape == (len(depths), 6) and np.isfinite(diag).all()
            assert diag[:, 2].min() > 0 and not np.any(diag[:, 4])
            assert diag[:, 0].max() <= 1.00001e-5
            min_j = min(min_j, float(diag[:, 2].min()))
            max_residual = max(max_residual, float(diag[:, 0].max()))
            assert np.isfinite(a["wrench"]).all() and np.all(a["solverinfo"][:, 1] == 1)
            out.append(a["wrench"][:, :3])
            library_counts[
                str(a["library_sha256"])
                if "library_sha256" in a
                else "predates_per_file_hash"
            ] += len(depths)
    return np.array(out), min_j, max_residual, library_counts


def fit_mesh(folders, measured, depths):
    records = []
    for folder in folders:
        cfg = json.loads((folder / "mesh.json").read_text())
        records.append((cfg["E_MPa"], *curve(folder, depths)))
    records.sort(key=lambda v: v[0])
    grid = np.asarray([r[0] for r in records])
    force = np.stack([r[1] for r in records])
    if len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("at least two distinct FEM moduli required")
    sites = np.arange(11)
    E, fit = modulus_fit(grid, force, measured, sites)
    pred = []
    leave = []
    for site in sites:
        e, p = modulus_fit(grid, force, measured, sites != site)
        leave.append(e)
        pred.append(p[site])
    err = np.array(pred)[:, :, 2] - measured[:, :, 2]
    libraries = Counter()
    for record in records:
        libraries.update(record[4])
    controls = []
    for j in range(1, len(grid) - 1):
        frac = (grid[j] - grid[j - 1]) / (grid[j + 1] - grid[j - 1])
        interpolated = (1 - frac) * force[j - 1, :, :, 2] + frac * force[j + 1, :, :, 2]
        diff = interpolated - force[j, :, :, 2]
        controls.append(
            dict(
                interior_E_MPa=grid[j],
                Fz_RMSE_N=float(np.sqrt(np.mean(diff**2))),
                Fz_max_error_N=float(abs(diff).max()),
            )
        )
    return dict(
        E_MPa=E,
        full_FEM_frames=len(records) * len(sites) * len(depths),
        min_J=min(r[2] for r in records),
        max_residual_N=max(r[3] for r in records),
        failed_frames=0,
        native_library_frames=dict(libraries),
        modulus_interpolation_checks=controls,
        E_grid_MPa=grid.tolist(),
        at_boundary=bool(
            np.isclose(E, grid[0], rtol=1e-7, atol=1e-12)
            or np.isclose(E, grid[-1], rtol=1e-7, atol=1e-12)
        ),
        held_out_E_MPa=leave,
        held_out_Fz_RMSE_N=float(np.sqrt(np.mean(err**2))),
        held_out_site_RMSE_N=np.sqrt(np.mean(err**2, axis=1)).tolist(),
        in_sample_Fz_RMSE_N=float(
            np.mean((fit[:, :, 2] - measured[:, :, 2]) ** 2) ** 0.5
        ),
        predicted_held_out_Fz_N=np.asarray(pred)[:, :, 2].tolist(),
    )


def evaluate(base, bench, output=None):
    rows = list(csv.DictReader(bench.open()))
    depths = np.unique([float(r["target_mm"]) for r in rows])
    forces = np.full((11, len(depths), 3), np.nan)
    for r in rows:
        forces[
            int(r["point"]) - 1,
            np.where(np.isclose(depths, float(r["target_mm"])))[0][0],
        ] = [float(r["local_f" + a + "_n"]) for a in "xyz"]
    assert len(depths) == 32 and np.isfinite(forces).all()
    two = json.loads(((output or base / "output") / "T2.json").read_text())
    result = {}
    missing = []
    for law in LAWS:
        by = {}
        for h in EDGES:
            folders = []
            for f in sorted((base / "moduli").glob(f"{law}_h{h}_E*")):
                if not (f / "mesh.json").is_file() or not all(
                    (f / f"{k}_yaw0.npz").is_file() for k in range(1, 12)
                ):
                    continue
                info = json.loads((f / "mesh.json").read_text())
                numerical_mesh = json.loads((f / "metadata.json").read_text())[
                    "mesh_sha256"
                ]
                reference_mesh = json.loads(
                    (base / "tasks" / f"refined{h}" / "metadata.json").read_text()
                )["mesh_sha256"]
                if numerical_mesh != reference_mesh:
                    raise ValueError(f"different T2 and T3 volume meshes at {h} mm")
                if (
                    info["material"]["h_silicone_mm"] != h
                    or info["law"] != law
                    or info["linear_solver"] != "direct"
                ):
                    raise ValueError("material grid mismatch")
                folders.append(f)
            if len(folders) < 2:
                missing.append(
                    f"{law} h={h}: 11 points × 32 depths for distinct full-FEM E values"
                )
                continue
            by[str(h)] = fit_mesh(folders, forces, depths)
            if not by[str(h)]["modulus_interpolation_checks"]:
                missing.append(
                    f"{law} h={h}: independent interior E curve for checking interpolation"
                )
        changes = [
            dict(
                edges_mm=[a, b],
                relative=abs(by[str(a)]["E_MPa"] / by[str(b)]["E_MPa"] - 1),
            )
            for a, b in zip(EDGES, EDGES[1:])
            if str(a) in by and str(b) in by
        ]
        envelope = None
        interval = None
        p = ext = None
        note = "Insufficient fine levels for extrapolation."
        if all(str(h) in by for h in EDGES[-3:]):
            y = np.array([by[str(h)]["E_MPa"] for h in EDGES[-3:]])
            # Sensitivity interval under three explicitly assumed orders, not a confidence interval.
            candidates = []
            for assumed in (0.5, 1.0, 2.0):
                X = np.c_[np.ones(3), np.asarray(EDGES[-3:]) ** assumed]
                coef = np.linalg.lstsq(X, y, rcond=None)[0]
                resid = max(abs(X @ coef - y))
                candidates.extend([coef[0] - resid, coef[0] + resid])
            envelope = [float(min(candidates)), float(max(candidates))]
            p = order_from_three(EDGES[-3:], y)
            if p:
                ext = float(
                    y[-1] + (y[-1] - y[-2]) / ((EDGES[-2] / EDGES[-1]) ** p - 1)
                )
                interval = [min(ext, y[-1]), max(ext, y[-1])]
                note = "Conditional Richardson interval from the last three levels; holds only if the fitted order persists."
            else:
                note = "Observed sequence does not identify a positive asymptotic order. A bounded continuum interval cannot be inferred."
        result[law] = dict(
            meshes=by,
            relative_changes=changes,
            apparent_order_last_three=p,
            conditional_limit_E_MPa=ext,
            continuum_conditional_interval_MPa=interval,
            assumed_orders_extrapolation_envelope_MPa=envelope,
            extrapolation_note=note,
        )
    supported = not missing and all(
        not any(v["at_boundary"] for v in r["meshes"].values())
        and r["relative_changes"][-1]["relative"] < 0.05
        for r in result.values()
    )
    freeze = two["frozen_edge_mm"] if supported else None
    return dict(
        status="unverified" if missing else "passed" if supported else "failed",
        missing=missing,
        laws=result,
        frozen_edge_mm=freeze,
        mechanical_freeze=freeze is not None,
        depths_mm=depths.tolist(),
        interpretation="E transferable on the last two meshes"
        if supported
        else "No demonstrated cross-mesh transfer of E.",
        physical_prior="Poisson ratio and film modulus remain fixed; E is conditional on the mesh, constitutive law and pressure fixture.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    a = p.parse_args()
    r = evaluate(a.base, a.bench)
    (a.base / "output/T3.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
    print(r["status"], r["frozen_edge_mm"])
