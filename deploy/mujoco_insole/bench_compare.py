"""Compare full-FEM ball indentation with the measured ATI force at each site and depth."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def modulus_fit(grid, simulations, measured, subset):
    """Least squares on each interval of the simulated E grid, then select the best interval."""
    fits = []
    for i, (lo, hi) in enumerate(zip(grid, grid[1:])):
        base = simulations[i, subset, :, 2]
        direction = simulations[i + 1, subset, :, 2] - base
        t = float(
            np.clip(
                np.sum(direction * (measured[subset, :, 2] - base))
                / np.sum(direction**2),
                0,
                1,
            )
        )
        residual = base + t * direction - measured[subset, :, 2]
        fits.append((np.mean(residual**2), lo + t * (hi - lo), i, t))
    _, e, i, t = min(fits)
    return float(e), simulations[i] + t * (simulations[i + 1] - simulations[i])


def repetition_bounds(source, design, sites, recorded, orientation=None):
    """Compare 3 mm predictions with the measured range of independent loadings."""
    with source.open() as f:
        repeats = list(csv.DictReader(f))
    with design.open() as f:
        cases = {
            int(r["site"]): r
            for r in csv.DictReader(f)
            if r["kind"] == "point" and float(r["depth"]) == 3.0
        }
    rotation = np.eye(3)
    axes = [2] if orientation is None else [0, 1, 2]
    if orientation is not None:
        rotation = np.asarray(json.loads(orientation.read_text()), float)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-10, rtol=0)
    results = []
    for i, site in enumerate(sites):
        trials = {"primary": recorded[i]}
        for r in repeats:
            if int(r["point"]) != site or float(r["depth_mm"]) != 3:
                continue
            key = r["trial_id"].strip()
            if not key:
                raise ValueError(
                    "repeat measurements require an acquisition identifier"
                )
            v = np.array([float(r["f" + a + "_N"]) for a in "xyz"])
            if not np.isfinite(v).all():
                raise ValueError("nonfinite ATI force")
            if key in trials:
                np.testing.assert_array_equal(trials[key], v)
            else:
                trials[key] = v
        values = np.asarray(list(trials.values()))
        low, high = values.min(0), values.max(0)
        row = dict(
            point=site,
            count=len(values),
            min_ATI_N=low.tolist(),
            max_ATI_N=high.tolist(),
        )
        for mode in ("full", "proxy"):
            v = rotation @ np.array(
                [float(cases[site]["F" + a + "_" + mode]) for a in "xyz"]
            )
            row[mode + "_inside"] = bool(
                np.all((low[axes] <= v[axes]) & (v[axes] <= high[axes]))
            )
        results.append(row)
    complete = all(r["count"] >= 2 for r in results)
    inside = all(r["full_inside"] and r["proxy_inside"] for r in results)
    status = (
        "unverified"
        if not complete
        else "failed"
        if not inside
        else "passed"
        if orientation
        else "unverified"
    )
    return dict(
        repeatability_gate=status,
        repeatability_rows=results,
        independent_3mm_records_per_site=[r["count"] for r in results],
        transverse_frame_alignment="verified" if orientation else "unverified",
        reason="Measured within-site force range at 3 mm; axes scored: "
        + "".join("xyz"[i] for i in axes),
    )


def compare(
    bench,
    folders,
    inventory,
    output,
    confirms=None,
    repeats=None,
    proxy_errors=None,
    orientation=None,
):
    output.mkdir(parents=True, exist_ok=True)
    with bench.open() as f:
        trial = list(csv.DictReader(f))
    sites = sorted({int(r["point"]) for r in trial})
    depths = sorted({float(r["target_mm"]) for r in trial})
    if len(sites) != 11 or len(depths) != 32 or len(trial) != 352:
        raise ValueError("Expected the 11-site, 32-depth forefoot trial")
    measured = np.full((len(sites), len(depths), 3), np.nan)
    for r in trial:
        measured[sites.index(int(r["point"])), depths.index(float(r["target_mm"]))] = [
            float(r["local_f" + axis + "_n"]) for axis in "xyz"
        ]
    if not np.isfinite(measured).all():
        raise ValueError("Missing force in measured trial")
    laws = {}
    for folder in folders:
        cfg = json.loads((folder / "settings.json").read_text())
        if cfg["mesh"]["solver"] != "full":
            raise ValueError("Only full FEM can be used as the reference")
        force = []
        for site in sites:
            with np.load(folder / f"bench_{site:02d}.npz") as d:
                np.testing.assert_allclose(d["depths"], depths, atol=1e-9, rtol=0)
                force.append(d["wrench"][:, :3])
        law = cfg["constitutive"]
        e = float(cfg["silicone_E_MPa"])
        if e in laws.setdefault(law, {}):
            raise ValueError(f"Duplicate E grid point for {law}")
        laws[law][e] = np.asarray(force)
    exact = {}
    for folder in confirms or []:
        cfg = json.loads((folder / "settings.json").read_text())
        if cfg["mesh"]["solver"] != "full":
            raise ValueError("confirmation must use full FEM")
        force = []
        for site in sites:
            with np.load(folder / f"bench_{site:02d}.npz") as d:
                np.testing.assert_allclose(d["depths"], depths, atol=1e-9, rtol=0)
                force.append(d["wrench"][:, :3])
        exact[cfg["constitutive"]] = (cfg["silicone_E_MPa"], np.asarray(force))
    records, metrics = [], {}
    for law, data in laws.items():
        grid = sorted(data)
        if len(grid) < 2:
            raise ValueError("At least two full FEM moduli required per material law")
        field = np.stack([data[e] for e in grid])
        all_sites = np.arange(len(sites))
        e, fitted = modulus_fit(grid, field, measured, all_sites)
        held = np.zeros_like(measured)
        splits = {}
        for k, site in enumerate(sites):
            em, curve = modulus_fit(grid, field, measured, all_sites != k)
            held[k] = curve[k]
            splits[site] = em
        error = held[:, :, 2] - measured[:, :, 2]
        metrics[law] = dict(
            E_grid_MPa=grid,
            common_fitted_E_MPa=e,
            fitted_E_at_grid_boundary=e in (grid[0], grid[-1]),
            held_out_site_E_MPa=splits,
            held_out_Fz_rmse_N=float(np.sqrt(np.mean(error**2))),
            held_out_Fz_site_rmse_N=np.sqrt(np.mean(error**2, axis=1)).tolist(),
            held_out_Fz_3mm_error_N=error[:, -1].tolist(),
            nominal_Fz_rmse_N=float(
                np.sqrt(np.mean((data[0.13][:, :, 2] - measured[:, :, 2]) ** 2))
            ),
        )
        if law in exact:
            rerun_e, rerun = exact[law]
            np.testing.assert_allclose(rerun_e, e, atol=1e-10, rtol=0)
            metrics[law]["fitted_E_actual_full_Fz_rmse_N"] = float(
                np.mean((rerun[:, :, 2] - measured[:, :, 2]) ** 2) ** 0.5
            )
            metrics[law]["E_interpolation_max_abs_Fz_N"] = float(
                np.max(abs(rerun[:, :, 2] - fitted[:, :, 2]))
            )
        for k, site in enumerate(sites):
            for j, depth in enumerate(depths):
                row = dict(
                    law=law, point=site, depth_mm=depth, held_out_E_MPa=splits[site]
                )
                for label, v in (
                    ("ATI", measured[k, j]),
                    ("nominal_full_PCB", data[0.13][k, j]),
                    ("E_fit_PCB", fitted[k, j]),
                    ("held_out_PCB", held[k, j]),
                ):
                    for axis, value in zip("xyz", v):
                        row[label + "_F" + axis + "_N"] = float(value)
                if law in exact:
                    for axis, v in zip("xyz", exact[law][1][k, j]):
                        row["E_fit_actual_PCB_F" + axis + "_N"] = float(v)
                records.append(row)
    if set(laws) != {"log_neo_hookean", "stable_neo_hookean"}:
        raise ValueError("Expected both constitutive laws")
    counts = [
        int(r["distinct_available_records"])
        for r in json.loads(inventory.read_text())["accepted_depth_3mm"]
    ]
    report = dict(
        site_count=len(sites),
        depth_count=len(depths),
        metrics=metrics,
        ATI_3mm_Fz_N=measured[:, -1, 2].tolist(),
        independent_3mm_records_per_site=counts,
        repeatability_gate="unverified",
        reason="No independent within-site repeatability interval supplied",
        transverse_frame_alignment="unverified",
        interpolation="piecewise linear in silicone E between full FEM runs",
    )
    if repeats is not None:
        if proxy_errors is None:
            raise ValueError(
                "repeatability check requires --proxy-errors for evaluated loads"
            )
        report.update(
            repetition_bounds(
                repeats, proxy_errors, sites, measured[:, -1], orientation
            )
        )
    with (output / "ati_curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
        )
        w.writeheader()
        w.writerows(records)
    (output / "bench.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--confirm",
        type=Path,
        action="append",
        help="full FEM rerun at a fitted modulus",
    )
    p.add_argument(
        "--repeats",
        type=Path,
        help="independent 3 mm ATI trial IDs and measured force triplets",
    )
    p.add_argument("--proxy-errors", type=Path)
    p.add_argument(
        "--ati-from-pcb", type=Path, help="calibrated 3x3 rotation matrix JSON"
    )
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    compare(
        args.bench,
        args.folders,
        args.inventory,
        args.out,
        args.confirm,
        args.repeats,
        args.proxy_errors,
        args.ati_from_pcb,
    )
