"""Fit the Hall field only after the mechanical mesh and force-calibrated material are frozen."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from bench_fields import channel_groups
from fit_proxy import save_case
from precision_field import FilmField
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def adjacency(xy, folder, measured_triangles):
    adjacent = np.eye(len(xy), dtype=bool)
    if measured_triangles:
        indices = np.asarray(json.loads(measured_triangles.read_text()), int) - 1
        if (
            indices.ndim != 2
            or indices.shape[1] != 3
            or set(indices.ravel()) != set(range(len(xy)))
        ):
            raise ValueError(
                "expected measured triangles with 1-based Hall IDs covering the array"
            )
    else:
        with np.load(folder / "coordinates.npz") as g:
            faces = g["nodes_mm"][g["top_triangles"], :2]
        indices = cKDTree(xy).query(faces)[1]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        first, second = indices[:, a], indices[:, b]
        adjacent[first, second] = adjacent[second, first] = True
    return adjacent


def compare(pred, obs, depths, xy, adj):
    if (
        pred.shape != obs.shape
        or pred.shape[0] != 11
        or pred.shape[2:] != (112, 3)
        or not np.isfinite(pred).all()
    ):
        raise ValueError("expected 11 complete 112-chip predictions")
    test = int(np.flatnonzero(np.isclose(depths, 3))[0])
    rows = []
    for i, (p, m) in enumerate(zip(pred, obs)):
        residual = p - m
        target = m[test]
        sim = p[test]
        a = np.linalg.norm(target, axis=1)
        b = np.linalg.norm(sim, axis=1)
        peak = a.argmax()
        candidate = b.argmax()
        groups = channel_groups(target, xy)
        distances = np.linalg.norm(xy - xy[peak], axis=1)
        decay = []
        for lo, hi in [(0, 1e-9), (1e-9, 12), (12, 24), (24, 36), (36, np.inf)]:
            ids = (distances >= lo) & (distances < hi)
            if ids.any():
                decay.append(
                    dict(
                        min_distance_mm=lo,
                        max_distance_mm=hi if np.isfinite(hi) else None,
                        count=int(ids.sum()),
                        measured_ratio=float(np.mean(a[ids]) / max(a.max(), 1e-12)),
                        predicted_ratio=float(np.mean(b[ids]) / max(b.max(), 1e-12)),
                    )
                )
        rows.append(
            dict(
                site=i + 1,
                measured_peak_id=int(peak + 1),
                predicted_peak_id=int(candidate + 1),
                adjacent=bool(adj[peak, candidate]),
                measured_peak_uT=float(a.max()),
                predicted_peak_uT=float(b.max()),
                peak_relative_error=float(abs(a.max() - b.max()) / a.max()),
                radial_decay=decay,
                group_RMS_uT={
                    k: float(np.mean(residual[test, ids] ** 2) ** 0.5)
                    for k, ids in groups.items()
                },
                channel_component_RMS_uT=np.sqrt(np.mean(residual**2, axis=0)).tolist(),
                channel_signed_error_3mm_uT=residual[test].tolist(),
            )
        )
    return rows


def basis_at(engine, folder, period, height, depths):
    vals = []
    for i in range(1, 12):
        with np.load(folder / f"{i}_yaw0.npz") as d:
            np.testing.assert_allclose(d["depths"], depths)
            assert (
                d["diagnostics"][:, 4].max() == 0 and d["diagnostics"][:, 2].min() > 0
            )
            vals.append(
                [
                    [
                        engine.delta(u, period, 1.0, height, phase)
                        for phase in (0.0, 90.0)
                    ]
                    for u in d["film_u"]
                ]
            )
    return np.asarray(vals)


def fit(base, folder, lib, periods, heights, triangles):
    out = base / "output"
    two = json.loads((out / "T2.json").read_text())
    three = json.loads((out / "T3.json").read_text())
    with np.load(out / "bench_arrays.npz") as b:
        obs = b["hall_uT"]
        xy = b["chip_xy_mm"]
        depths = b["depths"]
    if (
        not three["mechanical_freeze"]
        or two["frozen_edge_mm"] != three["frozen_edge_mm"]
    ):
        return dict(
            status="unverified",
            reason="Full FEM mesh and force-calibrated E have not jointly passed T2/T3. Magnetic calibration withheld.",
            parameters_identifiable=None,
            correlation=None,
            correlation_order=["Br_T", "period_mm", "sensitive_z_mm"],
            Br_T=None,
            period_mm=None,
            sensitive_z_mm=None,
            phase_deg=None,
            missing="Converged per-depth mechanics; a measured triangulation can independently validate peak adjacency. Existing Hall recordings are present.",
            bench_3mm_peak_uT=np.linalg.norm(obs[:, -1], axis=-1).max(axis=1).tolist(),
        )
    if folder is None:
        raise ValueError(
            "supply the full 11-site frozen displacement fixture with --folder"
        )
    cfg = json.loads((folder / "mesh.json").read_text())
    edge = three["frozen_edge_mm"]
    if (
        json.loads((folder / "metadata.json").read_text())["mesh_sha256"]
        != two["meshes"][str(edge)]["mesh_sha256"]
    ):
        raise ValueError("the Hall fixture requires the frozen T2 tetrahedral mesh")
    e = three["laws"][cfg["law"]]["meshes"][str(edge)]["E_MPa"]
    if cfg["material"]["h_silicone_mm"] != edge or not np.isclose(
        cfg["E_MPa"], e, rtol=1e-8
    ):
        raise ValueError("wrong mechanical mesh or fitted E")
    engine = FilmField(folder, 4, lib)
    grid = []
    digest = hashlib.sha256()
    inputs = [
        Path(__file__),
        Path(__file__).with_name("precision_field.py"),
        folder / "insole_data.xml",
        *([lib] if lib else []),
        folder / "film.npz",
        folder / "settings.json",
        *[folder / f"{i}_yaw0.npz" for i in range(1, 12)],
    ]
    for filename in inputs:
        with filename.open("rb") as stream:
            while chunk := stream.read(1048576):
                digest.update(chunk)
    cache = folder / "magnetic_basis" / digest.hexdigest()
    cache.mkdir(exist_ok=True, parents=True)

    @lru_cache(maxsize=5)
    def exact_basis(period, height):
        f = cache / f"basis_{float(period).hex()}_{float(height).hex()}.npz"
        if not f.exists():
            save_case(f, response=basis_at(engine, folder, period, height, depths))
        with np.load(f) as item:
            return item["response"]

    for period in periods:
        grid.append([exact_basis(period, height) for height in heights])
    interp = RegularGridInterpolator(
        (periods, heights), np.array(grid), bounds_error=True
    )
    training = depths < 3.0
    scale = np.linalg.norm(obs[:, training], axis=-1).max(axis=(1, 2))

    def predict(basis, br, phase):
        return br * (
            np.cos(phase)[:, None, None, None] * basis[:, :, 0]
            + np.sin(phase)[:, None, None, None] * basis[:, :, 1]
        )

    def fun(q):
        v = predict(interp(q[None, :2])[0], np.exp(q[2]), q[3:])
        return (
            (v[:, training] - obs[:, training]) / scale[:, None, None, None]
        ).ravel()

    lo = np.r_[periods[0], heights[0], np.log(1e-6), np.full(11, -np.inf)]
    hi = np.r_[periods[-1], heights[-1], np.log(2.0), np.full(11, np.inf)]
    opts = []
    for period in periods:
        for height in heights:
            v = interp([[period, height]])[0]
            coeff = [
                np.linalg.lstsq(
                    v[i, training].transpose(0, 2, 3, 1).reshape(-1, 2),
                    obs[i, training].ravel(),
                    rcond=None,
                )[0]
                for i in range(11)
            ]
            co = np.asarray(coeff)
            br = np.clip(np.median(np.linalg.norm(co, axis=1)), 1.01e-6, 1.99)
            q = np.r_[period, height, np.log(br), np.arctan2(co[:, 1], co[:, 0])]
            opts.append((np.linalg.norm(fun(q)), q))
    fits = [
        least_squares(fun, q, bounds=(lo, hi), x_scale="jac", max_nfev=70)
        for _, q in sorted(opts, key=lambda p: p[0])[:3]
    ]
    best = min(fits, key=lambda v: v.cost)

    def exact_residual(q):
        val = predict(exact_basis(float(q[0]), float(q[1])), np.exp(q[2]), q[3:])
        return (
            (val[:, training] - obs[:, training]) / scale[:, None, None, None]
        ).ravel()

    # Use the interpolant only to initialize the fit. Amplitudes, phases and
    # the profiled Jacobian below use the actual fourth-order integral.
    best = least_squares(
        exact_residual,
        best.x,
        bounds=(lo, hi),
        x_scale="jac",
        diff_step=2e-5,
        max_nfev=60,
    )
    q = best.x
    period, height, br = q[0], q[1], np.exp(q[2])
    phase = q[3:]
    exact = exact_basis(float(period), float(height))
    pred = predict(exact, br, phase)
    approx = predict(interp(q[None, :2])[0], br, phase)
    # Eliminate per-site phase nuisance sensitivities before testing the 3 physical parameters.
    jac = best.jac
    projected = (
        jac[:, :3] - jac[:, 3:] @ np.linalg.lstsq(jac[:, 3:], jac[:, :3], rcond=None)[0]
    )
    scaled = projected / np.maximum(np.linalg.norm(projected, axis=0), 1e-30)
    singular = np.linalg.svd(scaled, compute_uv=False)
    cov = np.linalg.pinv(scaled.T @ scaled)
    diag = np.diag(cov)
    corr = None
    if np.all(diag > 0) and singular[-1] > 1e-10 * max(singular[0], 1.0):
        corr = cov / np.sqrt(np.outer(diag, diag))
        corr = corr[np.ix_([2, 0, 1], [2, 0, 1])]
    bounded = (
        np.isclose(q[:3], lo[:3], rtol=1e-4).any()
        or np.isclose(q[:3], hi[:3], rtol=1e-4).any()
    )
    identified = bool(
        best.success
        and corr is not None
        and not bounded
        and singular[-1] / singular[0] > 1e-3
        and np.max(abs(corr - np.eye(3))) < 0.95
    )
    adj = adjacency(xy, folder, triangles)
    rows = compare(pred, obs, depths, xy, adj)
    save_case(
        out / "Hall_absolute_arrays.npz",
        predicted_uT=pred,
        measured_uT=obs,
        residual_uT=pred - obs,
        depths_mm=depths,
    )
    accurate = all(r["peak_relative_error"] < 0.2 and r["adjacent"] for r in rows)
    amplitude_ok = all(r["peak_relative_error"] < 0.2 for r in rows)
    exact_ids = all(r["measured_peak_id"] == r["predicted_peak_id"] for r in rows)
    status = (
        "failed"
        if not amplitude_ok or (triangles and not accurate)
        else "passed"
        if exact_ids or (triangles and accurate)
        else "unverified"
    )
    return dict(
        status=status,
        peak_ids_all_identical=exact_ids,
        peak_accuracy_on_available_geometry=accurate,
        adjacency_source="measured 112-chip triangles"
        if triangles
        else "CAD chip Voronoi regions sharing a FEM surface triangle",
        training_depths_mm=depths[training].tolist(),
        held_out_depth_mm=3.0,
        Br_T=br,
        period_mm=period,
        sensitive_z_mm=height,
        phase_deg=np.rad2deg(phase).tolist(),
        parameters_identifiable=identified,
        correlation_order=["Br_T", "period_mm", "sensitive_z_mm"],
        correlation=corr.tolist() if corr is not None else None,
        exact_optimizer_converged=bool(best.success),
        scaled_singular_values=singular.tolist(),
        at_search_boundary=bool(bounded),
        fitting_grid={"period_mm": periods, "sensitive_z_mm": heights},
        exact_minus_interpolated_max_uT=float(abs(pred - approx).max()),
        data_needed=None
        if identified
        else "Independent gap reference (e.g. known height film fixture) to separate Br, period and effective spacing.",
        site_metrics=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--folder", type=Path)
    p.add_argument("--lib", type=Path)
    p.add_argument("--measured-triangles", type=Path)
    p.add_argument(
        "--periods", type=float, nargs="+", default=[3.0, 4.5, 6.0, 8.0, 10.0, 14.0]
    )
    p.add_argument(
        "--heights", type=float, nargs="+", default=[-2.0, -0.5, 0.5, 1.5, 3.0]
    )
    a = p.parse_args()
    r = fit(a.base, a.folder, a.lib, a.periods, a.heights, a.measured_triangles)
    (a.base / "output/T4.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
    print(r["status"])
