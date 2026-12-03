"""Generate full FEM design cases, fit monotone nodal pressure laws, and audit errors."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from prepare import mechanics_signature, prepare
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.spatial import distance

DEPTHS = [0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0]
ROOT = Path(__file__).resolve().parent


def bench_points(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for r in rows:
        result[int(r["point"])] = [float(r["u_mm"]), -float(r["v_mm"])]
    if len(result) != 11:
        raise ValueError("expected 11 forefoot points")
    return result


def save_case(path, **arrays):
    # A killed worker must leave a missing case, never a partially readable archive.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def generate(
    out,
    csv_path,
    radius,
    law,
    groups_filter=None,
    silicone_E=None,
    config_path=None,
    mesh=None,
    mixed=False,
):
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((config_path or ROOT / "settings.json").read_text())
    if law is not None:
        cfg["constitutive"] = law
    if cfg["hall"]["layout"] != "pcb":
        source = (config_path or ROOT / "settings.json").resolve().parent
        cfg["hall"]["layout"] = str((source / cfg["hall"]["layout"]).resolve())
    if silicone_E is not None:
        cfg["silicone_E_MPa"] = silicone_E
    cfg["mesh"]["solver"] = "full"
    cfg["contact"].update(model="fem", feedback=False, mu=0, mechanics_Hz=0)
    cfg["hall"]["rate_Hz"] = 1
    manifest_path = out / "design_manifest.json"
    manifest = dict(
        fixture_version=2,
        radius_mm=radius,
        points=bench_points(csv_path),
        mechanics=mechanics_signature(cfg),
        mesh=None if mesh is None else hashlib.sha256(mesh.read_bytes()).hexdigest(),
    )
    manifest = json.loads(json.dumps(manifest))
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(
                "existing design uses different fixture, geometry or material; use a new output directory"
            )
    elif any(out.glob("group_*.npz")):
        raise ValueError(
            "existing groups lack a fixture manifest; choose a new output directory"
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    config = out / "settings.json"
    config.write_text(json.dumps(cfg, indent=2))
    prepare(config, out, mesh)
    root = ET.parse(out / "press.xml")
    # Pure mechanics cases; remove the magnetic readout sensors.
    sensors = root.find("sensor")
    for ele in list(sensors):
        if not ele.get("name").endswith(("_pressure", "_wrench", "_diagnostics")):
            sensors.remove(ele)
    root.write(out / "plane.xml")
    ground = root.find(".//geom[@name='ground']")
    ground.set("type", "sphere")
    ground.set("size", str(radius / 1000))
    root.write(out / "sphere.xml")
    mujoco.mj_loadPluginLibrary(str(ROOT / "libinsole.so"))
    with np.load(out / "coordinates.npz") as d:
        top = d["nodes_mm"][d["top_node_ids"]]
    sites = bench_points(csv_path)
    groups = [("uniform", 0.0, 0.0, None, DEPTHS)]
    for angle in (-4, -2, -1, 1, 2, 4):
        groups.extend(
            [("pitch", angle, 0.0, None, DEPTHS), ("roll", 0.0, angle, None, DEPTHS)]
        )
    groups.extend(("point", 0.0, 0.0, k, [1.0, 2.0, 3.0]) for k in sites)
    if mixed:
        groups.extend(
            ("mixed", rx, ry, None, DEPTHS)
            for rx, ry in (
                (1.0, 2.0),
                (-1.0, -2.0),
                (4.0, -1.0),
                (-4.0, 1.0),
                (2.0, 1.0),
                (-2.0, -1.0),
                (1.0, -4.0),
                (-1.0, 4.0),
            )
        )
        from joint_proxy import TRAIN_ANGLES

        if groups_filter is not None and any(i >= 32 for i in groups_filter):
            groups.extend(("mixed", rx, ry, None, DEPTHS) for rx, ry in TRAIN_ANGLES)
    for gi, (kind, rx, ry, site, depths) in enumerate(groups):
        path = out / f"group_{gi:02d}.npz"
        if path.exists() or groups_filter is not None and gi not in groups_filter:
            continue
        model = mujoco.MjModel.from_xml_path(
            str(out / ("sphere.xml" if site else "plane.xml"))
        )
        if site:
            x, y = sites[site]

        d = mujoco.MjData(model)
        q = np.empty(4)
        mujoco.mju_euler2Quat(q, np.deg2rad([rx, ry, 0.0]), "xyz")
        pressures = []
        wrenches = []
        diagnostics = []
        rotations = []
        translations = []
        # Monotone small increments warm-start the full solution; keep only
        # requested design cases in the fit.
        ladder = np.unique(
            np.round(np.r_[np.arange(0.1, max(depths) + 0.01, 0.1), depths], 8)
        )
        if site:
            ladder = np.unique(np.r_[0.0, 0.05, ladder])
        bench_forces = []
        for depth in ladder:
            d.qpos[:3] = [-x * 0.001, y * 0.001, 0.03] if site else [0.0, 0.0, 0.03]
            d.qpos[3:] = q
            mujoco.mj_kinematics(model, d)
            R = d.site("pcb").xmat.reshape(3, 3).copy()
            offset = d.site("pcb").xpos.copy() * 1000
            zmin = (top @ R[2]).min() + offset[2]
            d.qpos[2] -= (zmin + depth - (radius if site else 0.0)) * 0.001
            mujoco.mj_step(model, d)
            di = d.sensor("foot_hall_diagnostics").data.copy()
            if di[4] != 0 or di[2] <= 0 or di[0] > cfg["contact"]["residual_N"]:
                raise RuntimeError(
                    f"failed full FEM case {kind=} {site=} {rx=} {ry=} {depth=} {di=}"
                )
            d.qvel[:] = 0
            if (
                site
                and depth >= 1
                and not np.any(d.sensor("foot_hall_pressure").data > 0)
            ):
                raise RuntimeError(f"spherical tool missed site {site} at {depth} mm")
            if site:
                bench_forces.append(d.sensor("foot_hall_wrench").data.copy())
            if depth not in depths:
                continue
            pressures.append(d.sensor("foot_hall_pressure").data.copy())
            wrenches.append(d.sensor("foot_hall_wrench").data.copy())
            diagnostics.append(di)
            rotations.append(R)
            translations.append((d.site("pcb").xpos - d.geom("ground").xpos) * 1000)
            d.qvel[:] = 0
        if site:
            save_case(
                out / f"bench_{site:02d}.npz",
                point=site,
                depths=ladder,
                wrench=bench_forces,
            )
        save_case(
            path,
            kind=kind,
            site=site or 0,
            rx=rx,
            ry=ry,
            depths=depths,
            R=rotations,
            translation_mm=translations,
            sphere_mm=radius if site else 0.0,
            pressure_MPa=pressures,
            wrench=wrenches,
            diagnostics=diagnostics,
        )
        print(gi, kind, site, depths[-1], wrenches[-1][2], flush=True)


def hat_slopes(delta, knots):
    # Integral of interval-wise nonnegative slopes; extrapolate the last one.
    return np.minimum(
        np.maximum(delta[..., None] - knots[:-1], 0), np.r_[np.diff(knots)[:-1], np.inf]
    )


class InfeasiblePressureFit(ValueError):
    """The specified static force or peak bounds have no admissible monotone curve."""


def fit(
    out,
    csv_path,
    n,
    extra_design=None,
    destination=None,
    warm_fit=None,
    hull_points=None,
    curve_step=None,
    centroid_iterations=0,
    preserve_first_contact=False,
    layout=None,
    prior_zeta=None,
    tolerance_fraction=0.9999,
    joint_smoothing=None,
):
    from scipy.optimize import lsq_linear

    with np.load(out / "coordinates.npz") as geom:
        ids = geom["top_node_ids"]
        top = geom["nodes_mm"][ids]
        area = geom["area_mm2"]
        triangles = np.searchsorted(ids, geom["top_triangles"])
    files = [
        out / f"group_{i:02d}.npz"
        for i in range(24)
        if (out / f"group_{i:02d}.npz").is_file()
    ]
    if len(files) != 24:
        raise RuntimeError(f"only {len(files)} of 24 design groups completed")
    if extra_design is not None:
        extra_cfg = json.loads((extra_design / "settings.json").read_text())
        base_cfg = json.loads((out / "settings.json").read_text())
        if mechanics_signature(extra_cfg) != mechanics_signature(base_cfg):
            raise ValueError(
                "additional FEM design uses different materials or geometry"
            )
        files += [extra_design / f"group_{i:02d}.npz" for i in range(24, 28)]
    if joint_smoothing is not None:
        from joint_proxy import HOLDOUT, TRAIN_ANGLES

        if n != 60 or extra_design is None or warm_fit is not None:
            raise ValueError(
                "joint precision fit requires 60 points, a new crossed design, and no warm fit"
            )
        expected = {i + 32: angle for i, angle in enumerate(TRAIN_ANGLES)}
        for i, angle in expected.items():
            path = extra_design / f"group_{i:02d}.npz"
            with np.load(path) as src:
                actual = (float(src["rx"]), float(src["ry"]))
                if actual != angle or actual in HOLDOUT:
                    raise ValueError("incorrect training orientation")
            files.append(path)
        for folder in (out, extra_design):
            if (
                json.loads((folder / "settings.json").read_text())["mesh"]["solver"]
                != "full"
            ):
                raise ValueError("joint fit requires full FEM training data")
        if (
            json.loads((out / "metadata.json").read_text())["mesh_sha256"]
            != json.loads((extra_design / "metadata.json").read_text())["mesh_sha256"]
        ):
            raise ValueError("joint fit requires identical reference meshes")
    destination = destination or out
    destination.mkdir(exist_ok=True, parents=True)
    cases = []
    for path in files:
        with np.load(path) as data:
            diag = data["diagnostics"]
            if (
                np.any(diag[:, 4] != 0)
                or np.min(diag[:, 2]) <= 0
                or not np.isfinite(diag).all()
            ):
                raise ValueError(f"failed FEM frame in {path}")
            for idx, depth in enumerate(data["depths"]):
                cases.append(
                    dict(
                        kind=str(data["kind"]),
                        site=int(data["site"]),
                        rx=float(data["rx"]),
                        ry=float(data["ry"]),
                        depth=float(depth),
                        radius=float(data["sphere_mm"]),
                        R=data["R"][idx],
                        offset=data["translation_mm"][idx],
                        p=data["pressure_MPa"][idx],
                        w=data["wrench"][idx],
                    )
                )
    # Preserve calibration locations and edge contacts. Fill the interior by
    # farthest-site sampling, then assign the actual triangle lumped areas.
    xy = np.array(list(bench_points(csv_path).values()))
    pts = [np.r_[v, top[0, 2]] for v in xy]
    if preserve_first_contact:
        # The first load-bearing vertex of each tilted plane can lie
        # between the equally spaced boundary directions below.
        for c in cases:
            if c["radius"] or c["kind"] == "uniform":
                continue
            first = top[np.argmin(top @ c["R"][2])]
            if not any(np.array_equal(first, p) for p in pts):
                pts.append(first)
    protected_geometry = pts.copy()
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        edge = top[np.argmax(top[:, :2] @ np.array([np.cos(a), np.sin(a)]))]
        if min(np.linalg.norm(p - edge) for p in pts) > 1.0:
            pts.append(edge)
    if hull_points is not None:
        from scipy.spatial import ConvexHull

        if not 4 <= hull_points <= n - len(xy):
            raise ValueError("hull budget must leave a region for each forefoot site")
        outline = top[ConvexHull(top[:, :2]).vertices, :2]
        selected = set(np.r_[outline.argmin(0), outline.argmax(0)])
        # Refine the boundary segment with the largest chord-to-arc error.
        # This minimizes missed shallow contact at oblique incidence.
        while len(selected) < min(hull_points, len(outline)):
            chain = outline[sorted(selected)]
            edge = np.roll(chain, -1, axis=0) - chain
            vec = outline[:, None, :] - chain
            u = np.clip(np.sum(vec * edge, axis=2) / np.sum(edge * edge, axis=1), 0, 1)
            dist = np.linalg.norm(vec - u[:, :, None] * edge, axis=2).min(axis=1)
            selected.add(int(dist.argmax()))
        hull_seeds = [np.r_[v, top[0, 2]] for v in outline[sorted(selected)]]
        pts = protected_geometry.copy()
        pts.extend(v for v in hull_seeds if not any(np.array_equal(v, p) for p in pts))
    if len(pts) > n:
        edge_candidates = pts[len(xy) :]
        pts = pts[: len(xy)]
        while len(pts) < n:
            separation = distance.cdist(edge_candidates, pts).min(axis=1)
            pts.append(edge_candidates.pop(int(separation.argmax())))
    protected_node_count = len(pts)
    while len(pts) < n:
        nearest = distance.cdist(top, pts).min(axis=1)
        pts.append(top[np.argmax(nearest)])
    points = np.asarray(pts)
    if layout is not None:
        points = np.asarray(json.loads(layout.read_text())["points"], dtype=float)[
            :, :3
        ]
        if points.shape != (n, 3) or not np.isfinite(points).all():
            raise ValueError(
                "layout must contain one finite PCB-frame position per proxy point"
            )
        faces = top[triangles, :2]
        sides = np.roll(faces, -1, axis=1) - faces
        arms = points[:, None, None, :2] - faces
        cross = sides[..., 0] * arms[..., 1] - sides[..., 1] * arms[..., 0]
        inside = (cross >= -1e-8).all(2) | (cross <= 1e-8).all(2)
        if not inside.any(1).all() or not np.allclose(
            points[:, 2], top[0, 2], rtol=0, atol=1e-8
        ):
            raise ValueError("layout points must lie on the reference contact surface")
    if centroid_iterations:
        # Keep tool centres and boundary points fixed. Redistribute the
        # interior nodes using each full-FEM pressure map with equal case weight.
        pressures = np.stack([c["p"] for c in cases])
        normalized = pressures / (pressures @ area / area.sum())[:, None]
        weight = area * (1 + normalized.mean(axis=0))
        for _ in range(centroid_iterations):
            regions = distance.cdist(top, points).argmin(axis=1)
            for region in range(protected_node_count, n):
                patch = top[regions == region]
                if len(patch):
                    center = np.average(
                        patch, axis=0, weights=weight[regions == region]
                    )
                    points[region] = patch[
                        np.linalg.norm(patch - center, axis=1).argmin()
                    ]
    assign = distance.cdist(top, points).argmin(axis=1)
    areas = np.bincount(assign, weights=area, minlength=n)
    if np.any(areas <= 0):
        raise ValueError("empty proxy Voronoi region")
    knots = np.unique(
        np.r_[
            0.0,
            0.025,
            0.05,
            0.075,
            0.15,
            0.2,
            0.25,
            0.4,
            0.5,
            0.75,
            1.25,
            1.75,
            2.25,
            2.75,
            DEPTHS,
        ]
    )
    if curve_step is not None:
        if not np.isfinite(curve_step) or curve_step <= 0:
            raise ValueError("curve step must be positive")
        knots = np.unique(
            np.round(np.r_[knots, np.arange(0, knots[-1], curve_step)], 9)
        )
    shapes = []
    targets = []
    matrices = []
    for c in cases:
        world = points @ c["R"].T + c["offset"]
        if c["radius"]:
            mag = np.linalg.norm(world, axis=1)
            delta = np.maximum(0, c["radius"] - mag)
            normals = (world / mag[:, None]) @ c["R"]
        else:
            delta = np.maximum(0, -world[:, 2])
            normals = np.tile(c["R"][2], (n, 1))
        shapes.append(hat_slopes(delta, knots))
        # Summed nodal normal pressures divided by patch area.
        targets.append(np.bincount(assign, weights=area * c["p"], minlength=n) / areas)
        force = normals * areas[:, None]
        matrices.append(np.c_[force, np.cross(points, force) * 0.001].T)
    shapes = np.array(shapes)
    targets = np.array(targets)
    matrices = np.array(matrices)
    # Local fits retain the individually measured pressure history. A joint
    # correction gives normal resultant and moment errors uniform weight across loads.
    raw = (
        np.zeros((n, shapes.shape[2]))
        if joint_smoothing is not None
        else np.stack(
            [
                lsq_linear(
                    shapes[:, i], targets[:, i], bounds=(0, np.inf), method="bvls"
                ).x
                for i in range(n)
            ]
        )
    )
    wr = np.array([c["w"] for c in cases])
    adjacency = np.eye(n, dtype=bool)
    for a, b, c in assign[triangles]:
        for u, v in ((a, b), (b, c), (c, a)):
            adjacency[u, v] = adjacency[v, u] = True
    design = []
    rhs = []
    bound = []
    for i, c in enumerate(cases):
        group = c["kind"]
        for component in [2] if group == "uniform" else [2, 3, 4]:
            ref = wr[i, component]
            scale = max(abs(ref), 1e-10)
            design.append((matrices[i, component, :, None] * shapes[i] / scale).ravel())
            rhs.append(ref / scale)
            bound.append(
                (0.02 if group == "uniform" else 0.05 if group == "point" else 0.03)
                if component == 2
                else (0.15 if group == "point" else 0.10)
            )
    A = csr_matrix(design)
    b = np.array(rhs)
    limit = np.array(bound)
    size = raw.size
    base_cons = vstack((A, -A)).tocsr()
    budgets = np.r_[limit, limit]
    base_rhs = np.r_[b, -b]
    optimum = linprog(
        np.r_[np.full(size, 1e-10), 1.0],
        A_ub=hstack((base_cons, -budgets[:, None])),
        b_ub=base_rhs,
        bounds=(0, None),
        method="highs",
    )
    if not optimum.success:
        raise RuntimeError("no monotone pressure fit")
    if not 0 < tolerance_fraction <= 1:
        raise ValueError("requested fraction of the force tolerance must be in (0, 1]")
    factor = max(tolerance_fraction, float(optimum.x[-1]) + 1e-6)
    if joint_smoothing is not None and factor > tolerance_fraction + 1e-7:
        raise InfeasiblePressureFit(
            f"prescribed accuracy infeasible, minimum tolerance factor {optimum.x[-1]}"
        )
    objective = None
    if joint_smoothing is not None:
        from joint_proxy import joint_objective, solve_joint

        objective = joint_objective(shapes, targets, adjacency, knots, joint_smoothing)
    ident = eye(size)

    prior = raw
    if warm_fit is not None:
        previous = json.loads(warm_fit.read_text())
        old = np.asarray(previous["points"])
        np.testing.assert_array_equal(np.asarray(previous["knots_mm"]), knots)
        np.testing.assert_allclose(
            old[:, :4], np.c_[points, areas], rtol=1e-12, atol=1e-12
        )
        prior = old[:, 4:]

    def constrained_fit(peaks):
        # Minimize deviation from independently fitted local slopes at a
        # fixed force/moment tolerance. Peak inequalities use only active points.
        cons = vstack(
            (base_cons, csr_matrix(np.array(peaks).reshape(-1, size)))
        ).tocsr()
        upper = np.r_[base_rhs + factor * budgets, np.full(len(peaks), -1e-8)]
        if objective is not None:
            return solve_joint(objective, cons, upper, n, raw.shape[1])
        mats = vstack(
            (
                hstack((cons, csr_matrix(cons.shape))),
                hstack((ident, -ident)),
                hstack((-ident, -ident)),
            )
        )
        sol = linprog(
            np.r_[np.zeros(size), np.ones(size)],
            A_ub=mats,
            b_ub=np.r_[upper, prior.ravel(), -prior.ravel()],
            bounds=(0, None),
            method="highs",
        )
        return sol.x[:size].reshape(raw.shape) if sol.success else None

    peak_rows = []
    slopes = constrained_fit(peak_rows)
    if slopes is None:
        raise RuntimeError("unable to recover constrained pressure fit")
    # A correction on one load can move a previously good peak on another.
    # Repeat until all peaks match or no admissible new inequality can be added.
    locked = set()
    while True:
        changed = False
        for i, c in enumerate(cases):
            pi = np.sum(shapes[i] * slopes, axis=1)
            peak = int(targets[i].argmax())
            if i in locked or adjacency[peak, pi.argmax()]:
                continue
            active = np.any(shapes[i] > 0, axis=-1)
            allowed = np.flatnonzero(adjacency[peak] & active)
            rivals = np.flatnonzero(~adjacency[peak] & active)
            for winner in sorted(
                allowed, key=lambda k: pi[k] + 1e-12 * targets[i, k], reverse=True
            ):
                batch = []
                for rival in rivals:
                    row = np.zeros_like(raw)
                    row[rival] = shapes[i, rival]
                    row[winner] -= shapes[i, winner]
                    batch.append(row.ravel())
                candidate = constrained_fit(peak_rows + batch)
                if candidate is not None:
                    slopes = candidate
                    peak_rows.extend(batch)
                    locked.add(i)
                    changed = True
                    break
        if not changed:
            break
    p = np.einsum("cik,ik->ci", shapes, slopes)
    pred = np.einsum("cji,ci->cj", matrices, p)
    cfg = json.loads((out / "settings.json").read_text())
    signature = mechanics_signature(cfg)
    if prior_zeta is None:
        prior_zeta = json.loads((ROOT / "settings.json").read_text())["contact"][
            "damping_ratio"
        ]
    if not np.isfinite(prior_zeta) or prior_zeta < 0:
        raise ValueError("prior damping ratio must be finite and nonnegative")
    mesh_hash = json.loads((out / "metadata.json").read_text()).get("mesh_sha256")
    if mesh_hash is None:
        # Pre-manifest data can be upgraded only with an exact match of the
        # exported full geometry and topology against the shipped archive.
        reference = ROOT / "reference_mesh.npz"
        from prepare import mesh_arrays

        with np.load(reference) as src, np.load(out / "coordinates.npz") as geom:
            nodes, _, _, _, faces, _ = mesh_arrays(
                src, cfg["mesh"]["discretization"] == "archive_mean_J"
            )
            if not np.array_equal(nodes, geom["nodes_mm"]) or not np.array_equal(
                faces, geom["top_triangles"]
            ):
                raise ValueError(
                    "design predates mesh digest and differs from the bundled mesh"
                )
        mesh_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    table = np.column_stack((points, areas, slopes))
    records = []
    for i, c in enumerate(cases):
        r = {k: c[k] for k in ("kind", "site", "rx", "ry", "depth")}
        for j, name in enumerate(["Fx", "Fy", "Fz", "Mx", "My", "Mz"]):
            r[name + "_full"] = wr[i, j]
            r[name + "_proxy"] = pred[i, j]
        r["peak_full"] = int(targets[i].argmax())
        r["peak_proxy"] = int(p[i].argmax())
        r["peak_adjacent"] = bool(adjacency[r["peak_full"], r["peak_proxy"]])
        records.append(r)
    with (destination / "proxy_errors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    destination.joinpath("proxy.json").write_text(
        json.dumps(
            dict(
                version=1,
                signature=signature,
                mesh_sha256=mesh_hash,
                training_damping_ratio=cfg["contact"].get("damping_ratio", 0),
                prior_damping_ratio=prior_zeta,
                prior_c_N_s_mm3=(2 * prior_zeta * slopes / 2236).tolist(),
                knots_mm=knots.tolist(),
                points=table.tolist(),
                omega_rad_s=2236,
                pressure_fit_rmse_MPa=np.sqrt(
                    np.mean((p - targets) ** 2, axis=0)
                ).tolist(),
                **(
                    {
                        "spatial_graph_weight": joint_smoothing,
                        "joint_training_cases": len(cases),
                    }
                    if objective is not None
                    else {}
                ),
                local_fit_rmse_MPa=None
                if objective is not None
                else np.sqrt(
                    np.mean(
                        (np.einsum("cik,ik->ci", shapes, raw) - targets) ** 2, axis=0
                    )
                ).tolist(),
                minimax_tolerance_factor=float(optimum.x[-1]),
                fitting_tolerance_factor=float(factor),
                training_cases=len(cases),
                boundary_point_budget=hull_points,
                preserve_first_contact=preserve_first_contact,
                pressure_centroid_iterations=centroid_iterations,
                additional_knot_spacing_mm=curve_step,
            ),
            indent=2,
        )
    )
    print(
        [
            (k, float(np.max(abs((pred[mask, 2] - wr[mask, 2]) / wr[mask, 2]))))
            for k in ("uniform", "pitch", "roll", "point")
            if (mask := np.array([c["kind"] == k for c in cases])).any()
        ]
    )


def effective_normal(directory):
    cfg = json.loads((directory / "settings.json").read_text())
    if cfg["mesh"]["solver"] != "full" or cfg["contact"]["feedback"]:
        raise ValueError("a sensor-only full FEM design directory is required")
    depth = 0.001
    mujoco.mj_loadPluginLibrary(str(ROOT / "libinsole.so"))
    m = mujoco.MjModel.from_xml_path(str(directory / "plane.xml"))
    d = mujoco.MjData(m)
    with np.load(directory / "coordinates.npz") as geom:
        area = float(geom["area_mm2"].sum())
        surface = geom["nodes_mm"][geom["top_node_ids"]]
    mujoco.mj_kinematics(m, d)
    pcb = d.site("pcb")
    gap = (surface @ pcb.xmat.reshape(3, 3)[2]).min() + 1000 * pcb.xpos[2]
    d.qpos[2] -= (gap + depth) * 0.001
    mujoco.mj_forward(m, d)
    di = d.sensor("foot_hall_diagnostics").data
    if di[4] != 0 or di[2] <= 0 or di[0] > cfg["contact"]["residual_N"]:
        raise ValueError("uniform stiffness solve did not converge")
    force = -float(d.sensor("foot_hall_wrench").data[2])
    result = dict(
        depth_mm=depth,
        area_mm2=area,
        force_N=force,
        effective_normal_N_mm3=force / (area * depth),
    )
    (directory / "effective_normal.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["generate", "fit", "stiffness"])
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--bench", type=Path)
    a.add_argument(
        "--silicone-E",
        type=float,
        help="silicone Young modulus (MPa) for material comparison",
    )
    a.add_argument(
        "--extra-design",
        type=Path,
        help="additional full FEM tilt groups to include in the fit",
    )
    a.add_argument(
        "--destination",
        type=Path,
        help="write candidate fit separately from the design cases",
    )
    a.add_argument(
        "--config", type=Path, help="starting material, film and mesh settings"
    )
    a.add_argument("--mesh", type=Path, help="archived volume mesh to use")
    a.add_argument(
        "--mixed",
        action="store_true",
        help="also generate combined-axis tilts; reserve groups 28–31 for out-of-fit tests",
    )
    a.add_argument(
        "--groups", type=int, nargs="+", help="subset of design groups to generate"
    )
    a.add_argument("--radius-mm", type=float, default=6.2)
    a.add_argument("--law", choices=["log_neo_hookean", "stable_neo_hookean"])
    a.add_argument(
        "--warm-fit",
        type=Path,
        help="refine a previously feasible solution with the same nodes",
    )
    a.add_argument(
        "--hull-points",
        type=int,
        help="budget boundary points by convex-hull chord error",
    )
    a.add_argument(
        "--curve-step-mm",
        type=float,
        help="additional uniform spacing for the pressure curve knots",
    )
    a.add_argument(
        "--preserve-first-contact",
        action="store_true",
        help="seed proxy regions at the first loaded vertex of each fitted tilt",
    )
    a.add_argument(
        "--pressure-centroids",
        type=int,
        choices=range(0, 6),
        default=0,
        help="area/pressure-weighted Voronoi iterations for interior points",
    )
    a.add_argument("--points", type=int, default=60, choices=range(20, 61))
    a.add_argument(
        "--layout", type=Path, help="reuse the PCB point positions in a proxy JSON"
    )
    a.add_argument(
        "--prior-zeta",
        type=float,
        help="damping prior written to the fit; defaults to settings.json",
    )
    a.add_argument(
        "--tolerance-fraction",
        type=float,
        default=0.9999,
        help="fraction of each acceptance tolerance used for fitting",
    )
    a.add_argument(
        "--joint-smoothing",
        type=float,
        help="global pressure and graph-variation objective with additional crossed training loads",
    )
    args = a.parse_args()
    if args.stage == "stiffness":
        effective_normal(args.out)
        raise SystemExit(0)
    if args.bench is None:
        a.error("--bench is required to generate or fit the design matrix")
    if args.stage == "generate":
        generate(
            args.out,
            args.bench,
            args.radius_mm,
            args.law,
            args.groups,
            args.silicone_E,
            args.config,
            args.mesh,
            args.mixed,
        )
    else:
        fit(
            args.out,
            args.bench,
            args.points,
            args.extra_design,
            args.destination,
            args.warm_fit,
            args.hull_points,
            args.curve_step_mm,
            args.pressure_centroids,
            args.preserve_first_contact,
            args.layout,
            args.prior_zeta,
            args.tolerance_fraction,
            args.joint_smoothing,
        )
