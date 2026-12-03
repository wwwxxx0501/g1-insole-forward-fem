"""Build the archived or controlled mesh, then prescribe loads to the native full FEM."""

import argparse
import fcntl
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from fit_proxy import bench_points, save_case
from mesh import make_mesh
from prepare import ROOT, mesh_arrays, prepare

DEPTHS = np.round(np.r_[0.0, 0.05, np.arange(0.1, 3.01, 0.1)], 8)
FLAT_DEPTHS = [0.1, 0.3, 0.6, 1, 1.5, 2, 2.5, 3]


def make_volume(edge, variant, bench, target, source=None):
    if (
        variant in ("flat", "rings", "flat-rings", "refined")
        or source is None
        and edge != 5
    ):
        make_mesh(
            target,
            h_silicone=edge,
            h_film=edge,
            flat_components=variant.startswith("flat"),
            contact_centres=list(bench_points(bench).values())
            if "rings" in variant or variant == "refined"
            else (),
            refine_contact=variant == "refined",
            generating_only=True,
        )
        return
    with np.load(source or ROOT / "reference_mesh.npz") as archive:
        x, t, mat, fixed, top, _ = mesh_arrays(archive, False)
        meta = json.loads(str(archive["metadata"]))
    if variant == "jitter":
        # Preserve fixed faces and the outer surface. At the flat material boundaries
        # perturb tangentially only, so the CAD, material volumes and cap area stay fixed.
        exterior = np.sort(
            np.vstack(
                [t[:, ix] for ix in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
            ),
            axis=1,
        )
        faces, count = np.unique(exterior, axis=0, return_counts=True)
        ext = faces[count == 1]
        side = ext[np.ptp(x[ext, 2], axis=1) > 1e-9]
        rng = np.random.default_rng(20261130)
        perturb = rng.uniform(-0.02, 0.02, x.shape)
        perturb[np.unique(np.r_[fixed, np.unique(side)])] = 0
        interfaces = (
            meta["silicone_mm"] + np.r_[0, np.cumsum(meta["film_thicknesses_mm"])]
        )
        for level in interfaces:
            perturb[np.isclose(x[:, 2], level), 2] = 0
        new = x + perturb
        det = lambda v: np.linalg.det(v[t[:, 1:]] - v[t[:, :1]])
        # Constrain only vertices that would invert or badly distort a tiny CAD cell.
        for _ in range(8):
            invalid = det(new) / det(x) < 0.5
            if not invalid.any():
                break
            vertices = np.unique(t[invalid])
            perturb[vertices] *= 0.5
            new = x + perturb
        assert np.min(det(new) / det(x)) >= 0.5
        x = new
        meta.update(jitter_seed=20261130, max_abs_perturb_mm=float(abs(perturb).max()))
    np.savez_compressed(
        target,
        nodes=x,
        cells=t,
        material=mat,
        fixed=fixed,
        top=top,
        metadata=json.dumps(meta),
    )


def setup(volume, folder, E, law, linear_solver, film_E=None):
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(volume) as v:
        meta = json.loads(str(v["metadata"]))
        x, t, mat, fixed, top, _ = mesh_arrays(v, False)
    cfg = json.loads((ROOT / "settings.json").read_text())
    if film_E is not None:
        if len(cfg["layers"]) != 1 or not np.isfinite(film_E) or film_E <= 0:
            raise ValueError(
                "a positive film modulus and single-film fixture are required"
            )
        cfg["layers"][0]["E_MPa"] = film_E
    cfg.update(silicone_E_MPa=E, constitutive=law, magnetic_order=1)
    cfg["mesh"].update(
        silicone_edge_mm=meta["h_silicone_mm"],
        film_edge_mm=meta["h_film_mm"],
        solver="full",
        linear_solver=linear_solver,
    )
    cfg["contact"].update(feedback=False, model="fem", mechanics_Hz=0, mu=0)
    cfg["hall"]["rate_Hz"] = 0.01
    path = folder / "settings.json"
    path.write_text(json.dumps(cfg, indent=2))
    prepare(path, folder, volume)
    root = ET.parse(folder / "press.xml")
    sensors = root.find("sensor")
    for ele in list(sensors):
        if ele.get("name").endswith(("_hall", "_gap")):
            sensors.remove(ele)
    ET.SubElement(sensors, "plugin", name="foot_hall_solverinfo", instance="foot_hall")
    root.write(folder / "flat.xml")
    geo = root.find(".//geom[@name='ground']")
    geo.set("type", "sphere")
    geo.set("size", ".0062")
    root.write(folder / "ball.xml")
    ids, film = np.unique(t[mat > 0], return_inverse=True)
    save_case(
        folder / "film.npz",
        ids=ids,
        x=x[ids],
        tet=film.reshape(-1, 4),
        layer=mat[mat > 0],
    )
    info = dict(
        nodes=len(x),
        tets=len(t),
        K_rows=3 * (len(x) - len(fixed)),
        linear_solver=linear_solver,
        E_MPa=E,
        film_E_MPa=cfg["layers"][0]["E_MPa"],
        law=law,
        film_nodes=len(ids),
        volume=str(volume.resolve()),
        material=meta,
    )
    (folder / "mesh.json").write_text(json.dumps(info, indent=2))


def pending_cases(folder, cases, yaws):
    for case in cases:
        for yaw in yaws:
            out = folder / f"{case}_yaw{yaw:g}.npz"
            if out.exists():
                continue
            with out.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not out.exists():
                    yield case, yaw, out


def solve(
    folder,
    bench,
    cases,
    yaws,
    depth_mode,
    library=None,
    force_only=False,
    predictor=False,
    cache_seeds=False,
    seed_folders=(),
    seed_coordinate="silicone",
):
    if os.environ.get("INSOLE_STUDY_WORKER") == "1":
        Path("/proc/self/oom_score_adj").write_text("900")
    library = (library or ROOT / "libinsole.so").resolve()
    library_hash = hashlib.sha256(library.read_bytes()).hexdigest()
    mujoco.mj_loadPluginLibrary(str(library))
    with np.load(folder / "coordinates.npz") as src:
        nodes = src["nodes_mm"]
        top = nodes[src["top_node_ids"]]
    with np.load(folder / "film.npz") as src:
        film = src["ids"]
    sites = bench_points(bench)
    models = {}
    for case, yaw, out in pending_cases(folder, cases, yaws):
        ball = case.isdigit()
        key = (ball, yaw)
        m = models.get(key)
        if m is None:
            path = folder / ("ball.xml" if ball else "flat.xml")
            if yaw:
                scene = ET.parse(path)
                angle = np.deg2rad(yaw) / 2
                scene.find(".//geom[@name='ground']").set(
                    "quat", f"{np.cos(angle)} 0 0 {np.sin(angle)}"
                )
                path = folder / f"ball_{case}_yaw{yaw:g}.xml"
                scene.write(path)
            m = mujoco.MjModel.from_xml_path(str(path.resolve()))
            models[key] = m
        d = mujoco.MjData(m)
        site = d.site("pcb")
        depths = (
            DEPTHS
            if depth_mode == "all" and ball
            else [0.5, 1.5, 3]
            if ball
            else FLAT_DEPTHS
            if case == "uniform"
            else [3.0]
        )
        xy = sites[int(case)] if ball else [0, 0]
        rx, ry = (
            (0, 0)
            if ball or case == "uniform"
            else map(float, case.removeprefix("tilt").split("_"))
        )
        q = np.empty(4)
        mujoco.mju_euler2Quat(q, np.deg2rad([rx, ry, 0]), "xyz")
        outputs = (
            ("wrench", "diagnostics", "solverinfo")
            if force_only
            else ("wrench", "diagnostics", "film_u", "solverinfo", "pressure")
        )
        measured = {k: [] for k in outputs}
        failure = None
        previous = None
        store = None
        seeds = []
        if cache_seeds or seed_folders:
            if not predictor or not ball or depth_mode != "all":
                raise ValueError(
                    "mechanical seed fields require a full-depth sphere predictor"
                )
            mesh_hash = json.loads((folder / "metadata.json").read_text())[
                "mesh_sha256"
            ]
            material = json.loads((folder / "mesh.json").read_text())

            def coordinate(directory, info):
                if seed_coordinate == "silicone":
                    return info["E_MPa"]
                cfg = json.loads((directory / "settings.json").read_text())
                return np.log(cfg["layers"][0]["E_MPa"] / cfg["silicone_E_MPa"])

            target_coordinate = coordinate(folder, material)
            for other in seed_folders:
                if (
                    json.loads((other / "metadata.json").read_text())["mesh_sha256"]
                    != mesh_hash
                ):
                    raise ValueError("seed mesh differs from current mechanical mesh")
                prior = json.loads((other / "mesh.json").read_text())
                source = other / f"{case}_seeds.npy"
                if prior["law"] == material["law"] and source.exists():
                    value = coordinate(other, prior)
                    if all(abs(value - used) > 1e-10 for used, _ in seeds):
                        seeds.append((value, np.load(source, mmap_mode="r")))
            seeds = sorted(seeds, key=lambda r: abs(r[0] - target_coordinate))[:2]
            if cache_seeds:
                store = np.lib.format.open_memmap(
                    folder / f"{case}_seeds.partial.npy",
                    mode="w+",
                    dtype="float32",
                    shape=(len(DEPTHS), nodes.size),
                )
        if predictor and ball:
            cells = m.numeric("insole_tets").data.reshape(-1, 5)[:, :4].astype(int)
            ref = nodes[cells]
            vol = np.linalg.det(ref[:, 1:] - ref[:, :1])
            # Single static plugin instance. Seed only nodal displacements.
            assert m.nplugin == 1
            start = int(m.plugin_stateadr[0])
            warm = d.plugin_state[start : start + nodes.size]
            last_depth = previous_depth = None
            last_reference = previous_reference = None
        for depth in np.unique(np.round(np.r_[np.arange(0.5, 3.01, 0.5), depths], 8)):
            d.qpos[:3] = [-xy[0] * 0.001, xy[1] * 0.001, 0.03]
            d.qpos[3:] = q
            d.qvel[:] = 0
            mujoco.mj_kinematics(m, d)
            if yaw:
                np.testing.assert_allclose(
                    d.geom("ground").xmat.reshape(3, 3)[:2, 0],
                    [np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))],
                    atol=1e-12,
                )
            zmin = np.min(top @ site.xmat.reshape(3, 3)[2]) + 1000 * site.xpos[2]
            d.qpos[2] -= 0.001 * (zmin + depth - (6.2 if ball else 0))
            if predictor and ball:
                current = warm.copy()
                trial = None
                idx = int(np.searchsorted(DEPTHS, depth))
                ratio = (
                    min(1.5, (depth - last_depth) / (last_depth - previous_depth))
                    if previous_depth is not None
                    else 0.0
                )
                if seeds:
                    reference = np.asarray(seeds[0][1][idx], dtype=float)
                    if len(seeds) == 2:
                        weight = np.clip(
                            (target_coordinate - seeds[0][0])
                            / (seeds[1][0] - seeds[0][0]),
                            -1.0,
                            2.0,
                        )
                        reference += weight * (seeds[1][1][idx] - reference)
                    # Predict the difference from the reference using this
                    # material's own last two converged full-mesh displacements.
                    trial = reference.copy()
                    if last_reference is not None:
                        correction = current - last_reference
                        trial += correction
                        if previous_reference is not None:
                            trial += ratio * (
                                correction - (previous - previous_reference)
                            )
                    previous_reference, last_reference = last_reference, reference
                elif previous_depth is not None:
                    trial = current + ratio * (current - previous)
                if trial is not None:
                    cell = (nodes + trial.reshape(-1, 3))[cells]
                    if np.all(np.linalg.det(cell[:, 1:] - cell[:, :1]) / vol > 1e-6):
                        warm[:] = trial
                previous, previous_depth, last_depth = current, last_depth, depth
            mujoco.mj_step(m, d)
            read = lambda name: d.sensor("foot_hall_" + name).data.copy()
            diag = read("diagnostics")
            if (
                not np.isfinite(diag).all()
                or diag[4]
                or diag[2] <= 0
                or diag[0] > 1.00001e-5
            ):
                failure = dict(depth_mm=float(depth), diagnostics=diag.tolist())
                break
            if store is not None:
                store[idx] = warm
            if depth not in depths:
                continue
            for k in measured:
                measured[k].append(
                    read("displacement").reshape(-1, 3)[film]
                    if k == "film_u"
                    else read(k)
                )
        if failure:
            out.with_suffix(".failed.json").write_text(json.dumps(failure, indent=2))
            print("failed", case, yaw, failure, flush=True)
            continue
        if store is not None:
            store.flush()
            del store
            (folder / f"{case}_seeds.partial.npy").replace(folder / f"{case}_seeds.npy")
        save_case(out, depths=depths, library_sha256=library_hash, **measured)
        print(
            case,
            yaw,
            measured["solverinfo"][-1],
            measured["wrench"][-1][:3],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("volume")
    v.add_argument("--edge", type=float, required=True)
    v.add_argument(
        "--variant",
        choices=["plain", "flat", "jitter", "rings", "flat-rings", "refined"],
        default="plain",
    )
    v.add_argument("--bench", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--source", type=Path)
    s = sub.add_parser("setup")
    s.add_argument("--volume", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--E", type=float, default=0.13)
    s.add_argument(
        "--film-E",
        type=float,
        help="Young's modulus of the single magnetic film in MPa",
    )
    s.add_argument("--law", default="log_neo_hookean")
    s.add_argument(
        "--linear-solver", choices=["auto", "direct", "iterative"], default="auto"
    )
    c = sub.add_parser("solve")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--bench", type=Path, required=True)
    c.add_argument("--cases", nargs="+", required=True)
    c.add_argument("--yaw", nargs="+", type=float, default=[0])
    c.add_argument(
        "--lib", type=Path, help="optional alternate native build of the same full FEM"
    )
    c.add_argument("--depths", choices=["all", "selected"], default="selected")
    c.add_argument(
        "--force-only",
        action="store_true",
        help="save only equilibrium diagnostics and forces for the modulus sweep",
    )
    c.add_argument(
        "--predictor",
        action="store_true",
        help="admissible secant initial guess for frictionless ball continuation",
    )
    c.add_argument(
        "--cache-seeds",
        action="store_true",
        help="cache converged displacements as initial guesses for other material trials",
    )
    c.add_argument(
        "--seed-folders",
        nargs="+",
        type=Path,
        default=(),
        help="completed material trials on the identical mesh",
    )
    c.add_argument(
        "--seed-coordinate", choices=["silicone", "log-ratio"], default="silicone"
    )
    a = p.parse_args()
    if a.command == "volume":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        make_volume(a.edge, a.variant, a.bench, a.out, a.source)
    elif a.command == "setup":
        setup(a.volume, a.out, a.E, a.law, a.linear_solver, a.film_E)
    else:
        solve(
            a.out,
            a.bench,
            a.cases,
            a.yaw,
            a.depths,
            a.lib,
            a.force_only,
            a.predictor,
            a.cache_seeds,
            a.seed_folders,
            a.seed_coordinate,
        )
