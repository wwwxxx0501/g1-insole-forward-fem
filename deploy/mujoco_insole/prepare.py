"""Build a self-contained MJCF fragment and an articulated test foot from the archived insole."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent
PLUGIN = "magnetic_skin.insole"
OUTPUTS = ("hall", "gap", "pressure", "wrench", "diagnostics", "displacement")


def finite(value, shape=None):
    a = np.asarray(value, dtype=float)
    if not np.isfinite(a).all() or (shape is not None and a.shape != shape):
        raise ValueError(f"Invalid numeric value or shape: {value}")
    return a


def mesh_arrays(src, grouped):
    if "cells" in src:
        if grouped:
            raise ValueError("This mesh stores only the generating tetrahedra")
        return src["nodes"], src["cells"], src["material"], src["fixed"], src["top"], 1
    x, conn, top = src["X"], src["conn"], src["top"]
    if grouped:
        return x, conn, np.repeat(src["parent_layer"], 6), src["fixed"], top, 6
    # mesh.py enumerates the 24 permutations of each generating tetrahedron.
    cells = conn.reshape(-1, 24, 4)[:, ::6, 0]
    used, inverse = np.unique(cells, return_inverse=True)
    cells = inverse.reshape(-1, 4)
    nodes = x[used]
    on_top = np.isclose(nodes[:, 2], nodes[:, 2].max(), rtol=0, atol=1e-9)
    faces = cells[on_top[cells].sum(1) == 3]
    faces = faces[on_top[faces]].reshape(-1, 3)
    return (
        nodes,
        cells,
        src["parent_layer"][::4],
        np.flatnonzero(np.isin(used, src["fixed"])),
        faces,
        1,
    )


def format_numbers(a):
    a = np.asarray(a)
    fmt = "%d" if np.issubdtype(a.dtype, np.integer) else "%.16g"
    return " ".join(fmt % v for v in a.ravel())


def hall_rows(settings, cfg_dir):
    h = settings["hall"]
    if h["layout"] == "pcb":
        parts = json.loads((ROOT / "geometry.json").read_text())["components"]
        chips = []
        for p in sorted(
            (p for p in parts if p["type"] == "H"), key=lambda p: int(p["ref"][1:])
        ):
            angle = np.deg2rad(p["angle_deg"]) / 2
            chips.append(
                {
                    "id": p["ref"],
                    "xyz_mm": [*p["center_mm"], h["sensitive_z_mm"]],
                    "quat_wxyz": [np.cos(angle), 0, 0, np.sin(angle)],
                }
            )
    else:
        chips = json.loads((cfg_dir / h["layout"]).read_text())
    ids, rows = [], []
    for i, chip in enumerate(chips):
        q = finite(chip["quat_wxyz"], (4,))
        if not np.isclose(q @ q, 1):
            raise ValueError("Hall orientation must be a unit quaternion")
        noise = finite(chip.get("noise_std_uT", h["noise_std_uT"]), (3,))
        if min(noise) < 0:
            raise ValueError("Negative noise")
        rows.append(
            np.r_[
                finite(chip["xyz_mm"], (3,)),
                q,
                finite(chip.get("gain_xyz", h["gain_xyz"]), (3,)),
                finite(chip.get("bias_uT", h["bias_uT"]), (3,)),
                noise,
                i / len(chips) if h["sequential"] else 0,
            ]
        )
        ids.append(chip["id"])
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique Hall IDs")
    return ids, np.array(rows)


def add_display_asset(root, nodes, tris):
    # A rigid visual reference follows the PCB; the displacement sensor supplies the live field.
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # Use the actual mesh boundary triangles, including the concave medial edge.
    vertices, face_ids = np.unique(tris, return_inverse=True)
    v = nodes[vertices].copy()
    t = face_ids.reshape(-1, 3)
    swap = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])[:, 2] < 0
    t[swap] = t[swap, ::-1]
    edges = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, first, count = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    sides = edges[first[count == 1]]
    bot = v.copy()
    bot[:, 2] = 0.0
    n = len(v)
    faces = np.vstack(
        [
            t,
            t[:, ::-1] + n,
            np.c_[sides[:, 1], sides[:, 0], sides[:, 0] + n],
            np.c_[sides[:, 1], sides[:, 0] + n, sides[:, 1] + n],
        ]
    )
    ET.SubElement(
        asset,
        "mesh",
        name="insole_display",
        vertex=format_numbers(np.vstack([v, bot]) * 0.001),
        face=format_numbers(faces),
    )


def add_instance(
    root,
    prefix,
    site,
    ground,
    sizes,
    dataset="insole",
    outputs=OUTPUTS,
    traction_offset=None,
):
    def section(name):
        s = root.find(name)
        return s if s is not None else ET.SubElement(root, name)

    ext = section("extension")
    decl = ext.find(f"plugin[@plugin='{PLUGIN}']")
    if decl is None:
        decl = ET.SubElement(ext, "plugin", plugin=PLUGIN)
    inst = ET.SubElement(decl, "instance", name=prefix)
    for k, v in {
        "dataset": dataset,
        "site": site,
        "ground": ground,
        "sizes": format_numbers(sizes),
    }.items():
        ET.SubElement(inst, "config", key=k, value=v)
    if traction_offset is not None:
        ET.SubElement(inst, "config", key="traction_offset", value=str(traction_offset))
        sz = section("size")
        sz.set(
            "nuserdata",
            str(max(int(sz.get("nuserdata", "0")), traction_offset + 3 * sizes[1])),
        )
    sensors = section("sensor")
    for name in outputs:
        ET.SubElement(sensors, "plugin", name=f"{prefix}_{name}", instance=prefix)


def mechanics_signature(cfg):
    keys = ["silicone_mm", "silicone_E_MPa", "poisson"]
    spec = {k: cfg[k] for k in keys}
    spec["constitutive"] = cfg.get("constitutive", "log_neo_hookean")
    spec["layers"] = [
        {k: l[k] for k in ("thickness_mm", "E_MPa")} for l in cfg["layers"]
    ]
    spec["mesh"] = {
        k: cfg["mesh"][k]
        for k in ("discretization", "silicone_edge_mm", "film_edge_mm")
    }
    spec["normal_N_mm3"] = cfg["contact"]["normal_N_mm3"]
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def prepare(cfg_file, out, mesh_path=None):
    s = json.loads(cfg_file.read_text())
    out.mkdir(parents=True, exist_ok=True)
    mesh, layers, c, h = s["mesh"], s["layers"], s["contact"], s["hall"]
    th = [l["thickness_mm"] for l in layers]
    if not (
        len(layers) in (1, 2)
        and min(th) > 0
        and 3 <= s["silicone_mm"] <= 7
        and all(0.5 <= mesh[k] <= 5 for k in ("silicone_edge_mm", "film_edge_mm"))
    ):
        raise ValueError("Invalid layer count, thickness or mesh sizing")
    if mesh["discretization"] not in ("generating_tets", "archive_mean_J"):
        raise ValueError("Unknown mesh mode")
    if not (
        0 < s["poisson"] < 0.5
        and s["silicone_E_MPa"] > 0
        and all(
            l["axis"] in ("x", "y")
            and l["period_mm"] > 0
            and l["Br_T"] >= 0
            and l["E_MPa"] > 0
            for l in layers
        )
    ):
        raise ValueError("Invalid material or magnetization")
    if mesh_path is None:
        wanted = (
            s["silicone_mm"],
            th,
            mesh["silicone_edge_mm"],
            mesh["film_edge_mm"],
        )
        for candidate in sorted(ROOT.glob("reference_mesh*.npz")):
            with np.load(candidate, allow_pickle=False) as src:
                meta = json.loads(str(src["metadata"]))
            if (
                meta["silicone_mm"],
                meta["film_thicknesses_mm"],
                meta["h_silicone_mm"],
                meta["h_film_mm"],
            ) == wanted:
                mesh_path = candidate
                break
        else:
            from mesh import make_mesh

            mesh_path = out / "volume_mesh.npz"
            make_mesh(
                mesh_path,
                s["silicone_mm"],
                len(th),
                th,
                mesh["silicone_edge_mm"],
                mesh["film_edge_mm"],
            )
    with np.load(mesh_path, allow_pickle=False) as src:
        meta = json.loads(str(src["metadata"]))
        if (
            meta["silicone_mm"],
            meta["film_thicknesses_mm"],
            meta["h_silicone_mm"],
            meta["h_film_mm"],
        ) != (s["silicone_mm"], th, mesh["silicone_edge_mm"], mesh["film_edge_mm"]):
            raise ValueError(
                "Requested physical geometry or spacing differs from supplied mesh"
            )
        x, t, mat, fixed, faces, group = mesh_arrays(
            src, mesh["discretization"] == "archive_mean_J"
        )
    skin, fi = np.unique(faces, return_inverse=True)
    tri = x[faces]
    area = (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        / 2
    )
    weights = np.bincount(fi.ravel(), weights=np.repeat(area / 3, 3))
    if not np.isclose(weights.sum(), meta["surface_area_mm2"]):
        raise ValueError("Top area mismatch")
    order = s["magnetic_order"]
    if not isinstance(order, int) or not 1 <= order <= 8:
        raise ValueError("magnetic_order must be 1..8")
    if order == 1:
        rule = [[0.25, 0.25, 0.25, 0.25, 1.0]]
    else:
        grid, weights1 = leggauss(order)
        grid = (grid + 1) / 2
        rule = []
        for i, a in enumerate(grid):
            for j, b in enumerate(grid):
                for k, d in enumerate(grid):
                    rule.append(
                        [
                            1 - a,
                            a * (1 - b),
                            a * b * (1 - d),
                            a * b * d,
                            0.75 * weights1[i] * weights1[j] * weights1[k] * a * a * b,
                        ]
                    )
    ids, chips = hall_rows(s, cfg_file.parent)
    modes = ["full", "grid_linear", "grid_nonlinear"]
    contact_model = c.get("model", "fem")
    feedback = bool(c["feedback"] or contact_model == "proxy")
    mode = (
        c.get("fem_solver", mesh["solver"])
        if feedback and contact_model == "fem"
        else mesh["solver"]
    )
    feedback_dt = (
        c.get("fem_timestep_s") if feedback and contact_model == "fem" else None
    )
    if feedback_dt is not None and (not np.isfinite(feedback_dt) or feedback_dt <= 0):
        raise ValueError("contact.fem_timestep_s must be positive")
    if (
        mode not in modes
        or not np.isfinite(mesh["basis_spacing_mm"])
        or mesh["basis_spacing_mm"] <= 0
    ):
        raise ValueError("Invalid FEM solver or basis spacing")
    if contact_model not in ("fem", "proxy"):
        raise ValueError("unknown contact.model")
    zeta = c.get("damping_ratio", 0.0)
    effective_kn = c.get("effective_normal_N_mm3", c["normal_N_mm3"])
    if not np.isfinite(effective_kn) or effective_kn <= 0:
        raise ValueError("effective_normal_N_mm3 must be positive")
    if not np.isfinite(zeta) or zeta < 0:
        raise ValueError("damping_ratio must be finite and nonnegative")
    damping = c.get("damping_N_s_mm3")
    if damping is None:
        damping = 2 * zeta * effective_kn / 2236
    linear_solver = ["auto", "direct", "iterative"].index(
        mesh.get("linear_solver", "auto")
    )
    cfg = finite(
        [
            group,
            s["silicone_E_MPa"],
            s["poisson"],
            c["normal_N_mm3"],
            c["tangent_N_mm3"],
            c["mu"],
            int(feedback),
            c["residual_N"],
            c["max_iterations"],
            h["rate_Hz"],
            h["seed"],
            int(h["output"] == "absolute"),
            h["resolution_uT"],
            h["saturation_uT"],
            *finite(h["background_world_uT"], (3,)),
            *finite(s["phase_origin_xy_mm"], (2,)),
            c["mechanics_Hz"],
            modes.index(mode),
            mesh["basis_spacing_mm"],
            ["log_neo_hookean", "stable_neo_hookean"].index(
                s.get("constitutive", "log_neo_hookean")
            ),
            damping if feedback else 0.0,
            int(contact_model == "proxy"),
            2 * zeta / 2236,
            *([linear_solver] if linear_solver else []),
        ]
    )
    if (
        cfg[23] < 0
        or cfg[19] < 0
        or (feedback and contact_model == "fem" and cfg[19] > 0)
        or min(cfg[[3, 4, 7, 8, 9]]) <= 0
        or cfg[5] < 0
        or min(cfg[12:14]) < 0
        or h["output"] not in ("absolute", "delta")
        or type(c["max_iterations"]) is not int
        or type(h["seed"]) is not int
        or not 0 <= h["seed"] <= 2**32 - 1
    ):
        raise ValueError("Invalid contact or Hall parameters")
    data = ET.Element("mujoco")
    custom = ET.SubElement(data, "custom")
    arrays = {
        "nodes": x,
        "tets": np.column_stack((t, mat)),
        "fixed": fixed,
        "surface": np.column_stack((skin, weights)),
        "layers": [
            [
                int(l["axis"] == "y"),
                l["thickness_mm"],
                l["period_mm"],
                l["Br_T"],
                l["phase_deg"],
                l["E_MPa"],
            ]
            for l in layers
        ],
        "chips": chips,
        "config": cfg,
        "quadrature": rule,
    }
    if contact_model == "proxy":
        path = (
            cfg_file.parent / c["proxy_file"]
            if c.get("proxy_file")
            else ROOT / "proxy.json"
        )
        proxy = json.loads(path.read_text())
        if proxy["version"] != 1 or proxy["signature"] != mechanics_signature(s):
            raise ValueError(
                "proxy fit does not match this material or mesh configuration"
            )
        if (
            proxy["mesh_sha256"]
            != hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest()
        ):
            raise ValueError("proxy fit uses a different volume mesh")
        knots = finite(proxy["knots_mm"])
        points = finite(proxy["points"])
        if (
            knots.ndim != 1
            or knots.size < 2
            or knots[0] != 0
            or np.any(np.diff(knots) <= 0)
            or points.ndim != 2
            or not 20 <= len(points) <= 60
            or points.shape[1] != 3 + knots.size
            or np.any(points[:, 3] <= 0)
            or np.any(points[:, 4:] < 0)
            or not np.isclose(points[:, 3].sum(), weights.sum(), rtol=1e-10)
        ):
            raise ValueError("invalid proxy knot, area or slope data")
        arrays.update(proxy=points, knots=knots)
    for key, value in arrays.items():
        ET.SubElement(
            custom,
            "numeric",
            name="insole_" + key,
            data=format_numbers(
                finite(value) if key in ("layers", "config") else value
            ),
        )
    ET.ElementTree(data).write(out / "insole_data.xml", encoding="utf-8")
    (out / "channel_ids.json").write_text(json.dumps(ids) + "\n")
    np.savez_compressed(
        out / "coordinates.npz",
        nodes_mm=x,
        top_node_ids=skin,
        top_triangles=faces,
        area_mm2=weights,
    )
    scene = ET.fromstring(
        '<mujoco model="insole press"><option timestep=".001" gravity="0 0 0"/><worldbody><geom name="ground" type="plane" size="1 1 .01"/><body name="foot" pos="0 0 0"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><site name="pcb" quat="0 1 0 0" size=".001"/></body></worldbody></mujoco>'
    )
    if feedback_dt is not None:
        scene.find("option").set("timestep", str(feedback_dt))
    scene.find("worldbody/body").set(
        "pos", f"0 0 {(s['silicone_mm'] + sum(th) + 1) * 0.001}"
    )
    scene.insert(0, ET.Element("include", file="insole_data.xml"))
    add_display_asset(scene, x, faces)
    ET.SubElement(
        scene.find("worldbody/body"),
        "geom",
        name="shoe_display",
        type="mesh",
        mesh="insole_display",
        quat="0 1 0 0",
        rgba=".28 .72 .65 .7",
        mass="0",
        contype="0",
        conaffinity="0",
        group="2",
    )
    auxiliary = len(points) if contact_model == "proxy" else (-1 if feedback else 0)
    dims = [len(x), len(skin), len(chips)]
    add_instance(scene, "foot_hall", "pcb", "ground", dims + [auxiliary])
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "sizes": dims,
                "auxiliary": auxiliary,
                "mesh_sha256": hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest(),
                "thickness_mm": s["silicone_mm"] + sum(th),
                "feedback": feedback,
                "contact_model": contact_model,
                "fem_timestep_s": feedback_dt,
            }
        )
    )
    ET.ElementTree(scene).write(out / "press.xml", encoding="utf-8")
    print(
        json.dumps(
            {
                "nodes": len(x),
                "tets": len(t),
                "surface_nodes": len(skin),
                "hall": len(chips),
                "area_mm2": weights.sum(),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "settings.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mesh", type=Path)
    a = p.parse_args()
    prepare(a.config, a.output, a.mesh)
