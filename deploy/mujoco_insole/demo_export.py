"""Publish both pressure meshes, the actual applied support and signed Hall readings."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil

import matplotlib.tri as mtri
from hall_export import require_demo_hall

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from prepare import hall_rows
from smoke_matrix import dump


def topology(path):
    with np.load(path) as src:
        ids = src["top_node_ids"]
        return (
            src["nodes_mm"][ids, :2],
            np.searchsorted(ids, src["top_triangles"]),
            src["area_mm2"],
        )


def shape_at(xy, tri, points):
    finder = mtri.Triangulation(xy[:, 0], xy[:, 1], tri).get_trifinder()
    cell = finder(points[:, 0], points[:, 1])
    verts = tri[cell].copy()
    edges = xy[verts[:, 1:]] - xy[verts[:, :1]]
    ab = np.linalg.solve(
        edges.transpose(0, 2, 1), (points - xy[verts[:, 0]])[:, :, None]
    )[:, :, 0]
    weights = np.column_stack((1 - ab.sum(axis=1), ab))
    return cell, verts, weights


def transfer(src, ref, values):
    x, t, area = topology(src)
    v, f, refarea = topology(ref)
    if np.array_equal(x, v) and np.array_equal(t, f):
        return values.copy(), dict(method="identity")
    # Positive degree-two quadrature of fine P1 pressure times coarse P1 hats.
    # The coarse partition of unity conserves total vertical pressure load.
    off = x[t[:, 1:]] - x[t[:, :1]]
    fa = abs(off[:, 0, 0] * off[:, 1, 1] - off[:, 0, 1] * off[:, 1, 0]) / 2
    matrix = coo_matrix((len(v), len(x))).tocsr()
    outside = 0
    maxmiss = 0.0
    for bary in np.eye(3) * 0.5 + 1 / 6:
        points = bary @ x[t]
        cell, vertex, w = shape_at(v, f, points)
        missing = cell < 0
        if missing.any():
            dist, idx = cKDTree(v).query(points[missing])
            outside += int(missing.sum())
            maxmiss = max(maxmiss, float(dist.max()))
            vertex[missing] = idx[:, None]
            w[missing] = [1, 0, 0]
        mass = fa[:, None, None] / 3 * w[:, :, None] * bary[None, None, :]
        matrix += coo_matrix(
            (
                mass.ravel(),
                (
                    np.broadcast_to(vertex[:, :, None], mass.shape).ravel(),
                    np.broadcast_to(t[:, None, :], mass.shape).ravel(),
                ),
            ),
            shape=matrix.shape,
        ).tocsr()
    # Triangles from the two tessellations can cross. Balance the positive
    # quadrature weights to reproduce constant pressures and conserve nodal load.
    matrix.data = np.maximum(matrix.data, 0)
    transpose = matrix.T.tocsr()
    col = np.ones(len(x))
    for iteration in range(50000):
        row = refarea / (matrix @ col)
        col = area / (transpose @ row)
        if iteration % 20 == 0 and abs(row * (matrix @ col) / refarea - 1).max() < 1e-9:
            break
    flat_error = float(abs(row * (matrix @ col) / refarea - 1).max())
    assert flat_error < 1e-9
    fine_load = values.reshape(-1, len(x))
    coarse = ((matrix @ (fine_load * col).T).T * (row / refarea)).reshape(
        *values.shape[:-1], len(v)
    )
    diff = coarse @ refarea - values @ area
    np.testing.assert_allclose(coarse @ refarea, values @ area, rtol=1e-10, atol=1e-8)
    return coarse, dict(
        method="area-balanced triangle quadrature on reference shape functions",
        max_constant_pressure_relative_error=flat_error,
        max_load_difference_N=float(abs(diff).max()),
        outside_quadrature_points=outside,
        max_outside_to_vertex_mm=maxmiss,
    )


def export(root, base):
    selection = json.loads((root / "trials.json").read_text())
    assert selection["status"] == "passed"
    ref = root / "smoke/observer/coordinates.npz"
    assert len(topology(ref)[0]) == 789
    for entry in selection["attempts"][-2:]:
        src = Path(entry["directory"])
        name = {"coupled": "mode3", "observer": "mode1"}[entry["mode"]]
        out = root / name
        out.mkdir(exist_ok=True)
        require_demo_hall(src)
        with np.load(src / "walk.npz") as w:
            a = {k: w[k] for k in w.files}
        nodes, _, weights = topology(src / "coordinates.npz")
        pressure = a["pressure_MPa"]
        mapped, mapping = transfer(src / "coordinates.npz", ref, pressure)
        total = pressure @ weights
        cop = np.divide(
            (pressure * weights) @ nodes,
            total[..., None],
            out=np.full(total.shape + (2,), np.nan),
            where=total[..., None] > 1e-12,
        )
        np.savez_compressed(
            out / "native_pressure.npz",
            pressure_MPa=pressure,
            area_mm2=weights,
            center_of_pressure_xy_mm=cop,
            time_s=a["time_s"],
        )
        shutil.copy2(src / "coordinates.npz", out / "native_coordinates.npz")
        shutil.copy2(ref, out / "coordinates.npz")
        a.update(
            pressure_MPa=mapped,
            area_mm2=topology(ref)[2],
            center_of_pressure_xy_mm=cop,
            native_peak_pressure_kPa=1000 * pressure.max(axis=-1),
            insole_vertical_N=a["support_vertical_N"],
        )
        if name == "mode1":
            a["support_vertical_N"] = a["native_vertical_N"].copy()
        assert a["hall_delta_uT"].shape == (300, 2, 112, 3) and mapped.shape == (
            300,
            2,
            789,
        )
        np.testing.assert_allclose(a["time_s"], np.arange(300) / 50, rtol=0, atol=1e-14)
        np.savez_compressed(out / "walk.npz", **a)
        shutil.copy2(src / "replay.npz", out / "replay.npz")
        if name == "mode3":
            shutil.copy2(src / "stability.json", out / "stability.json")
        shutil.copy2(src / "settings.json", out / "settings.json")
        cfg = json.loads((src / "settings.json").read_text())
        ids, h = hall_rows(cfg, src)
        assert ids == [f"H{i}" for i in range(1, 113)]
        dump(
            out / "chip_layout.json",
            [
                dict(id=label, xyz_mm=list(v[:3]), quat_wxyz=list(v[3:7]))
                for label, v in zip(ids, h)
            ],
        )
        with gzip.open(out / "hall.csv.gz", "wt", newline="") as ff:
            writer = csv.writer(ff)
            writer.writerow(["time_s", "foot", "channel", "Bx_uT", "By_uT", "Bz_uT"])
            for k, time in enumerate(a["time_s"]):
                for j, foot in enumerate(("left", "right")):
                    writer.writerows(
                        (f"{time:.2f}", foot, label, *vec)
                        for label, vec in zip(ids, a["hall_delta_uT"][k, j])
                    )
        rec = json.loads((src / "run.json").read_text())
        gate = json.loads((root / "smoke.json").read_text())
        rec.update(
            mesh_edge_mm=entry["edge_mm"],
            mesh_sha256=entry["mesh_sha256"],
            silicone_E_MPa=entry["silicone_E_MPa"],
            film_E_MPa=cfg["layers"][0]["E_MPa"],
            law=cfg["constitutive"],
            hall_solver="full",
            support_solver="native" if name == "mode1" else "grid_nonlinear",
            min_J=entry["min_J"],
            support_failures=entry["support_failures"],
            hall_failures=entry["hall_failures"],
            native_top_nodes=len(nodes),
            display_top_nodes=789,
            pressure_transfer=mapping,
            policy_sha256=gate["policy_sha256"],
            plugin_sha256=gate["plugin_sha256"],
            scene=str((base / "g1" / ("walk_" + src.name + ".xml")).resolve()),
        )
        dump(out / "run.json", rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    a = p.parse_args()
    export(a.out.resolve(), a.base.resolve())
