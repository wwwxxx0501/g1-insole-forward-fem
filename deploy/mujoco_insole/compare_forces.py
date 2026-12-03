"""Export same-pose static force comparisons and out-of-fit combined tilt checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import distance
from fit_proxy import hat_slopes
from prepare import mechanics_signature


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def static_records(fit_file, directory, groups):
    model = json.loads(fit_file.read_text())
    settings = json.loads((directory / "settings.json").read_text())
    if (
        settings["mesh"]["solver"] != "full"
        or mechanics_signature(settings) != model["signature"]
    ):
        raise ValueError("reference cases require the matching full nonlinear FEM")
    points = np.asarray(model["points"])
    knots = np.asarray(model["knots_mm"])
    with np.load(directory / "coordinates.npz") as src:
        ids = src["top_node_ids"]
        top = src["nodes_mm"][ids]
        area = src["area_mm2"]
        tris = np.searchsorted(ids, src["top_triangles"])
    assign = distance.cdist(top, points[:, :3]).argmin(1)
    np.testing.assert_allclose(
        np.bincount(assign, weights=area, minlength=len(points)),
        points[:, 3],
        atol=1e-10,
        rtol=1e-12,
    )
    neighbors = np.eye(len(points), dtype=bool)
    for a, b, c in assign[tris]:
        for i, j in ((a, b), (a, c), (b, c)):
            neighbors[i, j] = neighbors[j, i] = True
    rows = []
    for group in groups:
        path = directory / f"group_{group:02d}.npz"
        with np.load(path) as data:
            diag = data["diagnostics"]
            if (
                (diag[:, 4] != 0).any()
                or not np.isfinite(diag).all()
                or diag[:, 2].min() <= 0
            ):
                raise ValueError(f"Unconverged FEM reference in {path}")
            for j, depth in enumerate(data["depths"]):
                R = data["R"][j]
                x = points[:, :3] @ R.T + data["translation_mm"][j]
                radius = float(data["sphere_mm"])
                if radius:
                    length = np.linalg.norm(x, axis=1)
                    penetration = radius - length
                    normals = (x / length[:, None]) @ R
                else:
                    penetration = -x[:, 2]
                    normals = R[2]
                p = np.sum(hat_slopes(penetration, knots) * points[:, 4:], axis=1)
                force = (p * points[:, 3])[:, None] * normals
                wrench = np.r_[
                    force.sum(0), np.cross(points[:, :3], force).sum(0) * 0.001
                ]
                ref = data["wrench"][j]
                pressure = (
                    np.bincount(assign, weights=area * data["pressure_MPa"][j])
                    / points[:, 3]
                )
                row = dict(
                    kind=str(data["kind"]),
                    site=int(data["site"]),
                    rx=float(data["rx"]),
                    ry=float(data["ry"]),
                    depth=float(depth),
                )
                for k, name in enumerate(["Fx", "Fy", "Fz", "Mx", "My", "Mz"]):
                    row[name + "_full"] = ref[k]
                    row[name + "_proxy"] = wrench[k]
                row["peak_full"] = int(pressure.argmax())
                row["peak_proxy"] = int(p.argmax())
                row["peak_full_nodal_patch"] = int(
                    assign[data["pressure_MPa"][j].argmax()]
                )
                row["peak_adjacent"] = bool(neighbors[p.argmax(), pressure.argmax()])
                row["nodal_peak_adjacent"] = bool(
                    neighbors[p.argmax(), row["peak_full_nodal_patch"]]
                )
                rows.append(row)
    return rows


def mixed_checks(fit_file, directory, output):
    groups = [
        int(p.stem.split("_")[-1])
        for p in sorted(directory.glob("group_*.npz"))
        if int(p.stem.split("_")[-1]) >= 24
    ]
    rows = static_records(fit_file, directory, groups)
    if len(rows) != 32:
        raise ValueError(f"Expected 32 combined-axis holdout cases, found {len(rows)}")
    write_rows(output / "mixed_tilt_errors.csv", rows)
    return tilt_metrics(rows)


def tilt_metrics(rows):
    result = {
        k: float(
            max(abs((r[k + "_proxy"] - r[k + "_full"]) / r[k + "_full"]) for r in rows)
        )
        for k in ("Fz", "Mx", "My")
    }
    result["peak_matches_or_neighbors"] = sum(r["peak_adjacent"] for r in rows)
    result["individual_nodal_peak_matches_or_neighbors"] = sum(
        r["nodal_peak_adjacent"] for r in rows
    )
    result["worst_Fz_case"] = max(
        rows, key=lambda r: abs((r["Fz_proxy"] - r["Fz_full"]) / r["Fz_full"])
    )
    result["max_abs_Fz_error_N"] = max(abs(r["Fz_proxy"] - r["Fz_full"]) for r in rows)
    return result


def three_way(static, bench, output):
    with static.open() as f:
        design = list(csv.DictReader(f))
    with bench.open() as f:
        measurements = {
            (int(r["point"]), float(r["target_mm"])): r for r in csv.DictReader(f)
        }
    rows = []
    for r in design:
        if r["kind"] != "point":
            continue
        measurement = measurements[int(r["site"]), float(r["depth"])]
        result = {"point": r["site"], "depth_mm": r["depth"]}
        for axis in "xyz":
            key = "F" + axis
            result["ATI_" + key + "_N"] = float(measurement["local_f" + axis + "_n"])
            result["full_PCB_" + key + "_N"] = float(r[key + "_full"])
            result["proxy_PCB_" + key + "_N"] = float(r[key + "_proxy"])
        result["proxy_minus_full_Fz_N"] = (
            result["proxy_PCB_Fz_N"] - result["full_PCB_Fz_N"]
        )
        result["full_minus_ATI_Fz_N"] = result["full_PCB_Fz_N"] - result["ATI_Fz_N"]
        result["proxy_minus_ATI_Fz_N"] = result["proxy_PCB_Fz_N"] - result["ATI_Fz_N"]
        rows.append(result)
    if len(rows) != 33:
        raise ValueError("incomplete forefoot comparison")
    write_rows(output / "three_way_forces.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "mixed", "static", "bench", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    metrics = mixed_checks(a.fit, a.mixed, a.out)
    three_way(a.static, a.bench, a.out)
    (a.out / "mixed_tilt_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)
