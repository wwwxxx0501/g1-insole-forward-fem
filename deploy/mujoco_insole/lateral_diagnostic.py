"""Evaluate azimuth invariance, surface-mesh sensitivity, component ablation and symmetric meshing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TAGS = (
    "plain5",
    "plain4",
    "plain3",
    "jitter5",
    "flat5",
    "rings5",
    "plain5_ati",
    "plain4_ati",
    "plain3_ati",
    "jitter5_ati",
    "flat5_ati",
    "rings5_ati",
    "refined5_ati",
)


def describe(forces):
    a = np.asarray(forces)
    xy = a[:, :2]
    norm = np.linalg.norm(xy, axis=1)
    v = xy / np.maximum(norm[:, None], np.finfo(float).tiny)
    ratio = norm / abs(a[:, 2])
    return dict(
        R=float(np.linalg.norm(np.mean(v, axis=0))),
        mean_lateral_N=float(norm.mean()),
        range_lateral_to_normal=[float(ratio.min()), float(ratio.max())],
        median_lateral_to_normal=float(np.median(ratio)),
        angle_deg=np.rad2deg(np.arctan2(xy[:, 1], xy[:, 0])).tolist(),
        force_N=a.tolist(),
    )


def read_controls(tasks):
    controls = {}
    for tag in TAGS:
        for yaw in (0, 90, 180, 270) if tag == "plain5_ati" else (0,):
            forces = []
            for i in range(1, 12):
                with np.load(tasks / tag / f"{i}_yaw{yaw}.npz") as s:
                    diag = s["diagnostics"]
                    assert (
                        s["depths"][-1] == 3
                        and np.isfinite(diag).all()
                        and not np.any(diag[:, 4])
                        and np.min(diag[:, 2]) > 0
                        and np.max(diag[:, 0]) <= 1.00001e-5
                    )
                    forces.append(s["wrench"][-1, :3])
            controls[f"{tag}_yaw{yaw}"] = np.stack(forces)
    return controls


def evaluate(tasks, bench, export=None):
    with bench.open() as f:
        rows = sorted(
            (r for r in csv.DictReader(f) if float(r["target_mm"]) == 3),
            key=lambda r: int(r["point"]),
        )
    ati = describe([[float(r["local_f" + ax + "_n"]) for ax in "xyz"] for r in rows])

    if tasks.is_dir():
        controls = read_controls(tasks)
        if export is not None:
            np.savez_compressed(export, **controls)
    else:
        with np.load(tasks) as data:
            controls = dict(data)

    def read(tag, yaw=0):
        force = controls[f"{tag}_yaw{yaw}"]
        if force.shape != (11, 3) or not np.isfinite(force).all():
            raise ValueError(f"incomplete lateral forces for {tag}, yaw={yaw}")
        return force

    maps = {}
    diffs = {}

    def compare(base, v):
        diff = v[:, :2] - base[:, :2]
        dot = np.sum(v[:, :2] * base[:, :2], axis=1)
        norms = np.linalg.norm(v[:, :2], axis=1) * np.linalg.norm(base[:, :2], axis=1)
        deg = np.rad2deg(np.arccos(np.clip(dot / norms, -1, 1)))
        return dict(
            xy_vector_RMS_difference_N=float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))),
            median_direction_change_deg=float(np.median(deg)),
            direction_change_deg=deg.tolist(),
        )

    for tag in TAGS:
        forces = read(tag)
        maps[tag] = describe(forces)
        diffs[tag] = compare(
            read("plain5_ati" if tag.endswith("_ati") else "plain5"), forces
        )
    a = read("plain5_ati")
    rotation = {
        str(y): float(abs(read("plain5_ati", y) - a).max()) for y in (90, 180, 270)
    }
    jitter = diffs["jitter5_ati"]
    sensitive_to_mesh = all(
        diffs[tag][key] > jitter[key]
        for tag in ("plain4_ati", "plain3_ati")
        for key in ("xy_vector_RMS_difference_N", "median_direction_change_deg")
    )
    return dict(
        status="passed" if sensitive_to_mesh else "unverified",
        diagnosis="mesh-dependent lateral artefact demonstrated; physical transverse component unresolved"
        if sensitive_to_mesh
        else "mesh sensitivity not resolved by these controls",
        physical_transverse_validity="unverified",
        measured_ATI=ati,
        sphere_yaw_max_component_change_N=rotation,
        yaw_interpretation="The frictionless perfect sphere is rotationally invariant. Rotation cannot distinguish material asymmetry from mesh bias.",
        models=maps,
        comparisons=diffs,
        geometry_caveat="Flat versus pocketed also changes the volume discretisation. A shifted direction after ablation alone does not isolate a true component force.",
        missing="Measured common ATI-to-PCB orientation and quantified indenter tilt for directional validation.",
        improvement="Surface stencil concentric around all 11 indenters; refined variant also resolves the contact volume. R measures directional coherence, not force accuracy.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tasks", "bench", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--export-forces", type=Path)
    a = p.parse_args()
    result = evaluate(a.tasks, a.bench, a.export_forces)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
