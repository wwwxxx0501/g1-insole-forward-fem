"""Convergence of physical forces, Hall quadrature and channel-group mesh errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from bench_fields import channel_groups
from lateral_diagnostic import describe
from scipy.optimize import brentq

EDGES = [5, 4, 3, 2, 1.5]
CASES = [
    *(str(i) for i in range(1, 12)),
    "uniform",
    "tilt2_0",
    "tilt-2_0",
    "tilt0_2",
    "tilt0_-2",
]


def order_from_three(h, y):
    a, b, c = y
    if (a - b) * (b - c) <= 0:
        return None
    r = (a - b) / (b - c)

    def error(p):
        # Factor out the smallest size to avoid loss of precision in h**p differences.
        return (
            np.expm1(p * np.log(h[0] / h[1])) / (-np.expm1(p * np.log(h[2] / h[1]))) - r
        )

    if error(0.02) * error(12) >= 0:
        return None
    return float(brentq(error, 0.02, 12))


def evaluate(base, output=None):
    out = output or base / "output"
    refs = {}
    with np.load(out / "bench_arrays.npz") as m:
        measured = m["hall_uT"]
        depths = m["depths"]
        xy = m["chip_xy_mm"]
    noise = json.loads((out / "repeatability.json").read_text())
    limits = noise["absolute_group_tolerance_uT"]
    metadata = {}
    quadrature = []
    curves = []
    adjacent = []
    orders = []
    lateral = {}
    missing = []
    for h in EDGES:
        sphere_forces = {}
        folder = base / "fields" / f"refined{h}"
        meta = json.loads((base / "tasks" / f"refined{h}" / "mesh.json").read_text())
        metadata[str(h)] = {
            k: meta[k]
            for k in ("nodes", "tets", "K_rows", "linear_solver", "E_MPa", "law")
        }
        metadata[str(h)]["mesh_sha256"] = json.loads(
            (base / "tasks" / f"refined{h}" / "metadata.json").read_text()
        )["mesh_sha256"]
        for case in CASES:
            path = folder / f"{case}_q4.npz"
            if not path.is_file():
                missing.append(str(path))
                continue
            with np.load(path) as d:
                y = d["hall_uT"]
                wrench = d["wrench"]
                force = wrench[:, 2]
                z = d["depths"]
                expected = (
                    [0.5, 1.5, 3.0]
                    if case.isdigit()
                    else [0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0]
                    if case == "uniform"
                    else [3.0]
                )
                np.testing.assert_allclose(z, expected, rtol=0, atol=1e-12)
                if (
                    y.shape != (len(expected), 112, 3)
                    or not np.isfinite(y).all()
                    or not np.isfinite(wrench).all()
                ):
                    raise ValueError(f"incomplete field or force in {path}")
                observed = np.unique(d["solverinfo"], axis=0)
                if (
                    len(observed) != 1
                    or observed[0, 0] != meta["K_rows"]
                    or observed[0, 1] != 1
                ):
                    raise ValueError("mismatched solver branch")
                metadata[str(h)]["observed_direct"] = True
                if case.isdigit():
                    sphere_forces[int(case)] = wrench[-1, :3].copy()
            for i, depth in enumerate(z):
                key = (case, float(depth))
                refs[h, key] = (force[i], y[i])
                amp = np.linalg.norm(y[i], axis=1)
                curves.append(
                    dict(
                        edge_mm=h,
                        case=case,
                        depth_mm=depth,
                        Fz_N=force[i],
                        peak_vector_uT=amp.max(),
                        peak_channel=f"H{amp.argmax() + 1}",
                    )
                )
            prev = prev_q = None
            for q in (1, 2, 4, 6):
                if not (folder / f"{case}_q{q}.npz").is_file():
                    missing.append(f"{folder}/{case}_q{q}.npz")
                    continue
                with np.load(folder / f"{case}_q{q}.npz") as d:
                    now = d["hall_uT"]
                    np.testing.assert_array_equal(d["depths"], z)
                    np.testing.assert_allclose(
                        d["wrench"][:, 2], force, rtol=3e-8, atol=1e-4
                    )
                    if now.shape != y.shape or not np.isfinite(now).all():
                        raise ValueError(f"incomplete order {q} for {case}")
                if prev is not None:
                    for j, depth in enumerate(z):
                        delta = now[j] - prev[j]
                        amplitude = np.linalg.norm(now[j], axis=1).max()
                        err = np.linalg.norm(delta, axis=1).max()
                        masks = channel_groups(now[j], xy)
                        quadrature.append(
                            dict(
                                edge_mm=h,
                                case=case,
                                depth_mm=depth,
                                orders=[prev_q, q],
                                max_vector_change_uT=err,
                                relative_to_peak=err / max(amplitude, 1e-14),
                                group_component_RMS_uT={
                                    k: float(np.mean(delta[ids] ** 2) ** 0.5)
                                    for k, ids in masks.items()
                                },
                            )
                        )
                prev, prev_q = now, q
        if len(sphere_forces) == 11:
            lateral[str(h)] = describe([sphere_forces[i] for i in range(1, 12)])
    all_keys = sorted({key for h, key in refs})
    for key in all_keys:
        case, depth = key
        for h0, h1 in zip(EDGES, EDGES[1:]):
            if (h0, key) not in refs or (h1, key) not in refs:
                continue
            f0, y0 = refs[h0, key]
            f1, y1 = refs[h1, key]
            delta = y1 - y0
            lab = (
                measured[int(case) - 1, np.where(np.isclose(depths, depth))[0][0]]
                if case.isdigit()
                else None
            )
            groups = channel_groups(lab if lab is not None else y1, xy)
            comparison = {}
            for name, ids in groups.items():
                err = float(np.mean(delta[ids] ** 2) ** 0.5)
                reference = float(np.mean(y1[ids] ** 2) ** 0.5)
                rel = err / max(reference, 1e-14)
                relative_limit = (
                    limits[name]
                    / max(float(np.mean(lab[ids] ** 2) ** 0.5), 3 * limits[name])
                    if lab is not None
                    else None
                )
                comparison[name] = dict(
                    component_RMS_change_uT=err,
                    relative_change=rel,
                    measured_relative_limit=relative_limit,
                    passed=bool(
                        err < limits[name]
                        and (relative_limit is None or rel < relative_limit)
                    ),
                )
            peak_error = float(
                abs(np.linalg.norm(y0, axis=1).max() - np.linalg.norm(y1, axis=1).max())
            )
            peak_tol = noise["peak_vector_tolerance_uT"]
            peak_ok = peak_error < peak_tol
            if lab is not None:
                peak_ok &= peak_error / max(
                    np.linalg.norm(y1, axis=1).max(), 1e-14
                ) < peak_tol / max(np.linalg.norm(lab, axis=1).max(), 3 * peak_tol)
            adjacent.append(
                dict(
                    peak_amplitude_change_uT=peak_error,
                    peak_passed=bool(peak_ok),
                    mesh_mm=[h0, h1],
                    case=case,
                    depth_mm=depth,
                    Fz_relative=abs(f1 - f0) / abs(f1),
                    max_vector_change_uT=float(np.linalg.norm(delta, axis=1).max()),
                    groups=comparison,
                )
            )
        if not all((h, key) in refs for h in EDGES):
            continue
        for name, seq in [
            ("Fz_N", [abs(refs[h, key][0]) for h in EDGES]),
            (
                "peak_vector_uT",
                [np.linalg.norm(refs[h, key][1], axis=1).max() for h in EDGES],
            ),
        ]:
            a = np.array(seq)
            steps = np.diff(a)
            rel = abs(steps) / np.maximum(abs(a[1:]), 1e-14)
            jumps = (steps[:-1] * steps[1:] < 0) & (np.maximum(rel[:-1], rel[1:]) > 0.2)
            orders.append(
                dict(
                    case=case,
                    depth_mm=depth,
                    observable=name,
                    apparent_order_last_three=order_from_three(EDGES[-3:], seq[-3:]),
                    nonmonotone_over_20_percent=bool(jumps.any()),
                    values=seq,
                )
            )
    last = [r for r in adjacent if r["mesh_mm"] == EDGES[-2:]]
    six = [r for r in quadrature if r["orders"] == [4, 6]]
    # Report dispersion over every load; one favourable location cannot freeze a mesh.
    checks = dict(
        complete=not missing,
        last_mesh_groups=bool(last)
        and all(
            row["peak_passed"] and all(v["passed"] for v in row["groups"].values())
            for row in last
        ),
        quadrature_4_to_6=bool(six) and max(r["relative_to_peak"] for r in six) < 0.01,
        no_large_oscillations=bool(orders)
        and not any(r["nonmonotone_over_20_percent"] for r in orders),
    )
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(
        status="unverified"
        if missing
        else "passed"
        if all(checks.values())
        else "failed",
        checks=checks,
        missing=missing,
        frozen_edge_mm=EDGES[-1] if all(checks.values()) else None,
        tested_edges_mm=EDGES,
        meshes=metadata,
        quantities=curves,
        adjacent=adjacent,
        observed_orders=orders,
        lateral_sphere_3mm=lateral,
        quadrature=quadrature,
        asymptotic_regime="supported on tested range"
        if all(checks.values())
        else "not established",
        criteria="All finest adjacent case/channel groups below one third of archived repeatability; spherical cases also require relative agreement in measured and simulated group amplitude scales. No matched uniform/tilt bench sweep exists; only absolute instrument noise scale used there.",
        mesh_family="All PCB pockets retained. Concentric surface points and volumetric resolution 0.45*h around 11 ball locations; full direct solves at every level.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    a = p.parse_args()
    r = evaluate(a.base)
    target = a.base / "output/T2.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)
    print(r["status"], r["checks"])
