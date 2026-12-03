"""Evaluate the six-second, static proxy, bench and same-trajectory release gates."""

import csv
import json
from pathlib import Path

import numpy as np
from replay_decoupling import compare


def pressure_accuracy(file):
    with file.open() as stream:
        rows = list(csv.DictReader(stream))
    return score_static(rows)


def score_static(rows):
    report = {}
    expected_depths = {0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0}
    groups = ["uniform", "pitch", "roll", "point"]
    if any(r["kind"] == "mixed" for r in rows):
        groups.append("mixed")
    for group in groups:
        selected = [r for r in rows if r["kind"] == group]
        expected_count = {
            "uniform": 8,
            "pitch": 48,
            "roll": 48,
            "point": 33,
            "mixed": 32,
        }[group]
        depths = {float(r["depth"]) for r in selected}
        unique = {
            (float(r["rx"]), float(r["ry"]), float(r["depth"]), int(r["site"]))
            for r in selected
        }
        coverage = len(selected) == len(unique) == expected_count
        coverage &= depths == ({1.0, 2.0, 3.0} if group == "point" else expected_depths)
        if group == "mixed":
            coverage &= {(float(r["rx"]), float(r["ry"])) for r in selected} == {
                (1, 2),
                (-1, -2),
                (4, -1),
                (-4, 1),
            }
        if group == "point":
            coverage &= {int(r["site"]) for r in selected} == set(range(1, 12))
        if group in ("pitch", "roll"):
            axis = "rx" if group == "pitch" else "ry"
            coverage &= {float(r[axis]) for r in selected} == {
                -4.0,
                -2.0,
                -1.0,
                1.0,
                2.0,
                4.0,
            }
        rec = {"cases": len(selected), "coverage": coverage}
        passed = coverage
        for field in ("Fz", "Mx", "My"):
            ref = np.array([float(r[field + "_full"]) for r in selected])
            pred = np.array([float(r[field + "_proxy"]) for r in selected])
            # All scored moments have a nonzero PCB-origin lever arm in this fixture.
            rel = np.abs(pred - ref) / np.maximum(abs(ref), np.finfo(float).tiny)
            limit = (
                (0.02 if group == "uniform" else 0.05 if group == "point" else 0.03)
                if field == "Fz"
                else None
                if group == "uniform"
                else 0.15
                if group == "point"
                else 0.1
            )
            rec[field] = dict(max_relative_error=float(rel.max()), limit=limit)
            if limit is not None:
                passed &= bool(np.all(rel <= limit))
        rec["peak_matches_or_neighbors"] = sum(
            str(r["peak_adjacent"]) == "True" for r in selected
        )
        if all("nodal_peak_adjacent" in r for r in selected):
            rec["individual_nodal_peak_matches_or_neighbors"] = sum(
                str(r["nodal_peak_adjacent"]) == "True" for r in selected
            )
        rec["pass"] = bool(passed and rec["peak_matches_or_neighbors"] == len(selected))
        report[group] = rec
    return report


def compare_gait(observer, proxy):
    def metadata(folder):
        return json.loads((folder / "run.json").read_text())

    om, pm = metadata(observer), metadata(proxy)
    with (
        np.load(observer / "walk.npz") as native,
        np.load(proxy / "walk.npz") as coupled,
    ):
        np.testing.assert_array_equal(native["time_s"], coupled["time_s"])
        t = native["time_s"]
        time_mask = t >= 1
        a = native["native_vertical_N"][time_mask]
        b = coupled["support_vertical_N"][time_mask]
        root = coupled["root_qpos"]
        diagnostics = coupled["diagnostics"]
        mean_error = abs(a.sum(1).mean() - b.sum(1).mean()) / a.sum(1).mean()
        foot_mean_error = abs(a.mean(0) - b.mean(0)) / a.mean(0)
        rmse = np.mean((b - a) ** 2, axis=0) ** 0.5

        def touchdown_times(force):
            active = force > 10
            return [
                t[time_mask][1:][active[1:, foot] & ~active[:-1, foot]].tolist()
                for foot in range(2)
            ]

        travel = float(np.linalg.norm(root[-1, :2] - root[0, :2]))
        stable = bool(
            np.isfinite(root).all()
            and root[:, 2].min() > 0.5
            and travel > 0.5
            and diagnostics[:, :, 2].min() > 0
            and (diagnostics[:, :, 4] == 0).all()
        )
        physics = (
            om["mode"] == "observer"
            and pm["mode"] == "proxy"
            and om["duration_s"] == pm["duration_s"] == 6
            and om["native_solref_s"] == pm["native_solref_s"] == 0.006
            and om["commanded_speed_m_s"] == pm["commanded_speed_m_s"]
            and om["timestep_s"] == pm["timestep_s"]
            and om["policy_Hz"] == pm["policy_Hz"]
            and not pm.get("support_only", False)
            and np.max(abs(coupled["native_vertical_N"])) == 0
        )
        from gait_events import metrics as stance_metrics

        events = stance_metrics(observer / "walk.npz", proxy / "walk.npz")
        return dict(
            stance_events=events,
            passed=bool(physics and stable and events["status"] == "passed"),
            window_start_s=1,
            samples=int(time_mask.sum()),
            physics_matched=bool(physics),
            stable_walk=stable,
            base_horizontal_travel_m=travel,
            observer_mean_per_foot_N=a.mean(0).tolist(),
            proxy_mean_per_foot_N=b.mean(0).tolist(),
            touchdown_threshold_N=10,
            observer_touchdown_s=touchdown_times(a),
            proxy_touchdown_s=touchdown_times(b),
            total_mean_relative_difference=float(mean_error),
            per_foot_mean_relative_difference=foot_mean_error.tolist(),
            RMSE_N=rmse.tolist(),
            RMSE_limits_N=[86.4, 101.1],
            mean_limit=0.1,
            legacy_unaligned_gate_passed=bool(
                stable
                and physics
                and mean_error < 0.1
                and np.all(foot_mean_error < 0.1)
                and np.all(rmse <= [86.4, 101.1])
            ),
        )


def qualify(manifest):
    raw = json.loads(manifest.read_text())
    paths = {k: manifest.parent / v for k, v in raw.items()}
    from verify import verify_stability

    support = verify_stability(paths["stability_scan"])
    with np.load(paths["coupled_walk"] / "walk.npz") as d:
        support["integrated_support_failures"] = d["diagnostics"][-1, :, 4].tolist()
        support["integrated_hall_failures"] = d["hall_diagnostics"][-1, :, 4].tolist()
        support["integrated_min_J"] = float(
            min(d["diagnostics"][:, :, 2].min(), d["hall_diagnostics"][:, :, 2].min())
        )
        support["integrated_final_base_m"] = d["root_qpos"][-1, :3].tolist()
    run = json.loads((paths["coupled_walk"] / "stability.json").read_text())
    support["integrated"] = run
    chosen = support["least_cost"]
    release_settings = json.loads((paths["coupled_walk"] / "settings.json").read_text())
    release_run = json.loads((paths["coupled_walk"] / "run.json").read_text())
    support["selected_settings_match"] = bool(
        np.isclose(release_run["timestep_s"], chosen["dt_ms"] / 1000)
        and np.isclose(release_settings["contact"]["damping_ratio"], chosen["zeta"])
        and release_settings["contact"]["model"] == "fem"
        and release_settings["contact"]["feedback"]
        and not release_run.get("support_only", False)
    )
    support["elapsed_wall_s"] = release_run["elapsed_wall_s"]
    support["passed"] = bool(
        support["selected_settings_match"]
        and run["time_s"] == 6
        and run["min_J"] > 0
        and run["failed_foot_frames"] == [0, 0]
        and support["integrated_hall_failures"] == [0, 0]
        and support["integrated_min_J"] > 0
    )
    material = json.loads(paths["constitutive"].read_text())
    from compare_forces import static_records, tilt_metrics

    curve = Path(__file__).with_name("proxy.json")
    records = static_records(curve, paths["reference_design"], range(24))
    records.extend(static_records(curve, paths["mixed_design"], range(24, 28)))
    with paths["proxy_errors"].open() as f:
        saved = list(csv.DictReader(f))
    assert len(records) == len(saved) == 169
    for actual, archived in zip(records, saved):
        assert actual["kind"] == archived["kind"] and actual["site"] == int(
            archived["site"]
        )
        assert actual["peak_full"] == int(archived["peak_full"]) and actual[
            "peak_proxy"
        ] == int(archived["peak_proxy"])
        fields = ["rx", "ry", "depth"] + [
            axis + suffix
            for suffix in ("_proxy", "_full")
            for axis in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
        ]
        np.testing.assert_allclose(
            [actual[k] for k in fields],
            [float(archived[k]) for k in fields],
            atol=1e-9,
            rtol=1e-11,
        )
    accuracy = score_static(records)
    extra = static_records(curve, paths["independent_tilts"], range(28, 32))
    assert len(extra) == 32 and {(r["rx"], r["ry"], r["depth"]) for r in extra} == {
        (x, y, depth)
        for x, y in ((2, 1), (-2, -1), (1, -4), (-1, 4))
        for depth in (0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0)
    }
    held = tilt_metrics(extra)
    archived = json.loads(paths["mixed_tilt_metrics"].read_text())
    keys = ["Fz", "Mx", "My", "peak_matches_or_neighbors", "max_abs_Fz_error_N"]
    np.testing.assert_allclose(
        [held[k] for k in keys], [archived[k] for k in keys], atol=1e-9, rtol=1e-11
    )
    held["passed"] = bool(
        held["Fz"] <= 0.03
        and held["Mx"] <= 0.10
        and held["My"] <= 0.10
        and held["peak_matches_or_neighbors"] == 32
    )
    hall = compare(paths["fem_replay"], paths["proxy_replay"])
    support_only = json.loads((paths["support_only_walk"] / "run.json").read_text())
    with (
        np.load(paths["proxy_walk"] / "walk.npz") as full_rate,
        np.load(paths["support_only_walk"] / "walk.npz") as reduced_rate,
    ):
        same_dynamics = {
            name: bool(
                np.array_equal(
                    full_rate[name].view(np.uint64), reduced_rate[name].view(np.uint64)
                )
            )
            for name in ("time_s", "root_qpos", "support_vertical_N", "wrench_PCB")
        }
    hall["gait_independent_of_Hall_sampling"] = same_dynamics
    hall["support_only_wall_s"] = support_only["elapsed_wall_s"]
    hall["passed"] = bool(
        hall["samples"] == 300
        and hall["prescribed_steps"] == 6000
        and min(hall["peak_uT"]) > 0
        and hall["min_J"] > 0
        and hall["max_failed_hall_frames"] == 0
        and hall["support_difference_N"] > 0
        and support_only["support_only"]
        and all(same_dynamics.values())
        and (hall["bit_equal"] or hall["max_abs_difference_uT"] < 1e-12)
    )
    gait = compare_gait(paths["observer_walk"], paths["proxy_walk"])
    with (
        np.load(paths["reference_poses"]) as poses,
        np.load(paths["observer_walk"] / "walk.npz") as native,
        np.load(paths["proxy_replay"]) as replay,
        np.load(paths["fem_replay"]) as coupled,
    ):
        t = replay["time_s"]
        np.testing.assert_array_equal(t, native["time_s"])
        idx = np.searchsorted(poses["time_s"], t)
        np.testing.assert_allclose(poses["time_s"][idx], t, atol=1e-12, rtol=0)
        nz = poses["pcb_rotation_world"][idx, :, 2, :]
        scored = t >= 1
        baseline = native["native_vertical_N"][scored]
        same_pose = {}
        full_fz = np.sum(nz * replay["full_wrench"][:, :, :3], axis=2)[scored]
        for wrench, label in [
            (replay["full_wrench"], "full_FEM"),
            (replay["wrench"], "proxy"),
            (coupled["wrench"], "coupled_support"),
        ]:
            fz = np.sum(nz * wrench[:, :, :3], axis=2)[scored]
            same_pose[label] = dict(
                mean_N=fz.mean(0).tolist(),
                RMSE_vs_full_FEM_N=np.sqrt(
                    np.mean((fz - full_fz) ** 2, axis=0)
                ).tolist(),
                RMSE_vs_native_N=np.sqrt(
                    np.mean((fz - baseline) ** 2, axis=0)
                ).tolist(),
            )
        gait["prescribed_native_trajectory_vertical_forces"] = same_pose
    bench = json.loads(paths["bench"].read_text())
    bench_pass = bench["repeatability_gate"] == "passed"
    statuses = dict(
        constitutive="passed" if material["passed"] else "failed",
        stability="passed" if support["passed"] else "failed",
        proxy_static="passed"
        if all(v["pass"] for v in accuracy.values())
        else "failed",
        proxy_tilt_holdout="passed" if held["passed"] else "failed",
        Hall_decoupling="passed" if hall["passed"] else "failed",
        Hall_absolute="unverified",
        gait="passed" if gait["passed"] else "failed",
        ATI_repeatability="passed" if bench_pass else bench["repeatability_gate"],
    )
    return dict(
        gates=statuses,
        passed=all(v == "passed" for v in statuses.values()),
        constitutive=material["cases"],
        stability=support,
        proxy_static=accuracy,
        proxy_tilt_holdout=held,
        decoupling=hall,
        gait=gait,
        bench=bench,
    )
