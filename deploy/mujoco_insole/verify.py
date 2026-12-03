"""End-to-end checks on the actual shared library, generated MJCF and optional G1."""

import argparse
import copy
import csv
import hashlib
import json
import platform
import socket
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from mount import mounting
from prepare import ROOT, add_instance, prepare


def model_at(path):
    m = mujoco.MjModel.from_xml_path(str(path.resolve()))
    return m, mujoco.MjData(m)


def value(d, key, foot="foot_hall"):
    return d.sensor(foot + "_" + key).data.copy()


def prepare_case(directory, s, extra=None):
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "settings.json"
    config.write_text(json.dumps(s))
    prepare(config, directory)
    if extra:
        path = directory / "press.xml"
        root = ET.parse(path).getroot()
        extra(root)
        ET.ElementTree(root).write(path, encoding="utf-8")
    return model_at(directory / "press.xml")


def independent_field(model, displacement):
    # Independent NumPy Duffy integration in mm, using the compiled geometry.
    def numeric(k, w):
        return model.numeric("insole_" + k).data.reshape(-1, w)

    x = numeric("nodes", 3)
    cells = numeric("tets", 5).astype(int)
    layers = numeric("layers", 6)
    rule = numeric("quadrature", 5)
    chips = numeric("chips", 17)
    origin = model.numeric("insole_config").data[17:19]
    ans = np.zeros((len(chips), 3))
    for layer, (axis, _, period, br, phase, _) in enumerate(layers, 1):
        ids = cells[cells[:, 4] == layer, :4]
        ref = x[ids]
        cur = (x + displacement)[ids]
        edges = ref[:, 1:] - ref[:, :1]
        F = np.linalg.solve(edges, cur[:, 1:] - cur[:, :1]).transpose(0, 2, 1)
        for *b, w in rule:
            pos = np.einsum("i,eij->ej", b, cur)
            v = np.einsum("i,ei->e", b, ref[:, :, int(axis)])
            phi = 2 * np.pi * (v - origin[int(axis)]) / period + np.deg2rad(phase)
            direction = np.zeros_like(pos)
            direction[:, int(axis)] = np.sin(phi)
            direction[:, 2] = np.cos(phi)
            moments = np.einsum("eij,ej->ei", F, direction)
            moments *= (np.abs(np.linalg.det(edges)) / 6 * w * br * 1e6 / (4 * np.pi))[
                :, None
            ]
            for j, chip in enumerate(chips):
                r = chip[:3] - pos
                r2 = (r * r).sum(1)
                field = (
                    (3 * (r * moments).sum(1)[:, None] * r / r2[:, None] - moments)
                    / r2[:, None] ** 1.5
                ).sum(0)
                R = np.empty(9)
                mujoco.mju_quat2Mat(R, chip[3:7])
                ans[j] += R.reshape(3, 3).T @ field
    return ans


def run(work, g1=None, archive=False):
    base = json.loads((ROOT / "settings.json").read_text())
    m, d = prepare_case(work / "single", base)
    coords = np.load(work / "single/coordinates.npz")
    top = coords["top_node_ids"]
    area = coords["area_mm2"]
    mujoco.mj_forward(m, d)
    assert value(d, "hall").shape == (336,) and np.all(value(d, "hall") == 0)
    assert np.allclose(value(d, "gap"), 1)
    initial = d.qpos.copy()
    d.qpos[:3] += [0.04, -0.06, 0.08]
    d.qpos[3:] = [np.cos(0.15), np.sin(0.15), 0, 0]
    mujoco.mj_forward(m, d)
    assert np.all(value(d, "hall") == 0) and np.all(value(d, "wrench") == 0)
    d.qpos[:] = initial
    d.qpos[2] = 0.00735
    t = time.perf_counter()
    mujoco.mj_forward(m, d)
    latency = time.perf_counter() - t
    gap, p, u, w = (value(d, k) for k in ("gap", "pressure", "displacement", "wrench"))
    u = u.reshape(-1, 3)
    reconstructed = 7.35 - (coords["nodes_mm"][top, 2] + u[top, 2])
    np.testing.assert_allclose(gap, reconstructed, rtol=0, atol=2e-12)
    np.testing.assert_allclose(
        p, base["contact"]["normal_N_mm3"] * np.maximum(-gap, 0), rtol=0, atol=2e-12
    )
    np.testing.assert_allclose(-w[2], p @ area, rtol=1e-11)
    assert (
        value(d, "diagnostics")[0] < 1e-5
        and value(d, "diagnostics")[2] > 0
        and np.max(np.abs(value(d, "hall"))) > 0
    )
    loaded = value(d, "hall")
    for name in ("hall", "wrench", "displacement"):
        old = value(d, name)
        mujoco.mj_forward(m, d)
        np.testing.assert_array_equal(old, value(d, name))
    mujoco.mj_step(m, d)
    d.qpos[0] += 0.00002
    mujoco.mj_forward(m, d)
    shear = value(d, "wrench")[0]
    assert (
        shear < 0
        and abs(shear) <= base["contact"]["mu"] * abs(value(d, "wrench")[2]) + 1e-8
    )
    np.testing.assert_array_equal(value(d, "hall"), loaded)
    # Copy must preserve sampled signal and path-dependent friction.
    other = copy.copy(d)
    mujoco.mj_forward(m, other)
    np.testing.assert_allclose(value(d, "wrench"), value(other, "wrench"), atol=1e-8)
    d.qpos[2] = 0.009
    d.time = 0.101
    mujoco.mj_forward(m, d)
    assert np.all(value(d, "hall") == 0) and np.all(value(d, "wrench") == 0)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    assert np.all(value(d, "hall") == 0) and np.allclose(value(d, "gap"), 1)
    report = {
        "host": socket.gethostname(),
        "machine": platform.machine(),
        "mujoco": mujoco.__version__,
        "default_nodes": len(u),
        "surface_nodes": len(top),
        "gap_max_abs_error_mm": float(np.max(abs(gap - reconstructed))),
        "pressure_max_abs_error_MPa": float(
            np.max(abs(p - base["contact"]["normal_N_mm3"] * np.maximum(-gap, 0)))
        ),
        "normal_resultant_relative_error": float(abs(-w[2] - p @ area) / abs(w[2])),
        "force_N": -w[2],
        "one_foot_cold_loaded_s": latency,
        "peak_delta_uT": float(np.max(np.abs(loaded))),
        "shear_N": shear,
    }

    # Deliberately request an impossible linearized compression. The fallback
    # must publish the last converged field, count the failure once, and reset.
    limited = copy.deepcopy(base)
    limited["mesh"]["solver"] = "grid_linear"
    fail_model, fail_data = prepare_case(work / "failed_frame", limited)
    fail_data.qpos[2] = 0.00735
    mujoco.mj_step(fail_model, fail_data)
    accepted = value(fail_data, "displacement").copy()
    fail_data.qpos[2] = -0.02
    for _ in range(2):
        mujoco.mj_forward(fail_model, fail_data)
        diag = value(fail_data, "diagnostics")
        assert diag[4] == 1 and diag[2] > 0 and diag[5] > 1
        np.testing.assert_array_equal(value(fail_data, "displacement"), accepted)
    mujoco.mj_step(fail_model, fail_data)
    retry = copy.copy(fail_data)
    for data in (fail_data, retry):
        data.qpos[2] = 0.02
        mujoco.mj_forward(fail_model, data)
        assert value(data, "diagnostics")[4] == 1 and np.all(
            value(data, "pressure") == 0
        )
        mujoco.mj_resetData(fail_model, data)
        mujoco.mj_forward(fail_model, data)
        assert value(data, "diagnostics")[4] == 0
    report["failed_frame_hold_copy_reset"] = True

    # The exact distributed tractions of the first solve must reproduce its deformation.
    def prescribed(root):
        root.remove(root.find("extension"))
        root.remove(root.find("sensor"))
        add_instance(
            root,
            "foot_hall",
            "pcb",
            "ground",
            [len(u), len(top), 112],
            traction_offset=0,
        )

    path = work / "single/traction.xml"
    root = ET.parse(work / "single/press.xml").getroot()
    prescribed(root)
    ET.ElementTree(root).write(path)
    mt, dt = model_at(path)
    dt.userdata.reshape(-1, 3)[:, 2] = -p
    mujoco.mj_forward(mt, dt)
    err = np.max(np.abs(value(dt, "displacement").reshape(-1, 3) - u))
    assert err < 0.001 and np.isclose(value(dt, "wrench")[2], w[2])
    report["traction_replay_max_mm"] = err

    # Nondefault geometry, both film directions, strength, phase and per-chip axes.
    s = copy.deepcopy(base)
    s["silicone_mm"] = 5
    s["layers"] = [
        dict(base["layers"][0], axis="y", thickness_mm=0.3, phase_deg=37),
        dict(
            base["layers"][0],
            axis="x",
            thickness_mm=0.45,
            period_mm=8,
            Br_T=0.006,
            phase_deg=-42,
        ),
    ]
    s["hall"].update(
        layout="chips.json",
        output="absolute",
        background_world_uT=[0, 0, 45],
        rate_Hz=100,
    )
    case = work / "double"
    case.mkdir(parents=True, exist_ok=True)
    (case / "chips.json").write_text(
        json.dumps(
            [
                {"id": "A", "xyz_mm": [49, -51, 0.4], "quat_wxyz": [1, 0, 0, 0]},
                {
                    "id": "B",
                    "xyz_mm": [39, -61, 0.6],
                    "quat_wxyz": [0.5, 0.5, 0.5, 0.5],
                },
            ]
        )
    )
    md, dd = prepare_case(case, s)
    dd.qpos[2] = 0.00572
    mujoco.mj_forward(md, dd)
    ud = value(dd, "displacement").reshape(-1, 3)
    # PCB world Z is inverted in this demonstration. Apply chip-specific rotation too.
    expected = independent_field(md, ud)
    for i, chip in enumerate(md.numeric("insole_chips").data.reshape(-1, 17)):
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, chip[3:7])
        expected[i] += R.reshape(3, 3).T @ [0, 0, -45]
    np.testing.assert_allclose(value(dd, "hall").reshape(-1, 3), expected, atol=1e-8)
    report["double_field_max_error_uT"] = float(
        np.max(abs(value(dd, "hall").reshape(-1, 3) - expected))
    )

    assert report["double_field_max_error_uT"] < 1e-10

    # Feedback is applied once, with no native shoe/ground collision in the fixture.
    s = copy.deepcopy(base)
    s["contact"].update(feedback=True, fem_solver="full")
    mf, df = prepare_case(work / "feedback", s)
    df.qpos[2] = 0.00735
    mujoco.mj_forward(mf, df)
    assert (
        np.all(value(df, "diagnostics")[4:] >= 0) and value(df, "diagnostics")[4] == 0
    )
    assert df.ncon == 0 and df.qfrc_passive[2] > 0
    np.testing.assert_allclose(df.qfrc_passive[2], -value(df, "wrench")[2])
    before = df.qfrc_passive.copy()
    mujoco.mj_forward(mf, df)
    np.testing.assert_allclose(df.qfrc_passive, before)
    mujoco.mj_step(mf, df)
    assert df.qvel[2] > 0
    report["feedback_after_step_m_s"] = float(df.qvel[2])

    # Repeated evaluations within a physics step see the original rigid
    # normal speed, even if a velocity-stage caller perturbs qvel.
    mujoco.mj_resetData(mf, df)
    df.qpos[2] = 0.00735
    mujoco.mj_forward(mf, df)
    first = value(df, "wrench")
    df.qvel[2] = -0.002
    mujoco.mj_forward(mf, df)
    np.testing.assert_array_equal(first, value(df, "wrench"))
    mujoco.mj_step(mf, df)
    df.qpos[2] = 0.00735
    df.qvel[:] = 0
    df.qvel[2] = -0.002
    mujoco.mj_forward(mf, df)
    assert abs(value(df, "wrench")[2] - first[2]) > 1e-8
    report["velocity_frozen_until_advance"] = True

    # Synchronous baseline, rotated plane, reproducible sequential electronics and
    # warm-state serialization halfway through a multi-rate mechanics interval.
    aux = copy.deepcopy(base)
    aux["hall"].update(
        rate_Hz=100, sequential=True, noise_std_uT=[0.1, 0.2, 0.3], seed=45
    )
    aux["mesh"]["solver"] = "grid_nonlinear"
    aux["contact"]["mechanics_Hz"] = 50
    ma, da = prepare_case(work / "scan", aux)
    da.qpos[2] = 0.00737
    mujoco.mj_step(ma, da)
    first = value(da, "hall").reshape(-1, 3)
    assert np.linalg.norm(first[0]) > 0 and np.all(first[1:] == 0)
    da.qpos[2] = 0.009
    da.time = 0.005
    mujoco.mj_step(ma, da)
    partial = value(da, "hall").reshape(-1, 3)
    assert np.any(partial[1:56]) and np.all(partial[57:] == 0)
    assert np.max(value(da, "pressure")) > 0  # held until the 20 ms mechanics sample
    statekey = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(ma, statekey))
    mujoco.mj_getState(ma, da, state, statekey)
    db = mujoco.MjData(ma)
    mujoco.mj_setState(ma, db, state, statekey)
    mujoco.mj_forward(ma, da)
    mujoco.mj_forward(ma, db)
    for k in ("hall", "pressure", "gap", "wrench", "displacement"):
        np.testing.assert_array_equal(value(da, k), value(db, k))
    mujoco.mj_resetData(ma, da)
    da.qpos[2] = 0.00737
    mujoco.mj_step(ma, da)
    np.testing.assert_array_equal(value(da, "hall").reshape(-1, 3), first)
    # A sloped ground is expressed in the geom's own +Z frame.
    root = ET.parse(work / "single/press.xml").getroot()
    root.find("worldbody/geom").set("quat", "0.999999875 0.000499999979 0 0")
    slope = work / "single/slope.xml"
    ET.ElementTree(root).write(slope)
    ms, ds = model_at(slope)
    mujoco.mj_forward(ms, ds)
    R = ds.site("pcb").xmat.reshape(3, 3)
    plane = ds.geom("ground")
    pos = (
        coords["nodes_mm"][top] + value(ds, "displacement").reshape(-1, 3)[top]
    ) @ R.T + 1000 * ds.site("pcb").xpos
    np.testing.assert_allclose(
        value(ds, "gap"),
        (pos - 1000 * plane.xpos) @ plane.xmat.reshape(3, 3)[:, 2],
        atol=1e-10,
    )
    report["scan_reset_restore_slope_checked"] = True
    centers = []
    for angle in (-0.025, 0.025):
        mujoco.mj_resetData(m, d)
        d.qpos[3:] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
        d.qpos[2] = 0.03
        mujoco.mj_forward(m, d)
        d.qpos[2] -= (value(d, "gap").min() + 0.05) * 0.001
        mujoco.mj_forward(m, d)
        weights = area * value(d, "pressure")
        centers.append(float(np.average(coords["nodes_mm"][top, 1], weights=weights)))
    assert abs(centers[1] - centers[0]) > 150
    report["heel_to_toe_pressure_centers_pcb_y_mm"] = centers
    # Release small fixtures before assembling the 748,896-element archive.
    del (
        m,
        d,
        other,
        ms,
        ds,
        mt,
        dt,
        fail_model,
        fail_data,
        retry,
        data,
        md,
        dd,
        mf,
        df,
        ma,
        da,
        db,
        chip,
    )
    if archive:
        report["archive"] = verify_archive(work, base)
    if g1:
        reference, trace = g1_trial(base, work, g1, "full")
        fast, approx = g1_trial(base, work, g1, "grid_linear")
        error = approx - trace
        fast["Hall_error_vs_full_uT"] = {
            "max": float(np.max(np.abs(error))),
            "rms": float(np.sqrt(np.mean(error**2))),
            "p95": float(np.percentile(np.abs(error), 95)),
            "relative_L2": float(np.linalg.norm(error) / np.linalg.norm(trace)),
        }
        report["g1_full"] = reference
        report["g1_grid_linear"] = fast
        dest = g1.with_name("insole_feedback.xml")
        mounting(
            g1,
            work / "feedback",
            dest,
            json.loads((ROOT / "g1_mounts.json").read_text()),
            add_ground=True,
            lift=0.03,
        )
        mg, dg = model_at(dest)
        mg.opt.timestep = 0.0005
        mujoco.mj_forward(mg, dg)
        dg.qpos[2] -= (value(dg, "gap", "left_insole").min() + 0.01) * 0.001
        for i in range(mg.nu):
            j = mg.actuator_trnid[i, 0]
            if j >= 0:
                dg.ctrl[i] = dg.qpos[mg.jnt_qposadr[j]]
        loads = []
        for _ in range(16):
            mujoco.mj_step(mg, dg)
            assert dg.ncon == 0 and np.isfinite(dg.qvel).all()
            loads.append(
                [-value(dg, "wrench", f + "_insole")[2] for f in ("left", "right")]
            )
        assert np.min(np.max(loads, axis=0)) > 0
        report["g1_two_way"] = {
            "free_steps": 16,
            "timestep_s": 0.0005,
            "native_contacts": 0,
            "last_normal_N": loads[-1],
            "last_base_vz_m_s": dg.qvel[2],
        }
    return report


def verify_archive(work, base):
    config = copy.deepcopy(base)
    config["mesh"]["discretization"] = "archive_mean_J"
    ma, da = prepare_case(work / "archive", config)
    da.qpos[2] = 0.03
    da.qpos[3:] = [np.cos(0.025), np.sin(0.025), 0, 0]
    mujoco.mj_forward(ma, da)
    da.qpos[2] -= (value(da, "gap").min() + 0.001) * 0.001
    clock = time.perf_counter()
    mujoco.mj_forward(ma, da)
    diag = value(da, "diagnostics")
    assert diag[3] > 0 and diag[0] < config["contact"]["residual_N"] and diag[2] > 0
    return {
        "nodes": len(value(da, "displacement")) // 3,
        "tets": ma.numeric("insole_tets").data.size // 5,
        "max_reference_interference_mm": 0.001,
        "solve_s": time.perf_counter() - clock,
        "diagnostics": diag.tolist(),
        "force_N": np.linalg.norm(value(da, "wrench")[:3]),
    }


def g1_trial(base, work, g1, mode):
    s = copy.deepcopy(base)
    s["contact"]["mechanics_Hz"] = 10
    s["mesh"]["solver"] = mode
    case = work / ("g1_" + mode)
    prepare_case(case, s)
    dest = g1.with_name("insole_" + mode + ".xml")
    mounts = json.loads((ROOT / "g1_mounts.json").read_text())
    mounting(g1, case, dest, mounts, add_ground=True, lift=0.03)
    m, d = model_at(dest)
    m.opt.timestep = 0.001
    mujoco.mj_forward(m, d)
    feet = ("left_insole", "right_insole")
    ground_gap = min(value(d, "gap", foot).min() for foot in feet)
    initial = d.qpos.copy()
    initial[2] -= (ground_gap + 0.018) * 0.001
    frames = []
    timestamps = []
    latencies = []
    start = time.perf_counter()
    for j in range(1000):
        d.qpos[:] = initial
        d.qpos[2] += 0.000022 * np.sin(2 * np.pi * j / 1000)
        angle = 0.0002 * np.sin(2 * np.pi * j / 1000)
        d.qpos[3:7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        d.qvel[:] = 0
        clock = time.perf_counter()
        mujoco.mj_step(m, d)
        if j % 100 == 0:
            latencies.append(time.perf_counter() - clock)
            frames.append([value(d, "hall", foot) for foot in feet])
            timestamps.append(j * 0.001)
    elapsed = time.perf_counter() - start
    # Moving a single ankle must change that shoe independently.
    mujoco.mj_resetData(m, d)
    d.qpos[:] = initial
    ankle = m.joint("left_ankle_pitch_joint").qposadr[0]
    d.qpos[ankle] += 0.0005
    mujoco.mj_forward(m, d)
    assert np.max(np.abs(value(d, "gap", feet[0]) - value(d, "gap", feet[1]))) > 0.001
    trace = np.asarray(frames)
    assert m.nplugin == 2 and np.all(np.max(np.abs(trace), axis=(0, 2)) > 0)
    np.savez_compressed(
        case / "rollout.npz",
        time_s=timestamps,
        hall_uT=trace,
        both_foot_sample_step_s=latencies,
    )
    return {
        "nq": m.nq,
        "instances": m.nplugin,
        "steps": 1000,
        "sim_s": 1,
        "wall_s": elapsed,
        "realtime_factor": 1 / elapsed,
        "peak_abs_uT": np.max(np.abs(trace), axis=(0, 2)).tolist(),
        "sample_step_p95_ms": 1000 * np.percentile(latencies, 95),
        "sample_step_max_ms": 1000 * max(latencies),
        "control": "prescribed base; 1 ms dynamics, 10 Hz mechanics and Hall, no gait controller",
    }, trace


def verify_proxy_native(work):
    settings = json.loads((ROOT / "settings.json").read_text())
    settings["contact"].update(model="proxy", feedback=True, mechanics_Hz=0)
    m, d = prepare_case(work / "proxy_native", settings)
    points = m.numeric("insole_proxy").data
    knots = m.numeric("insole_knots").data
    rows = points.reshape(-1, len(knots) + 3)
    # Fixed plane, no slip or damping: compare the C++ wrench against
    # independently integrated per-patch pressures, including a tilted pose.
    worst = 0.0
    for tilt, depth in [(0, 0.1), (0, 2.0), (0.015, 0.3), (-0.027, 0.6)]:
        mujoco.mj_resetData(m, d)
        d.qpos[3:] = [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]
        d.qpos[2] = 0.03
        mujoco.mj_kinematics(m, d)
        R = d.site("pcb").xmat.reshape(3, 3).copy()
        d.qpos[2] = -((rows[:, :3] @ R[2]).min() + depth) * 0.001
        mujoco.mj_forward(m, d)
        delta = np.maximum(0, -1000 * d.site("pcb").xpos[2] - rows[:, :3] @ R[2])
        intervals = np.minimum(
            np.maximum(0.0, delta[:, None] - knots[:-1]),
            np.r_[np.diff(knots)[:-1], np.inf],
        )
        force = R[2] * ((rows[:, 4:] * intervals).sum(1) * rows[:, 3])[:, None]
        expected = np.r_[force.sum(0), 0.001 * np.cross(rows[:, :3], force).sum(0)]
        actual = value(d, "wrench")
        np.testing.assert_allclose(actual, expected, atol=5e-8, rtol=1e-11)
        worst = max(worst, float(np.max(abs(actual - expected))))
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.0072
    mujoco.mj_step(m, d)
    d.qpos[2] = 0.0072
    d.qvel[:] = 0.0
    d.qpos[0] += 0.00004
    statekey = mujoco.mjtState.mjSTATE_INTEGRATION
    snapshot = np.empty(mujoco.mj_stateSize(m, statekey))
    mujoco.mj_getState(m, d, snapshot, statekey)
    mujoco.mj_forward(m, d)
    expected = value(d, "wrench").copy()
    assert abs(expected[0]) > 1e-4
    clone = copy.copy(d)
    mujoco.mj_forward(m, clone)
    np.testing.assert_array_equal(expected, value(clone, "wrench"))
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    np.testing.assert_array_equal(value(d, "wrench"), np.zeros(6))
    mujoco.mj_setState(m, d, snapshot, statekey)
    mujoco.mj_forward(m, d)
    np.testing.assert_array_equal(expected, value(d, "wrench"))
    changed = copy.deepcopy(settings)
    changed["silicone_E_MPa"] *= 1.5
    try:
        prepare_case(work / "mismatched_proxy", changed)
    except ValueError as exc:
        if "does not match" not in str(exc):
            raise
    else:
        raise AssertionError("accepted proxy fitted to a different material")
    return dict(
        plane_wrench_max_abs_difference=worst,
        shear_N=float(expected[0]),
        reset_copy_snapshot_and_material_signature=True,
    )


def verify_stability(directory):
    with (directory / "stability.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (dt, zeta) for dt in (0.25, 0.5, 1.0) for zeta in (0.1, 0.3, 0.5, 0.7, 0.9)
    }
    assert (
        len(rows) == 15
        and {(float(r["dt_ms"]), float(r["zeta"])) for r in rows} == expected
    )
    good = []
    for row in rows:
        dt, zeta = float(row["dt_ms"]), float(row["zeta"])
        if row["stable"] != "True":
            continue
        case = directory / f"dt{dt:g}_z{zeta:g}"
        metrics = json.loads((case / "stability.json").read_text())
        config = json.loads((case / "settings.json").read_text())
        run = json.loads((case / "run.json").read_text())
        assert (
            np.isclose(metrics["time_s"], 6) and metrics["first_failed_frame_s"] is None
        )
        assert metrics["failed_foot_frames"] == [0, 0] and metrics["min_J"] > 0
        assert (
            config["contact"]["feedback"] and config["mesh"]["solver"] != "grid_linear"
        )
        assert np.isclose(run["timestep_s"], dt / 1000) and np.isclose(
            config["contact"]["damping_ratio"], zeta
        )
        with np.load(case / "walk.npz") as d:
            assert np.isfinite(d["root_qpos"]).all() and np.all(
                d["root_qpos"][:, 2] > 0.5
            )
            assert np.max(abs(d["native_vertical_N"])) == 0
            assert np.all(d["diagnostics"][:, :, 4] == 0) and np.all(
                d["diagnostics"][:, :, 2] > 0
            )
            assert d["root_qpos"][-1, 0] - d["root_qpos"][0, 0] > 0.5
        good.append(
            dict(
                dt_ms=dt,
                zeta=zeta,
                median_step_ms=metrics["median_step_ms"],
                wall_per_sim_second=run["elapsed_wall_s"] / run["duration_s"],
                min_J=metrics["min_J"],
            )
        )
    assert good, "no measured two-way configuration passed the six-second walking gate"
    return dict(
        cases=len(rows),
        stable_configurations=good,
        least_cost=min(good, key=lambda r: r["wall_per_sim_second"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--qualification",
        type=Path,
        help="JSON paths to completed gait, design, scan and bench results",
    )
    p.add_argument(
        "--archive-only",
        action="store_true",
        help="run the large grouped mesh in a separate process",
    )
    p.add_argument(
        "--archive-result", type=Path, help="grouped-mesh result from the same library"
    )
    p.add_argument(
        "--regression-result",
        type=Path,
        help="combine a saved regression from this build with qualification",
    )
    p.add_argument("--lib", type=Path, default=ROOT / "libinsole.so")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--g1", type=Path)
    p.add_argument("--scan-dir", type=Path, help="verify all 15 measured walking cases")
    p.add_argument("--constitutive-reference", type=Path)
    p.add_argument("--eigen", type=Path, default=Path("/usr/include/eigen3"))
    p.add_argument(
        "--archive", action="store_true", help="Also solve the original 748896-tet mesh"
    )
    p.add_argument(
        "--precision",
        type=Path,
        help="Re-evaluate the precision chain, including physical Hall and stance-event gates",
    )
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.precision:
        from precision_verification import verify as verify_precision

        report = verify_precision(a.precision)
        (a.work / "verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(report["gates"], indent=2))
        raise SystemExit(0 if report["passed"] else 1)
    mujoco.mj_loadPluginLibrary(str(a.lib.resolve()))
    fingerprint = hashlib.sha256(a.lib.read_bytes()).hexdigest()
    if a.archive_only:
        base = json.loads((ROOT / "settings.json").read_text())
        record = dict(archive=verify_archive(a.work, base), library_sha256=fingerprint)
        (a.work / "archive.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2))
        raise SystemExit(0)
    if a.regression_result:
        if not a.qualification:
            p.error("--regression-result requires --qualification")
        report = json.loads(a.regression_result.read_text())
        if report["library_sha256"] != fingerprint:
            raise ValueError("saved regression uses another plugin build")
        assert (
            report["double_field_max_error_uT"] < 1e-10
            and report["traction_replay_max_mm"] < 1e-3
        )
    else:
        report = run(a.work, a.g1, a.archive)
        report["native_proxy"] = verify_proxy_native(a.work)
        report["library_sha256"] = fingerprint
    if a.archive_result:
        archive = json.loads(a.archive_result.read_text())
        if (
            archive["library_sha256"] != fingerprint
            or archive["archive"]["tets"] != 748896
        ):
            raise ValueError("invalid archive regression")
        report["archive"] = archive["archive"]
    if a.qualification:
        from qualification import qualify

        report["native_proxy"] = verify_proxy_native(a.work)
        report["proxy_sha256"] = hashlib.sha256(
            (ROOT / "proxy.json").read_bytes()
        ).hexdigest()
        report["qualification"] = qualify(a.qualification)
    if a.scan_dir:
        report["stability"] = verify_stability(a.scan_dir)
    if a.constitutive_reference:
        from verify_constitutive import verify

        path = a.work / "constitutive.json"
        verify(a.constitutive_reference, a.eigen, path)
        report["constitutive"] = json.loads(path.read_text())["cases"]
    (a.work / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if a.qualification and not report["qualification"]["passed"]:
        raise SystemExit(
            "See gates in verification.json for failed or unverified acceptance criteria"
        )
