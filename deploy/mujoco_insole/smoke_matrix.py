"""Exercise native, proxy and nonlinear FEM support on the same free-base G1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_trace(scene, observer, replay):
    m = mj.MjModel.from_xml_path(str(scene))
    m.opt.timestep = 0.001
    d = mj.MjData(m)
    values = []
    ids = [0, 21, 39, 66, 121, 170, 232, 284]
    with np.load(observer) as obs, np.load(replay) as trace:
        times = obs["time_s"][ids]
        ticks = np.rint(times / 0.001).astype(int)
        np.testing.assert_allclose(
            obs["foot_xyz_m"][ids], trace["pcb_xyz_m"][ticks], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(obs["root_qpos"][ids], trace["qpos"][ticks, :7])
        for tick in ticks:
            mj.mj_resetData(m, d)
            for j, lift in enumerate(np.linspace(0.01, 0.0, 9)):
                d.qpos[:] = trace["qpos"][tick]
                d.qpos[2] += lift
                d.qvel[:] = 0
                d.time = j * 0.020
                mj.mj_step(m, d)
                for i, s in enumerate(("left", "right")):
                    board = d.site(s + "_insole_pcb")
                    np.testing.assert_allclose(
                        board.xpos,
                        trace["pcb_xyz_m"][tick, i] + [0, 0, lift],
                        atol=1e-12,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        board.xmat.reshape(3, 3),
                        trace["pcb_rotation_world"][tick, i],
                        atol=1e-12,
                        rtol=0,
                    )
                    k = (
                        "_halldiagnostics"
                        if mj.mj_name2id(
                            m, mj.mjtObj.mjOBJ_SENSOR, s + "_insole_halldiagnostics"
                        )
                        >= 0
                        else "_diagnostics"
                    )
                    diag = d.sensor(s + "_insole" + k).data
                    if diag[4] or diag[2] <= 0:
                        raise RuntimeError(
                            f"invalid held-pose equilibrium {tick} {s} {diag}"
                        )
            values.append(
                np.stack(
                    [
                        d.sensor(s + "_insole_hall").data.reshape(112, 3).copy()
                        for s in ("left", "right")
                    ]
                )
            )
    return times, np.array(values)


def main(a):
    base, root = a.base.resolve(), a.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    plug = base / "plugin"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        MKL_THREADING_LAYER="GNU",
    )
    modes = ["observer", "proxy", "coupled"]
    result = dict(
        status="running",
        plugin_sha256=sha(plug / "libinsole.so"),
        mujoco=mj.__version__,
        policy_sha256=sha(a.policy / "policy.onnx"),
        modes={},
    )
    assert (
        mj.__version__ == "4.0.1"
        and result["policy_sha256"]
        == "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
    )

    def run(mode):
        out = root / "smoke" / mode
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            str(a.walk),
            "--base",
            str(base),
            "--policy-dir",
            str(a.policy),
            "--out",
            str(out),
            "--mode",
            mode,
            "--duration",
            "2",
            "--dt",
            ".001",
            "--rate",
            "50",
            "--audit",
            "--stop-on-failure",
        ]
        if mode == "proxy":
            cmd += ["--proxy-file", str(plug / "proxy.json")]
        with (out / "walk.log").open("w") as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        r = json.loads((out / "audit.json").read_text())
        meta = json.loads((out / "metadata.json").read_text())
        cfg = json.loads((out / "settings.json").read_text())
        assert (
            r["steps"] == 2000
            and r["finite"]
            and r["min_J"] > 0
            and r["max_hall_uT"] > 0
        )
        assert r["support_failures"] == r["hall_failures"] == [0, 0]
        if mode == "observer":
            assert r["native_ncon_max"] > 0 and not meta["feedback"]
        else:
            assert (
                r["native_ncon_max"] == 0 and r["max_force_N"] > 0 and meta["feedback"]
            )
        if mode == "proxy":
            assert not cfg["contact"]["feedback"] and meta["contact_model"] == "proxy"
        return dict(
            status="passed",
            **r,
            mesh_sha256=meta["mesh_sha256"],
            effective_feedback=meta["feedback"],
            requested_feedback=cfg["contact"]["feedback"],
            solver=cfg["contact"]["fem_solver"],
            silicone_E_MPa=cfg["silicone_E_MPa"],
        )

    if a.pose_only:
        old = json.loads((root / "smoke.json").read_text())
        assert (
            old["plugin_sha256"] == result["plugin_sha256"]
            and old["policy_sha256"] == result["policy_sha256"]
        )
        assert all(old["modes"][m]["status"] == "passed" for m in modes)
        result["modes"] = old["modes"]
        result["previous_fixed_pose_Hall"] = old.get(
            "previous_fixed_pose_Hall", old.get("fixed_pose_Hall")
        )
    else:
        dump(root / "smoke.json", result)
        with ThreadPoolExecutor(a.workers) as pool:
            jobs = {m: pool.submit(run, m) for m in modes}
            for m, f in jobs.items():
                try:
                    result["modes"][m] = f.result()
                except Exception as e:
                    result["modes"][m] = dict(status="failed", error=repr(e))
                dump(root / "smoke.json", result)
    # Both runs now use the same deterministic sparse-factorization order.
    os.environ.update(
        MKL_NUM_THREADS="1",
        MKL_THREADING_LAYER="GNU",
        MKL_DYNAMIC="FALSE",
        MKL_CBWR="COMPATIBLE",
        OMP_NUM_THREADS="1",
    )
    try:
        mj.mj_loadPluginLibrary(str(plug / "libinsole.so"))
        t, h = pose_trace(base / "g1/walk_observer.xml", a.observer, a.replay)
        t2, h2 = pose_trace(base / "g1/walk_coupled.xml", a.observer, a.replay)
        np.testing.assert_array_equal(t, t2)
        assert np.isfinite([h, h2]).all() and abs(h).max() > 0
        error = float(abs(h - h2).max())
        result["fixed_pose_Hall"] = dict(
            status="passed" if error < 1e-12 else "failed",
            time_s=t.tolist(),
            scalars=h.size,
            shape=list(h.shape),
            sparse_factorization_threads=1,
            MKL_CBWR="COMPATIBLE",
            bit_equal=bool(np.array_equal(h.view("u8"), h2.view("u8"))),
            max_abs_difference_uT=error,
            peak_uT=float(abs(h).max()),
            observer_sha256=sha(a.observer),
            replay_sha256=sha(a.replay),
        )
        np.savez_compressed(
            root / "fixed_pose.npz", time_s=t, observer_uT=h, coupled_uT=h2
        )
    except Exception as e:
        result["fixed_pose_Hall"] = dict(status="failed", error=repr(e))
    result["status"] = (
        "passed"
        if all(
            v["status"] == "passed"
            for v in [*result["modes"].values(), result["fixed_pose_Hall"]]
        )
        else "failed"
    )
    dump(root / "smoke.json", result)
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "out", "policy", "walk", "observer", "replay"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--pose-only",
        action="store_true",
        help="repeat the held-pose gate for an existing identical smoke build",
    )
    main(p.parse_args())
