"""Prescribe every recorded G1 physics step, maintaining independent per-foot histories."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from mount import mounting
from prepare import ROOT, prepare


def replay(model_type, source, host, out, rate=50, proxy_file=None, config=None):
    out.mkdir(exist_ok=True, parents=True)
    config = (config or ROOT / "settings.json").resolve()
    cfg = json.loads(config.read_text())
    if cfg["hall"]["layout"] != "pcb":
        cfg["hall"]["layout"] = str((config.parent / cfg["hall"]["layout"]).resolve())
    if cfg["contact"].get("proxy_file"):
        cfg["contact"]["proxy_file"] = str(
            (config.parent / cfg["contact"]["proxy_file"]).resolve()
        )
    cfg["contact"].update(model=model_type, feedback=True, mechanics_Hz=0)
    if proxy_file is not None:
        cfg["contact"]["proxy_file"] = str(proxy_file.resolve())
    cfg["mesh"]["solver"] = "grid_nonlinear"
    cfg["hall"]["rate_Hz"] = rate
    (out / "settings.json").write_text(json.dumps(cfg, indent=2))
    prepare(out / "settings.json", out)
    scene = host.with_name(f"replay_{model_type}_{out.name}.xml")
    mounts = json.loads((ROOT / "g1_mounts.json").read_text())
    for item in mounts:
        item["outputs"] = ["hall", "halldiagnostics", "wrench", "femwrench"]
    mounting(host, out, scene, mounts, add_ground=True, lift=0.08)
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    trace = []
    diagnostics = []
    wrenches = []
    full = []
    with np.load(source) as ref:
        t = ref["time_s"]
        delta = t[1] - t[0]
        stride = round(1 / (rate * delta))
        assert np.isclose(stride * delta * rate, 1.0)
        qpos, qvel = ref["qpos"], ref["qvel"]
        board, rotation = ref["pcb_xyz_m"], ref["pcb_rotation_world"]
        m.opt.timestep = delta
        for k in range(len(t)):
            d.qpos[:] = qpos[k]
            d.qvel[:] = qvel[k]
            d.time = t[k]
            # The next tick is prescribed. Only plugin history is advanced.
            mujoco.mj_step(m, d)

            def sample(suffix):
                return np.stack(
                    [
                        d.sensor(s + "_insole_" + suffix).data.copy()
                        for s in ("left", "right")
                    ]
                )

            for i, s in enumerate(("left", "right")):
                site = d.site(s + "_insole_pcb")
                np.testing.assert_allclose(
                    site.xmat.reshape(3, 3), rotation[k, i], atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(site.xpos, board[k, i], atol=1e-12, rtol=0)
            if k % stride:
                continue
            trace.append(sample("hall"))
            diagnostics.append(sample("halldiagnostics"))
            wrenches.append(sample("wrench"))
            full.append(sample("femwrench"))
            if len(trace) % 25 == 0:
                print(model_type, t[k], diagnostics[-1][:, 4], flush=True)
    np.savez_compressed(
        out / "trace.npz",
        hall_uT=trace,
        diagnostics=diagnostics,
        wrench=wrenches,
        full_wrench=full,
        time_s=t[::stride],
        prescribed_steps=len(t),
    )
    return out / "trace.npz"


def compare(a, b):
    with np.load(a) as left, np.load(b) as right:
        h1, h2 = left["hall_uT"], right["hall_uT"]
        np.testing.assert_array_equal(left["time_s"], right["time_s"])
        if (
            h1.shape != h2.shape
            or h1.shape[1:] != (2, 336)
            or not np.isfinite([h1, h2]).all()
        ):
            raise ValueError("invalid Hall replay traces")
        steps_a = (
            int(left["prescribed_steps"]) if "prescribed_steps" in left else len(h1)
        )
        steps_b = (
            int(right["prescribed_steps"]) if "prescribed_steps" in right else len(h2)
        )
        if steps_a != steps_b:
            raise ValueError("mismatched physics histories")
        result = dict(
            samples=len(h1),
            prescribed_steps=steps_a,
            max_abs_difference_uT=float(np.max(abs(h1 - h2))),
            bit_equal=bool(np.array_equal(h1.view(np.uint64), h2.view(np.uint64))),
            max_failed_hall_frames=max(
                left["diagnostics"][:, :, 4].max(), right["diagnostics"][:, :, 4].max()
            ),
            min_J=min(
                left["diagnostics"][:, :, 2].min(), right["diagnostics"][:, :, 2].min()
            ),
            peak_uT=np.max(abs(h1), axis=(0, 2)).tolist(),
            full_wrench_max_abs_difference=float(
                np.max(abs(left["full_wrench"] - right["full_wrench"]))
            ),
            support_difference_N=float(
                np.max(abs(left["wrench"][:, :, :3] - right["wrench"][:, :, :3]))
            ),
        )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["fem", "proxy"], required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--rate", type=int, default=50)
    p.add_argument("--proxy-file", type=Path)
    p.add_argument(
        "--config", type=Path, help="settings shared by the two replay modes"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    mujoco.mj_loadPluginLibrary(str(ROOT / "libinsole.so"))
    replay(
        args.model,
        args.reference,
        args.host,
        args.out,
        args.rate,
        args.proxy_file,
        args.config,
    )
