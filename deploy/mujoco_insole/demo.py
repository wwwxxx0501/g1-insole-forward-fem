"""Replay a short vertical/rolling press and read the native Hall sensors."""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--lib", type=Path, default=root / "libinsole.so")
    p.add_argument("--viewer", action="store_true")
    p.add_argument(
        "--output", type=Path, help="Save time_s and hall_uT (samples,feet,chips,3)"
    )
    a = p.parse_args()
    mujoco.mj_loadPluginLibrary(str(a.lib.resolve()))
    model = mujoco.MjModel.from_xml_path(str(a.scene.resolve()))
    d = mujoco.MjData(model)
    feet = [
        model.sensor(i).name[:-5]
        for i in range(model.nsensor)
        if model.sensor(i).name.endswith("_hall")
    ]
    if not feet or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        p.error("This replay needs a floating-base demo scene and *_hall sensors")
    mujoco.mj_forward(model, d)
    initial = d.qpos.copy()
    min_gap = min(d.sensor(f + "_gap").data.min() for f in feet)
    baseline = initial[2] - 0.001 * min_gap
    model.opt.timestep = 0.001
    if a.viewer:
        from mujoco import viewer

        context = viewer.launch_passive(model, d)
    else:
        context = nullcontext(None)
    frames = []
    times = []
    with context as view:
        if view:
            view.cam.lookat[:] = [0, 0, 0.25 if len(feet) > 1 else 0.01]
            view.cam.distance = 1.9 if len(feet) > 1 else 0.4
        for j in range(1000):
            if view and not view.is_running():
                break
            clock = time.monotonic()
            t = j * model.opt.timestep
            d.qpos[:] = initial
            d.qpos[2] = baseline + (0.025 * np.cos(2 * np.pi * t) - 0.012) * 0.001
            angle = 0.00015 * np.sin(2 * np.pi * t)
            d.qpos[3:7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
            d.qvel[:] = 0
            mujoco.mj_step(model, d)
            if j % 10 == 0:
                times.append(t)
                frames.append(
                    [d.sensor(f + "_hall").data.copy().reshape(-1, 3) for f in feet]
                )
                if view:
                    view.sync()
            if view:
                time.sleep(max(0, model.opt.timestep - (time.monotonic() - clock)))
    if frames:
        arr = np.asarray(frames)
        print(
            "Feet:",
            feet,
            " | peak absolute Hall channel (µT):",
            np.max(np.abs(arr), axis=(0, 2, 3)),
        )
        if a.output:
            np.savez_compressed(a.output, time_s=times, hall_uT=arr, feet=feet)


if __name__ == "__main__":
    main()
