"""Independently audit both compressed delivery directories and decoded video streams."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from hall_export import require_demo_hall

import numpy as np


def read(path):
    return json.loads(path.read_text())


def verify(folder, ffprobe):
    gate = read(folder / "smoke.json")
    video = read(folder / "video.json")
    assert (
        gate["status"] == "passed"
        and gate["fixed_pose_Hall"]["max_abs_difference_uT"] < 1e-12
    )
    records = []
    settings = []
    for mode in ("mode1", "mode3"):
        root = folder / mode
        info = read(root / "run.json")
        settings.append(read(root / "settings.json"))
        require_demo_hall(root)
        with (
            np.load(root / "walk.npz") as w,
            np.load(root / "replay.npz") as ref,
            np.load(root / "coordinates.npz") as c,
            np.load(root / "native_pressure.npz") as native,
            np.load(root / "native_coordinates.npz") as nc,
        ):
            t = w["time_s"]
            field = w["hall_delta_uT"]
            np.testing.assert_allclose(t, np.arange(300) / 50, atol=1e-14, rtol=0)
            assert field.shape == (300, 2, 112, 3) and w["pressure_MPa"].shape == (
                300,
                2,
                789,
            )
            for k in [
                "wrench_PCB",
                "native_vertical_N",
                "support_vertical_N",
                "root_qpos",
                "foot_xyz_m",
                "diagnostics",
                "min_rest_gap_mm",
                "hall_delta_uT",
                "pressure_MPa",
            ]:
                assert len(w[k]) == 300 and np.isfinite(w[k]).all(), k
            np.testing.assert_allclose(
                ref["time_s"], np.arange(6000) * 0.001, atol=1e-14, rtol=0
            )
            np.testing.assert_array_equal(ref["qpos"][::20, :7], w["root_qpos"])
            np.testing.assert_array_equal(ref["pcb_xyz_m"][::20], w["foot_xyz_m"])
            np.testing.assert_allclose(
                w["pressure_MPa"] @ c["area_mm2"],
                native["pressure_MPa"] @ nc["area_mm2"],
                atol=1e-8,
                rtol=1e-10,
            )
            assert (
                abs(field).max() <= video["scales"]["hall_uT"][1]
                and 1000 * w["pressure_MPa"].max() <= video["scales"]["pressure_kPa"][1]
            )
            assert (
                np.all(w["diagnostics"][:, :, 4] == 0)
                and w["diagnostics"][:, :, 2].min() > 0
            )
            load = w["support_vertical_N"]
            assert np.all(load.max(axis=0) > 10) and np.all(load.min(axis=0) < 10)
            if mode == "mode1":
                np.testing.assert_array_equal(load, w["native_vertical_N"])
            else:
                assert np.all(w["native_vertical_N"] == 0)
                st = read(root / "stability.json")
                for k in [
                    "step_minJ",
                    "hall_step_minJ",
                    "failed_foot_frames",
                    "hall_failed_foot_frames",
                ]:
                    arr = np.array(st[k])
                    assert arr.shape == (6000, 2)
                    assert np.all(arr > 0) if k.endswith("minJ") else np.all(arr == 0)
                ms = np.array(st["step_ms"])
                assert ms.shape == (6000,) and np.isfinite(ms).all() and ms.min() > 0
            ids = [chip["id"] for chip in read(root / "chip_layout.json")]
            assert ids == [f"H{i}" for i in range(1, 113)]
            rows = 0
            with gzip.open(root / "hall.csv.gz", "rt", newline="") as f:
                reader = csv.reader(f)
                assert next(reader) == [
                    "time_s",
                    "foot",
                    "channel",
                    "Bx_uT",
                    "By_uT",
                    "Bz_uT",
                ]
                for i, row in enumerate(reader):
                    frame, rest = divmod(i, 224)
                    side, chip = divmod(rest, 112)
                    assert abs(float(row[0]) - t[frame]) < 1e-12 and row[1:3] == [
                        ("left", "right")[side],
                        ids[chip],
                    ]
                    assert np.array_equal(
                        np.array(row[3:], float), field[frame, side, chip]
                    )
                    rows += 1
            assert rows == 300 * 224
        movie = folder / f"{mode}_demo.mp4"
        stream = json.loads(
            subprocess.check_output(
                [
                    str(ffprobe),
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,pix_fmt,avg_frame_rate,width,height,duration,nb_read_frames",
                    "-of",
                    "json",
                    str(movie),
                ]
            )
        )["streams"][0]
        assert (
            stream == video[mode]["stream"]
            and stream["nb_read_frames"] == "180"
            and stream["duration"] == "6.000000"
        )
        records.append(
            dict(
                mode=mode,
                rows=rows,
                physics_steps=6000,
                sensor_frames=300,
                decoded_video_frames=180,
                mesh_sha256=info["mesh_sha256"],
                policy_sha256=info["policy_sha256"],
                plugin_sha256=info["plugin_sha256"],
                video_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),
            )
        )
    for k in ["mesh_sha256", "policy_sha256", "plugin_sha256"]:
        assert records[0][k] == records[1][k]
    s1, s3 = settings
    for k in [
        "silicone_E_MPa",
        "constitutive",
        "silicone_mm",
        "layers",
        "poisson",
        "magnetic_order",
        "hall",
        "phase_origin_xy_mm",
    ]:
        assert s1[k] == s3[k]
    for k in [
        "silicone_edge_mm",
        "film_edge_mm",
        "discretization",
        "basis_spacing_mm",
        "linear_solver",
    ]:
        assert s1["mesh"][k] == s3["mesh"][k]
    (folder / "delivery_checks.json").write_text(
        json.dumps(dict(status="passed", modes=records), indent=2) + "\n"
    )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ffprobe", required=True, type=Path)
    a = p.parse_args()
    print(verify(a.out, a.ffprobe))
