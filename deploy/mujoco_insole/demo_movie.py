"""Render both G1 walks with one fixed pressure and signed three-axis Hall scale."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco as mj
from hall_export import require_demo_hall

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from demo_export import topology, shape_at
from smoke_matrix import dump

FPS = 30
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
INK = "#162a38"
MUTED = "#465d68"
PAPER = "#f6f8f9"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size, index=2)


def nearest(axis, values):
    hi = np.searchsorted(axis, values).clip(0, len(axis) - 1)
    lo = np.maximum(hi - 1, 0)
    return np.where(abs(axis[lo] - values) <= abs(axis[hi] - values), lo, hi)


def nice_limit(value):
    # Round only upward; all simulated extrema retain their colors.
    unit = 10.0 ** (np.floor(np.log10(max(value, 1e-12))) - 1)
    return float(np.ceil(value / unit) * unit)


def scales(root):
    p = h = 0.0
    for k in ["mode1", "mode3"]:
        require_demo_hall(root / k)
        with np.load(root / k / "walk.npz") as a:
            p = max(p, 1000 * a["pressure_MPa"].max())
            h = max(h, float(abs(a["hall_delta_uT"]).max()))
    return dict(
        pressure_kPa=[0.0, nice_limit(p)],
        hall_uT=[-nice_limit(h), nice_limit(h)],
        max_observed_pressure_kPa=float(p),
        max_observed_abs_component_uT=h,
        pressure_color="inferno, square-root normalization",
        hall_color="RdBu_r, linear",
    )


class Foot:
    def __init__(self, xy, tri, box):
        x, y, w, h = box
        extent = np.ptp(xy, axis=0)
        scale = min((w - 8) / extent[0], (h - 8) / extent[1])
        center = (xy.max(axis=0) + xy.min(axis=0)) / 2
        self.origin = np.array([x + w / 2, y + h / 2])
        self.scale = np.array([scale, -scale])
        self.center = center
        self.box = box
        u, v = np.meshgrid(np.arange(w) + x + 0.5, np.arange(h) + y + 0.5)
        points = (
            np.column_stack((u.ravel(), v.ravel())) - self.origin
        ) / self.scale + center
        cell, self.vert, self.weights = shape_at(xy, tri, points)
        self.inside = cell >= 0
        e = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        e, c = np.unique(e, axis=0, return_counts=True)
        self.edges = self.transform(xy[e[c == 1]]).round().astype(int)

    def transform(self, coords):
        return (coords - self.center) * self.scale + self.origin

    def outline(self, draw):
        for line in self.edges:
            draw.line([tuple(a) for a in line], fill="#7d8d95", width=1)

    def field(self, img, values, limit):
        x, y, w, h = self.box
        p = np.sum(values[self.vert] * self.weights, axis=1)
        a = np.zeros((h * w, 4), dtype="uint8")
        a[:, :3] = PLUT[np.rint(255 * np.sqrt(np.clip(p / limit, 0, 1))).astype(int)]
        a[:, 3] = self.inside.astype("uint8") * 255
        tile = Image.fromarray(a.reshape(h, w, 4))
        img.paste(tile, (x, y), tile)


PLUT = (
    (matplotlib.colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255)
    .round()
    .astype("uint8")
)
HLUT = (
    (matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 256))[:, :3] * 255)
    .round()
    .astype("uint8")
)


class Panel:
    def __init__(self, folder, limits):
        self.limits = limits
        self.base = Image.new("RGB", (768, 1080), PAPER)
        self.f24, self.f18, self.f34 = font(24, True), font(18), font(34, True)
        self.f22 = font(22)
        d = ImageDraw.Draw(self.base)
        xy, tri, _ = topology(folder / "coordinates.npz")
        self.pressure = []
        self.hall = []
        d.text((36, 23), "足底压力", font=self.f34, fill=INK)
        d.text((40, 93), "左脚", font=self.f24, fill=INK)
        d.text((417, 93), "右脚", font=self.f24, fill=INK)
        for cx in [202, 573]:
            self.pressure.append(Foot(xy, tri, (cx - 115, 141, 230, 277)))
        d.line((30, 487, 738, 487), fill="#ccd4d8", width=2)
        d.text((36, 502), "三轴 Hall 磁场变化", font=self.f34, fill=INK)
        d.text((39, 571), "左脚", font=self.f24, fill=INK)
        d.text((417, 571), "右脚", font=self.f24, fill=INK)
        centers = np.array(
            [
                m["xyz_mm"][:2]
                for m in json.loads((folder / "chip_layout.json").read_text())
            ]
        )
        for foot in range(2):
            row = []
            for axis in range(3):
                x = 25 + foot * 377 + axis * 119
                sole = Foot(xy, tri, (x, 665, 111, 236))
                d.text(
                    (x + 55, 641),
                    ("ΔBx", "ΔBy", "ΔBz")[axis],
                    font=self.f22,
                    fill=MUTED,
                    anchor="mm",
                )
                sole.outline(d)
                row.append(sole.transform(centers).round().astype(int))
            self.hall.append(row)
        self.key(
            37,
            929,
            HLUT,
            f"−{limits['hall_uT'][1]:g}",
            "0",
            f"+{limits['hall_uT'][1]:g} µT",
        )
        d.text(
            (36, 1008),
            "每脚 112 颗芯片  ·  相对无载基线  ·  PCB 坐标",
            font=self.f18,
            fill=MUTED,
        )
        # One square-root pressure scale shared by both feet and both movies.
        x0, x1 = 308, 717
        grad = Image.fromarray(np.repeat(PLUT[None, :, :], 10, axis=0)).resize(
            (x1 - x0, 11)
        )
        self.base.paste(grad, (x0, 50))
        for frac, where in [(0, "la"), (0.5, "ma"), (1, "ra")]:
            val = limits["pressure_kPa"][1] * frac * frac
            d.text(
                (int(x0 + frac * (x1 - x0)), 65),
                f"{val:g}" + (" kPa" if frac == 1 else ""),
                font=self.f18,
                fill=MUTED,
                anchor=where,
            )

    def key(self, x, y, lut, lo, mid, hi):
        d = ImageDraw.Draw(self.base)
        w = 694
        band = Image.fromarray(np.repeat(lut[None, :, :], 12, axis=0)).resize((w, 12))
        self.base.paste(band, (x, y))
        for px, label, anchor in [
            (x, lo, "la"),
            (x + w / 2, mid, "ma"),
            (x + w, hi, "ra"),
        ]:
            d.text((px, y + 17), label, font=self.f18, fill=MUTED, anchor=anchor)

    def render(self, p, h, cop, support):
        out = self.base.copy()
        d = ImageDraw.Draw(out)
        for i, sole in enumerate(self.pressure):
            sole.field(out, p[i] * 1000, self.limits["pressure_kPa"][1])
            sole.outline(d)
            if np.isfinite(cop[i]).all():
                x, y = sole.transform(cop[i])
                d.ellipse(
                    (x - 8, y - 8, x + 8, y + 8), fill="white", outline=INK, width=2
                )
                d.line((x - 5, y, x + 5, y), fill=INK, width=2)
                d.line((x, y - 5, x, y + 5), fill=INK, width=2)
            x = 39 + 377 * i
            d.text((x, 425), f"支撑 {support[i]:.0f} N", font=self.f22, fill=INK)
            for axis, pts in enumerate(self.hall[i]):
                rgb = HLUT[
                    np.rint(
                        127.5
                        * (
                            1
                            + np.clip(h[i, :, axis] / self.limits["hall_uT"][1], -1, 1)
                        )
                    ).astype(int)
                ]
                for (x, y), c in zip(pts, rgb):
                    d.ellipse(
                        (x - 3, y - 3, x + 3, y + 3),
                        fill=tuple(c),
                        outline="#9caab1",
                        width=1,
                    )
        return out


def visual_scene(source, width, height):
    # Kinematic replay of the recorded 29 joints. The visual scene has no
    # plugin instance and never recomputes sensor data or contact forces.
    root = ET.parse(source).getroot()
    for e in list(root):
        if e.tag in ("extension", "sensor") or (
            e.tag == "include" and e.get("file", "").endswith("insole_data.xml")
        ):
            root.remove(e)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(width))
    glob.set("offheight", str(height))
    head = visual.find("headlight")
    if head is None:
        head = ET.SubElement(visual, "headlight")
    head.attrib.update(
        ambient=".48 .48 .48", diffuse=".64 .64 .64", specular=".12 .12 .12"
    )
    ET.SubElement(
        root.find("worldbody"),
        "light",
        name="demo_softbox",
        directional="true",
        pos="0 0 3",
        dir="-.35 .45 -1",
        diffuse=".85 .82 .77",
        specular=".10 .10 .10",
        castshadow="false",
    )
    asset = root.find("asset")
    if asset.find("texture[@type='skybox']") is None:
        ET.SubElement(
            asset,
            "texture",
            name="demo_sky",
            type="skybox",
            builtin="gradient",
            rgb1=".56 .68 .75",
            rgb2=".9 .93 .95",
            width="256",
            height="1536",
        )
    ET.SubElement(
        asset,
        "texture",
        name="demo_floor_tiles",
        type="2d",
        builtin="checker",
        rgb1=".49 .54 .56",
        rgb2=".44 .49 .51",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="demo_floor",
        texture="demo_floor_tiles",
        texrepeat="2 2",
        texuniform="true",
        reflectance="0",
    )
    floor = root.find(".//geom[@name='ground']")
    floor.set("material", "demo_floor")
    floor.set("rgba", "1 1 1 1")
    floor.set("size", "0 0 .05")
    dest = source.with_name("visual_" + source.name)
    ET.ElementTree(root).write(dest)
    return mj.MjModel.from_xml_path(str(dest))


def render(root, name, limits, ffmpeg, ffprobe):
    folder = root / name
    require_demo_hall(folder)
    info = json.loads((folder / "run.json").read_text())
    m = visual_scene(Path(info["scene"]), 1152, 1080)
    d = mj.MjData(m)
    pelvis = m.body("pelvis").id
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.58
    camera.azimuth = 132
    camera.elevation = -21
    opt = mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 0
    opt.sitegroup[:] = 0
    label = "模式 1   原生接触支撑" if name == "mode1" else "模式 3   非线性 FEM 支撑"
    small = font(26)
    large = font(39, True)
    panel = Panel(folder, limits)
    output = root / (name + "_demo.mp4")
    temp = output.with_suffix(".partial.mp4")
    cmd = [
        str(ffmpeg),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1920x1080",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    times = np.arange(180) / FPS
    with (
        np.load(folder / "walk.npz") as a,
        np.load(folder / "replay.npz") as state,
        mj.Renderer(m, height=1080, width=1152) as renderer,
    ):
        t = a["time_s"]
        ts = state["time_s"]
        assert len(ts) == 6000
        vals = [
            a[k]
            for k in (
                "pressure_MPa",
                "hall_delta_uT",
                "center_of_pressure_xy_mm",
                "support_vertical_N",
            )
        ]
        q = state["qpos"]
        sensor = nearest(t, times)
        robot = nearest(ts, times)
        assert (
            abs(t[sensor] - times).max() <= 0.01000001
            and abs(ts[robot] - times).max() <= 0.000500001
        )
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for k, tk in enumerate(times):
                    d.qpos[:] = q[robot[k]]
                    mj.mj_kinematics(m, d)
                    mj.mj_comPos(m, d)
                    mj.mj_camlight(m, d)
                    camera.lookat[:] = d.subtree_com[pelvis]
                    renderer.update_scene(d, camera=camera, scene_option=opt)
                    pic = Image.new("RGB", (1920, 1080), PAPER)
                    pic.paste(Image.fromarray(renderer.render()), (0, 0))
                    ix = sensor[k]
                    pic.paste(panel.render(*(v[ix] for v in vals)), (1152, 0))
                    dr = ImageDraw.Draw(pic)
                    dr.rounded_rectangle((30, 28, 634, 155), radius=13, fill="#182e3d")
                    dr.text((52, 39), label, font=large, fill="white")
                    dr.text(
                        (54, 104),
                        f"网格 {info['mesh_edge_mm']:g} mm    硅胶 E = {info['silicone_E_MPa']:.4f} MPa",
                        font=small,
                        fill="#dce9ee",
                    )
                    dr.rounded_rectangle(
                        (33, 982, 552, 1042), radius=10, fill="#182e3d"
                    )
                    dr.text(
                        (52, 992),
                        f"仿真 {tk:.3f} s     传感器 {t[ix]:.2f} s",
                        font=small,
                        fill="white",
                    )
                    proc.stdin.write(pic.tobytes())
                    if k == 90:
                        pic.save(root / (name + "_preview.jpg"), quality=90)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg encode failed")
    stats = json.loads(
        subprocess.check_output(
            [
                str(ffprobe),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,avg_frame_rate,duration,nb_read_frames",
                "-of",
                "json",
                str(temp),
            ]
        )
    )["streams"][0]
    assert (
        stats["codec_name"],
        stats["pix_fmt"],
        stats["width"],
        stats["height"],
        stats["avg_frame_rate"],
        int(stats["nb_read_frames"]),
        float(stats["duration"]),
    ) == ("h264", "yuv420p", 1920, 1080, "30/1", 180, 6.0)
    temp.replace(output)
    return dict(
        stream=stats,
        backend=os.environ["MUJOCO_GL"],
        camera=dict(
            distance_m=camera.distance,
            azimuth_deg=camera.azimuth,
            elevation_deg=camera.elevation,
            target="pelvis subtree COM",
        ),
        max_pose_time_error_s=float(abs(ts[robot] - times).max()),
        max_sensor_time_error_s=float(abs(t[sensor] - times).max()),
    )


def compare(root):
    names = ["mode1", "mode3"]
    labels = [
        "Applied vertical support (N)",
        "Native mesh peak pressure (kPa)",
        "Peak |ΔB| across chips (µT)",
    ]
    fig, axes = plt.subplots(
        3, 2, sharex=True, sharey="row", figsize=(12, 7.1), layout="constrained"
    )
    for j, key in enumerate(names):
        require_demo_hall(root / key)
        with np.load(root / key / "walk.npz") as v:
            series = [
                v["support_vertical_N"],
                v["native_peak_pressure_kPa"],
                np.linalg.norm(v["hall_delta_uT"], axis=-1).max(axis=-1),
            ]
            for i, col in enumerate(series):
                ax = axes[i, j]
                for k, c in enumerate(["#006b72", "#c35422"]):
                    ax.plot(
                        v["time_s"],
                        col[:, k],
                        color=c,
                        lw=1.1,
                        label=["Left", "Right"][k],
                    )
                if j == 0:
                    ax.set_ylabel(labels[i])
                ax.grid(alpha=0.18)
                ax.set_xlim(0, 6)
            axes[0, j].set_title(
                ["Mode 1 · Native contact", "Mode 3 · Nonlinear FEM support"][j]
            )
            axes[0, j].legend(ncol=2, loc="upper right")
            axes[-1, j].set_xlabel("Simulation time (s)")
    fig.savefig(root / "compare.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ffmpeg", type=Path, required=True)
    p.add_argument("--ffprobe", type=Path, required=True)
    a = p.parse_args()
    root = a.out.resolve()
    limits = scales(root)
    result = dict(
        scales=limits,
        alignment="nearest recorded simulation time; earlier sample at an exact tie",
        encoder=subprocess.check_output(
            [str(a.ffmpeg), "-version"], text=True
        ).splitlines()[0],
    )
    compare(root)
    for name in ("mode1", "mode3"):
        result[name] = render(root, name, limits, a.ffmpeg, a.ffprobe)
        dump(root / "video.json", result)
