"""Attach a prepared shoe to a G1 MJCF; write a new scene next to the host XML."""

import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from prepare import OUTPUTS, ROOT, add_display_asset, add_instance, format_numbers


def rotation(q):
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, np.asarray(q))
    return mat.reshape(3, 3)


def quaternion(matrix):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(matrix).ravel())
    return q


def resolve_pose(host, xml, model, entry):
    if "landmarks" in entry:
        landmarks = entry["landmarks"]
        a = np.asarray(landmarks["pcb_mm"], float) * 0.001
        b = np.asarray(landmarks["foot_m"], float)
        if (
            a.ndim != 2
            or a.shape != b.shape
            or a.shape[1] != 3
            or len(a) < 3
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError("Expected at least three corresponding 3D landmarks")
        ac = a - a.mean(0)
        bc = b - b.mean(0)
        if min(np.linalg.matrix_rank(ac), np.linalg.matrix_rank(bc)) < 2:
            raise ValueError("Collinear mounting landmarks")
        u, _, vt = np.linalg.svd(ac.T @ bc)
        D = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
        R = vt.T @ D @ u.T
        p = b.mean(0) - R @ a.mean(0)
        err = np.linalg.norm(a @ R.T + p - b, axis=1).max() * 1000
        print(f"{entry['name']} landmark fit max error {err:.6g} mm")
        if err > landmarks["tolerance_mm"]:
            raise ValueError("Mounting landmark residual exceeds tolerance")
        return p, quaternion(R)
    if "existing_site" in entry:
        site = model.site(entry["existing_site"])
        if int(site.bodyid[0]) != model.body(entry["body"]).id:
            raise ValueError("Mounting site belongs to another body")
        return site.pos.copy(), site.quat.copy()
    xyz = np.asarray(entry["pos_m"], float)
    quat = np.asarray(entry["quat_wxyz"], float)
    ref = entry.get("reference_mesh")
    if ref:
        name = ref["name"]
        mesh = model.mesh(name)
        selected = np.flatnonzero(
            (model.geom_bodyid == model.body(entry["body"]).id)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
            & (model.geom_dataid == mesh.id)
        )
        if not len(selected):
            raise ValueError(f"Missing reference foot mesh on {entry['body']}")
        asset = next(
            (
                v
                for v in xml.findall("asset/mesh")
                if v.get("name", Path(v.get("file", "")).stem) == name
            ),
            None,
        )
        if asset is None or not asset.get("file"):
            raise ValueError("Use landmarks or an installed PCB site for this model")
        compiler = xml.find("compiler")
        folder = (
            compiler.get("meshdir", compiler.get("assetdir", "."))
            if compiler is not None
            else "."
        )
        path = host.parent / folder / asset.get("file")
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref[
            "sha256"
        ] or not np.allclose(model.mesh_scale[mesh.id], 1):
            raise ValueError(
                f"Reference foot geometry/scale differs for {name}; supply your PCB site or landmarks"
            )
        if any(asset.get(k) for k in ("refpos", "refquat")):
            raise ValueError(
                "Reference mesh has a custom reference frame; supply a PCB site or landmarks"
            )
        # Remove MuJoCo's implicit centering and principal-axes mesh transform.
        if len(selected) > 1:
            if "geom" not in ref:
                raise ValueError(
                    "Multiple foot geoms use this mesh; select reference_mesh.geom"
                )
            chosen = model.geom(ref["geom"]).id
            if chosen not in selected:
                raise ValueError("Selected geom is not the reference mesh on this foot")
            g = chosen
        else:
            g = selected[0]
        R = rotation(model.geom_quat[g]) @ rotation(model.mesh_quat[mesh.id]).T
        xyz = model.geom_pos[g] - R @ model.mesh_pos[mesh.id] + R @ xyz
        quat = quaternion(R @ rotation(quat))
    return xyz, quat


def mounting(
    host, prepared, destination, mounts, ground="ground", add_ground=False, lift=0.0
):
    if (
        destination.resolve() == host.resolve()
        or destination.parent.resolve() != host.parent.resolve()
    ):
        raise ValueError(
            "Write a new XML beside the input so the original mesh and include paths still resolve"
        )
    root = ET.parse(host).getroot()
    model = mujoco.MjModel.from_xml_path(str(host.resolve()))
    meta = json.loads((prepared / "metadata.json").read_text())
    if meta.get("fem_timestep_s") is not None:
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        if option.get("timestep") is None:
            option.set("timestep", str(meta["fem_timestep_s"]))
    root.insert(
        0,
        ET.Element(
            "include", file=os.path.relpath(prepared / "insole_data.xml", host.parent)
        ),
    )
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Select the MJCF containing the foot bodies")
    if add_ground:
        if root.find(f".//geom[@name='{ground}']") is not None:
            raise ValueError("Ground name already exists")
        ET.SubElement(
            world, "geom", type="plane", name=ground, size="2 2 .05", rgba=".4 .4 .4 1"
        )
    if lift:
        # Explicit opt-in for floating-base G1 models with one root free joint.
        base = world.find("body")
        if base is None or (
            base.find("freejoint") is None and base.find("joint[@type='free']") is None
        ):
            raise ValueError("Initial lift requires a floating root body")
        xyz = np.fromstring(base.get("pos", "0 0 0"), sep=" ")
        xyz[2] += lift
        base.set("pos", format_numbers(xyz))
        for key in root.findall("keyframe/key[@qpos]"):
            q = np.fromstring(key.get("qpos"), sep=" ")
            q[2] += lift
            key.set("qpos", format_numbers(q))
    with np.load(prepared / "coordinates.npz") as mesh:
        add_display_asset(root, mesh["nodes_mm"], mesh["top_triangles"])
    for entry in mounts:
        body = root.find(f".//body[@name='{entry['body']}']")
        if body is None:
            raise ValueError(f"Missing foot body {entry['body']}")
        name = entry["name"]
        xyz, quat = resolve_pose(host, root, model, entry)
        if (
            xyz.shape != (3,)
            or not np.isfinite(xyz).all()
            or quat.shape != (4,)
            or not np.isclose(quat @ quat, 1)
        ):
            raise ValueError(f"Invalid PCB pose for {name}")
        pose = {"pos": format_numbers(xyz), "quat": format_numbers(quat)}
        site = name + "_pcb"
        ET.SubElement(body, "site", name=site, size=".001", **pose)
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh="insole_display",
            contype="0",
            conaffinity="0",
            mass="0",
            group="2",
            rgba=".28 .72 .65 .65",
            **pose,
        )
        # Explicit selection avoids changing unrelated collisions on third-party models.
        if meta["feedback"] and entry.get("traction_userdata_offset") is not None:
            raise ValueError("prescribed tractions require sensor-only FEM")
        support = entry.get("support_geoms", [])
        if (
            meta["feedback"]
            and not support
            and not entry.get("native_sole_contacts_disabled")
        ):
            raise ValueError(
                "Feedback requires named sole geoms or native_sole_contacts_disabled"
            )
        for selector in support:
            geoms = [
                g
                for g in body.findall("geom")
                if g.get("name") == selector or g.get("class") == selector
            ]
            if not geoms:
                raise ValueError(f"Missing support geom/class {selector}")
            for geom in geoms:
                if meta["feedback"]:
                    for contact in root.findall("contact"):
                        for pair in list(contact.findall("pair")):
                            if geom.get("name") and {
                                pair.get("geom1"),
                                pair.get("geom2"),
                            } == {ground, geom.get("name")}:
                                contact.remove(pair)
                    geom.set("contype", "0")
                    geom.set("conaffinity", "0")
                elif "native_surface_in_pcb_mm" in entry:
                    w, x, y, z = quat
                    normal = np.array(
                        [
                            2 * (x * z + w * y),
                            2 * (y * z - w * x),
                            1 - 2 * (x * x + y * y),
                        ]
                    )
                    shift = (
                        0.001
                        * (meta["thickness_mm"] - entry["native_surface_in_pcb_mm"])
                        * normal
                    )
                    geom.set(
                        "pos",
                        format_numbers(
                            np.fromstring(geom.get("pos", "0 0 0"), sep=" ") + shift
                        ),
                    )
        add_instance(
            root,
            name,
            site,
            ground,
            meta["sizes"] + [meta.get("auxiliary", 0)],
            outputs=entry.get("outputs", OUTPUTS),
            traction_offset=entry.get("traction_userdata_offset"),
        )
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", type=Path)
    p.add_argument("prepared", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--mounts", type=Path, default=ROOT / "g1_mounts.json")
    p.add_argument("--ground", default="ground")
    p.add_argument("--add-ground", action="store_true")
    p.add_argument("--initial-lift-m", type=float, default=0)
    a = p.parse_args()
    mounting(
        a.host,
        a.prepared,
        a.destination,
        json.loads(a.mounts.read_text()),
        a.ground,
        a.add_ground,
        a.initial_lift_m,
    )
