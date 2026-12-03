"""Differentiate layer energies along the exact T3 indentation path (envelope theorem)."""

import argparse
import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
from fit_proxy import bench_points, save_case
from joint_moduli import ROOT, material


class MeshEnergy:
    def __init__(self, base, study, eigen):
        self.study = study
        self.base = base
        lib = study / "log_layer_energy.so"
        source = ROOT / "joint_moduli_energy.cc"
        if not lib.exists() or lib.stat().st_mtime < source.stat().st_mtime:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-fopenmp",
                    "-DNDEBUG",
                    "-I" + str(eigen),
                    str(source),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
        self.lib = ctypes.CDLL(str(lib.resolve()))
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.log_layer_energy.argtypes = [
            ctypes.c_int,
            i32,
            i32,
            f64,
            f64,
            f32,
            ctypes.c_double,
            f64,
        ]
        with np.load(base / "mesh/refined1.5.npz") as m:
            x = m["nodes"]
            self.cells = np.ascontiguousarray(m["cells"], np.int32)
            self.mat = np.ascontiguousarray(m["material"], np.int32)
        edge = (x[self.cells[:, 1:]] - x[self.cells[:, :1]]).transpose(0, 2, 1)
        self.vol = np.ascontiguousarray(abs(np.linalg.det(edge)) / 6)
        self.inv = np.ascontiguousarray(np.linalg.inv(edge))
        self.xy = bench_points(
            base
            / "data/experiments/forefoot_deep_20261129_complete_mhew8vor/summary.csv"
        )

    def process(self, folder):
        out = self.study / "energy" / (folder.name + ".npz")
        out.parent.mkdir(exist_ok=True, parents=True)
        if out.exists():
            return out
        p = material(folder)
        cfg = json.loads((folder / "settings.json").read_text())
        nu = cfg["poisson"]
        with np.load(folder / "coordinates.npz") as geo:
            top = geo["top_node_ids"]
            pts = geo["nodes_mm"][top]
            area = geo["area_mm2"]
        E = []
        penalties = []
        fz = []
        minJ = []
        for site in range(1, 12):
            u = np.load(folder / f"{site}_seeds.npy", mmap_mode="r")
            with np.load(folder / f"{site}_yaw0.npz") as raw:
                d = raw["depths"]
                force = -raw["wrench"][:, 2]
                diagnostics = raw["diagnostics"]
            layer = []
            contact = []
            jmin = []
            for i, depth in enumerate(d):
                v = np.empty(3)
                rc = self.lib.log_layer_energy(
                    len(self.cells),
                    self.cells,
                    self.mat,
                    self.vol,
                    self.inv,
                    u[i],
                    nu,
                    v,
                )
                assert rc == 0 and abs(v[2] - diagnostics[i, 2]) < 2e-5
                layer.append(v[:2])
                jmin.append(v[2])
                center = np.r_[self.xy[site], pts[:, 2].max() + 6.2 - depth]
                vxyz = pts + u[i].reshape(-1, 3)[top] - center
                radius = np.linalg.norm(vxyz, axis=1)
                pen = np.maximum(6.2 - radius, 0.0)
                kn = cfg["contact"]["normal_N_mm3"]
                reaction = -np.sum(area * kn * pen * vxyz[:, 2] / radius)
                assert abs(reaction - force[i]) < 2e-4, (
                    reaction,
                    force[i],
                    site,
                    depth,
                )
                contact.append(0.5 * kn * area.dot(pen**2))
            E.append(layer)
            penalties.append(contact)
            fz.append(force)
            minJ.append(jmin)
        E = np.array(E)
        total = E @ p + penalties
        sens = np.gradient(E, d, axis=1, edge_order=2)
        residual = np.gradient(total, d, axis=1, edge_order=2) - fz
        save_case(
            out,
            moduli_MPa=p,
            depth_mm=d,
            load_N=fz,
            energy_per_MPa=E,
            penalty_energy_Nmm=penalties,
            load_sensitivity_N_per_MPa=sens,
            depth_derivative_error_N=residual,
            min_J=minJ,
        )
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "study", "eigen"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    a = parser.parse_args()
    evaluator = MeshEnergy(a.base, a.study, a.eigen)
    for folder in a.folders:
        print(evaluator.process(folder), flush=True)
