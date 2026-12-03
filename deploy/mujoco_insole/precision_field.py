"""Evaluate Duffy magnetic volume integrals on converged film displacements in PCB mm."""

import argparse
import ctypes
import json
from pathlib import Path

import mujoco
import numpy as np
from fit_proxy import save_case
from prepare import hall_rows


def rule(order):
    if order == 1:
        return np.full((1, 4), 0.25), np.ones(1)
    p, w = np.polynomial.legendre.leggauss(order)
    p = (p + 1) / 2
    a, b, c = np.meshgrid(p, p, p, indexing="ij")
    weight = np.einsum("i,j,k->ijk", w, w, w) * 0.75 * a * a * b
    return np.stack([1 - a, a * (1 - b), a * b * (1 - c), a * b * c], axis=-1).reshape(
        -1, 4
    ), weight.ravel()


def field_sum(pos, moment, chips, lib):
    if lib:
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        fn = lib.dipole_field
        fn.argtypes = [ptr, ptr, ctypes.c_int, ptr, ctypes.c_int, ptr]
        out = np.empty_like(chips)
        rc = fn(
            np.ascontiguousarray(pos),
            np.ascontiguousarray(moment),
            len(pos),
            np.ascontiguousarray(chips),
            len(chips),
            out,
        )
        if rc:
            raise RuntimeError(f"CUDA integration failed, code {rc}")
        return out
    out = []
    for chip in chips:
        r = chip - pos
        rr = np.einsum("ij,ij->i", r, r)
        if rr.min() < 1e-14:
            raise ValueError("Hall overlaps a source")
        dot = np.einsum("ij,ij->i", moment, r)
        out.append(
            np.sum(
                (3 * (dot / rr)[:, None] * r - moment) / (rr * np.sqrt(rr))[:, None],
                axis=0,
            )
        )
    return np.array(out)


class FilmField:
    def __init__(self, folder, order, lib=None):
        with np.load(folder / "film.npz") as data:
            self.cells = data["tet"]
            self.nodes = data["x"]
            self.layer = data["layer"]
        self.ref = self.nodes[self.cells]
        e = self.ref[:, 1:] - self.ref[:, :1]
        self.inverse = np.linalg.inv(e)
        self.volume = np.abs(np.linalg.det(e)) / 6
        self.bary, self.weights = rule(order)
        self.cfg = json.loads((folder / "settings.json").read_text())
        _, chips = hall_rows(self.cfg, folder)
        self.chips = chips[:, :3].copy()
        self.gain = chips[:, 7:10].copy()
        self.rotation = []
        for chip in chips:
            mat = np.empty(9)
            mujoco.mju_quat2Mat(mat, chip[3:7])
            self.rotation.append(mat.reshape(3, 3))
        self.lib = ctypes.CDLL(str(lib.resolve())) if lib else None
        self.zero = {}

    def absolute(self, u, period, br, height, phase):
        layer = self.cfg["layers"][0]
        if len(self.cfg["layers"]) != 1:
            raise ValueError("Single-layer calibration fixture required")
        axis = 0 if layer["axis"] == "x" else 1
        chip = self.chips.copy()
        chip[:, 2] += height - self.cfg["hall"]["sensitive_z_mm"]
        cur = (self.nodes + u)[self.cells]
        F = np.einsum("eij,ejk->eki", self.inverse, cur[:, 1:] - cur[:, :1])
        result = np.zeros_like(chip)
        # Keep GPU and host scratch space bounded independently of total tetrahedra.
        span = max(1, 196608 // len(self.weights))
        for i in range(0, len(cur), span):
            sl = slice(i, i + span)
            pos = np.einsum("qa,eaj->eqj", self.bary, cur[sl])
            x = self.ref[sl, :, axis] @ self.bary.T
            angle = 2 * np.pi * (
                x - self.cfg["phase_origin_xy_mm"][axis]
            ) / period + np.deg2rad(phase)
            mag = np.zeros_like(pos)
            mag[:, :, axis] = np.sin(angle)
            mag[:, :, 2] = np.cos(angle)
            mag = np.einsum("eij,eqj->eqi", F[sl], mag)
            mag *= ((br * 1e6 / (4 * np.pi)) * self.volume[sl, None] * self.weights)[
                ..., None
            ]
            result += field_sum(pos.reshape(-1, 3), mag.reshape(-1, 3), chip, self.lib)
        return self.gain * np.einsum("hji,hj->hi", self.rotation, result)

    def delta(self, u, period=None, br=None, height=None, phase=None):
        layer = self.cfg["layers"][0]
        args = (
            layer["period_mm"] if period is None else period,
            layer["Br_T"] if br is None else br,
            self.cfg["hall"]["sensitive_z_mm"] if height is None else height,
            layer["phase_deg"] if phase is None else phase,
        )
        if args not in self.zero:
            self.zero[args] = self.absolute(np.zeros_like(u), *args)
        return self.absolute(u, *args) - self.zero[args]


def process(folder, out, order, cases, lib):
    out.mkdir(exist_ok=True, parents=True)
    engine = FilmField(folder, order, lib)
    for case in cases:
        target = out / f"{case}_q{order}.npz"
        if target.exists():
            continue
        with np.load(folder / f"{case}_yaw0.npz") as src:
            assert (
                not np.any(src["diagnostics"][:, 4])
                and src["diagnostics"][:, 2].min() > 0
            )
            field = [engine.delta(v) for v in src["film_u"]]
            save_case(
                target,
                hall_uT=field,
                depths=src["depths"],
                wrench=src["wrench"],
                solverinfo=src["solverinfo"],
            )
        print(target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--lib", type=Path)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--cases", nargs="+", required=True)
    a = p.parse_args()
    process(a.folder, a.out, a.order, a.cases, a.lib)
