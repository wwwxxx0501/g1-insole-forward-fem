"""Profile two elastic moduli on full FEM curves at fixed mesh, contact and Poisson ratio."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from joint_moduli import same_fixture
from joint_moduli_sensitivity import MeshEnergy
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import minimize_scalar

REFERENCE_S = 0.16
SITES = np.arange(11)


def measured(base):
    src = base / "data/experiments/forefoot_deep_20261129_complete_mhew8vor/summary.csv"
    with src.open() as f:
        rows = sorted(
            csv.DictReader(f), key=lambda v: (int(v["point"]), float(v["target_mm"]))
        )
    y = -np.array([float(v["local_fz_n"]) for v in rows]).reshape(11, 32)
    d = np.array([float(v["target_mm"]) for v in rows]).reshape(11, 32)
    np.testing.assert_array_equal(d, np.broadcast_to(d[0], d.shape))
    np.testing.assert_array_equal(
        [int(v["point"]) for v in rows], np.repeat(SITES + 1, 32)
    )
    return d[0], y


def sources(base, study):
    archive = sorted((base / "moduli").glob("log_neo_hookean_h1.5_E*"))
    folders = [
        p
        for p in (study / "trials").glob("s*_f*")
        if all((p / f"{i}_yaw0.npz").is_file() for i in range(1, 12))
    ]
    return archive + sorted(folders)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


class Response:
    """Profile overall stiffness at each film/silicone ratio with a numerical radial tangent."""

    def __init__(self, records, use_material_tangent=True):
        records = sorted(records, key=lambda v: v["p"][1] / v["p"][0])
        self.r = np.array([np.log(v["p"][1] / v["p"][0]) for v in records])
        if np.any(np.diff(self.r) < 1e-7):
            raise ValueError("repeated material ratios")
        A = []
        B = []
        for rec in records:
            s, f = rec["p"]
            grad = rec["jac"]
            radial = grad[:, :, 0] + (f / s) * grad[:, :, 1]
            A.append(rec["load"] + (REFERENCE_S - s) * radial)
            B.append(radial)
        self.radial = PchipInterpolator(self.r, B, axis=0, extrapolate=False)
        if use_material_tangent:
            # At the actual material pair, dF/dlog(f/s) at fixed s equals f*dF/df.
            # Translate the slope to the common reference silicone modulus.
            dB = self.radial.derivative()(self.r)
            slopes = [
                v["p"][1] * v["jac"][:, :, 1] + (REFERENCE_S - v["p"][0]) * db
                for v, db in zip(records, dB)
            ]
            self.shape = CubicHermiteSpline(
                self.r, A, slopes, axis=0, extrapolate=False
            )
        else:
            self.shape = PchipInterpolator(self.r, A, axis=0, extrapolate=False)

    def profile(self, logr, y, sites):
        f = self.shape(logr)
        b = self.radial(logr)
        z = float(np.sum((y[sites] - f[sites]) * b[sites]) / np.sum(b[sites] ** 2))
        s = max(1e-7, REFERENCE_S + z)
        predicted = f + (s - REFERENCE_S) * b
        return rms(predicted[sites] - y[sites]), s, predicted

    def fit(self, y, sites):
        candidates = list(self.r)
        for lo, hi in zip(self.r, self.r[1:]):
            fun = lambda t: self.profile(t, y, sites)[0]
            candidates.append(
                minimize_scalar(
                    fun, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}
                ).x
            )
        lr = min(candidates, key=lambda t: self.profile(t, y, sites)[0])
        rmse, s, pred = self.profile(lr, y, sites)
        return dict(
            silicone_MPa=s,
            film_MPa=s * np.exp(lr),
            log_ratio=lr,
            rmse_N=rmse,
            at_ratio_boundary=bool(np.isclose(lr, self.r[[0, -1]], atol=1e-6).any()),
        ), pred


def read_records(base, study, eigen, folders):
    engine = MeshEnergy(base, study, eigen)
    d, y = measured(base)
    results = []
    for folder in folders:
        same_fixture(folder, folders[0])
        with np.load(engine.process(folder)) as a:
            np.testing.assert_array_equal(a["depth_mm"], d)
            grad = a["load_sensitivity_N_per_MPa"].copy()
            grad[:, 0] = 0.0
            results.append(
                dict(
                    name=folder.name,
                    p=a["moduli_MPa"],
                    load=a["load_N"],
                    jac=grad,
                    work_check_RMSE_N=rms(a["depth_derivative_error_N"]),
                )
            )
    return results, y


def fit(base, study, eigen):
    folders = sources(base, study)
    records, y = read_records(base, study, eigen, folders)
    model = Response(records)
    best, pred = model.fit(y, SITES)
    held = []
    folds = []
    for i in SITES:
        v, f = model.fit(y, SITES[SITES != i])
        held.append(f[i])
        folds.append(v)
    actual = []
    for v in records:
        lr = np.log(v["p"][1] / v["p"][0])
        rmse, s, _ = model.profile(lr, y, SITES)
        actual.append(
            dict(
                name=v["name"],
                silicone_MPa=v["p"][0],
                film_MPa=v["p"][1],
                ratio=np.exp(lr),
                native_RMSE_N=rms(v["load"] - y),
                radially_profiled_RMSE_N=rmse,
                profiled_silicone_MPa=s,
                work_check_RMSE_N=v["work_check_RMSE_N"],
            )
        )
    res = dict(
        fit=best,
        folds=folds,
        held_out_RMSE_N=rms(held - y),
        sites_RMSE_N=np.sqrt(np.mean((held - y) ** 2, axis=1)).tolist(),
        anchors=actual,
    )
    return res, model, records, y, pred, np.array(held)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "study", "eigen"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    t, *_ = fit(a.base, a.study, a.eigen)
    out = a.study / "design.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(t, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    print("fit", t["fit"], "held out", t["held_out_RMSE_N"], flush=True)
    for v in t["anchors"]:
        print(
            v["name"],
            "profile",
            v["radially_profiled_RMSE_N"],
            v["profiled_silicone_MPa"],
            flush=True,
        )
