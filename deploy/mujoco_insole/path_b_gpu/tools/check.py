"""Check the 21-step free landing against the matching implementation's archived fields."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check(run):
    meta = json.loads((run / "build.json").read_text())
    ref = ROOT / "reference" / meta["variant"]
    audit = json.loads((run / "audit.json").read_text())
    info = json.loads((run / "run.json").read_text())
    if (audit["steps"] != 21 or not audit["finite"] or audit["min_J"] <= 0
            or any(audit["support_failures"] + audit["hall_failures"])
            or info["trajectory_kind"] != "free_closed_loop" or info["motion_case"] is not None
            or info["timestep_s"] != .001 or info["sensor_Hz"] != 50 or info["mode"] != "coupled"):
        raise ValueError("Use a successful 21-step default free landing at 1 ms / 50 Hz")

    def rows(path):
        with (path / "per_step.csv").open() as f:
            return list(csv.DictReader(f))

    def values(table, key):
        return np.array([[float(row[f"{foot}_{key}"]) for foot in ("left", "right")] for row in table])

    a, b = rows(run), rows(ref)
    if len(a) != len(b) or len(a) != 21:
        raise ValueError("Step count mismatch")
    np.testing.assert_array_equal([float(x["t_s"]) for x in a], [float(x["t_s"]) for x in b])
    measures = {"Fz_N": (float(np.max(abs(values(a, "Fz_N") - values(b, "Fz_N")))), .01),
                "support_residual_N": (float(np.max(abs(values(a, "support_residual_N")))), 1e-5)}
    with np.load(run / "walk.npz") as candidate, np.load(ref / "walk.npz") as baseline:
        for key in ("time_s", "film_node", "area_mm2"):
            np.testing.assert_array_equal(candidate[key], baseline[key])
        for key in ("pressure_MPa", "wrench_PCB", "film_mm", "hall_diagnostics"):
            if candidate[key].shape != baseline[key].shape:
                raise ValueError(f"Unexpected {key} shape")
        w = abs(candidate["wrench_PCB"] - baseline["wrench_PCB"])
        measures.update(force_N=(float(w[..., :3].max()), .01),
                        moment_Nm=(float(w[..., 3:].max()), .001),
                        pressure_MPa=(float(abs(candidate["pressure_MPa"] - baseline["pressure_MPa"]).max()), .0001),
                        film_mm=(float(np.linalg.norm(candidate["film_mm"] - baseline["film_mm"], axis=-1).max()), .001),
                        film_residual_N=(float(abs(candidate["hall_diagnostics"][..., 0]).max()), 1e-5))
        if "hall_absolute_uT" in candidate or json.loads((run / "settings.json").read_text())["hall"]["output"] != "delta":
            raise ValueError("The 21-step mechanics reference check expects the default delta-mode fixture")
        hall = candidate["hall_delta_uT"]
        if hall.shape != (2, 2, 112, 3) or not np.isfinite(hall).all():
            raise ValueError("Invalid bilateral Hall frames")
        if np.any(hall[0]) or not np.any(hall[1]):
            raise ValueError("Expected an unloaded delta frame followed by a loaded Hall frame")
        peaks = values(a, "hall_peak_uT")
        np.testing.assert_array_equal(peaks[:20], np.zeros((20, 2)))
        np.testing.assert_allclose(peaks[20], np.max(np.linalg.norm(hall[1], axis=-1), axis=1))
    failed = [k for k, (value, limit) in measures.items() if not np.isfinite(value) or value > limit]
    print(json.dumps(dict(variant=meta["variant"], maxima_and_limits=measures, failed=failed), indent=2))
    return bool(failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    raise SystemExit(check(p.parse_args().run))
