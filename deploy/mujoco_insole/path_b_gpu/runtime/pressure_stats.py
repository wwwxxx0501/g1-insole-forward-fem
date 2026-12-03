"""Nodal area-weighted pressure summaries from an unprojected walk recorder."""
import argparse
import csv
from pathlib import Path

import numpy as np


def area_quantiles(pressure, weights, probabilities=(0.95, 0.99)):
    if not pressure.size:
        return np.full(len(probabilities), np.nan)
    order = np.argsort(pressure)
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    indices = np.searchsorted(cumulative, np.asarray(probabilities) * cumulative[-1])
    return pressure[order[indices]]


def extract(run, destination):
    with np.load(run / "walk.npz") as walk:
        time = walk["time_s"]
        field_path = run / "native_pressure.npz"
        if field_path.exists():
            with np.load(field_path) as raw:
                pressure, area = raw["pressure_MPa"], raw["area_mm2"]
        else:
            pressure, area = walk["pressure_MPa"], walk["area_mm2"]
        support = walk["support_vertical_N"]
        native = walk["native_vertical_N"]
    if pressure.shape != (len(time), 2, len(area)) or np.any(area <= 0):
        raise ValueError("Area and nodal pressure dimensions or weights disagree")
    if not all(np.isfinite(x).all() for x in (time, support, native, area, pressure)) or pressure.min() < 0:
        raise ValueError("Invalid force, pressure, times or weights")
    header = ["time_s", "foot", "fem_wrench_z_N", "native_z_N", "pressure_integral_N",
              "loaded_area_cm2", "mean_loaded_kPa", "p95_loaded_kPa", "p99_loaded_kPa",
              "p95_whole_kPa", "p99_whole_kPa", "max_kPa"]
    max_err = 0.
    with destination.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for frame, t in enumerate(time):
            for foot, side in enumerate(("L", "R")):
                p = pressure[frame, foot]
                active = p > 0
                active_area = area[active].sum()
                load = p @ area
                max_err = max(max_err, abs(load - support[frame, foot]))
                p_kpa = 1000 * p
                hot = area_quantiles(p_kpa[active], area[active])
                whole = area_quantiles(p_kpa, area)
                row = [t, side, support[frame, foot], native[frame, foot], load,
                       active_area / 100., 1000 * load / active_area if active_area else np.nan,
                       *hot, *whole, p_kpa.max()]
                writer.writerow(["" if isinstance(x, (float, np.floating)) and np.isnan(x) else x for x in row])
    return max_err


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    print(f"max |sum(p*A) - world vertical FEM wrench| = {extract(args.run, args.csv):.8g} N")
