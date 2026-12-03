"""Index acquired channel vectors and estimate repeatability without counting copied sweeps twice."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fit_proxy import save_case
from prepare import ROOT, hall_rows


def read_frame(f):
    with np.load(f) as d:
        ids = [int(str(v)[1:]) - 1 for v in d["sensor_ids"]]
        if sorted(ids) != list(range(112)):
            raise ValueError(f"invalid sensor IDs in {f}")
        field = d["delta_uT"][np.argsort(ids)].astype(float)
        if field.shape != (112, 3) or not np.isfinite(field).all():
            raise ValueError(f"invalid Hall field in {f}")
    return field


def channel_groups(field, xy):
    amp = np.linalg.norm(field, axis=-1)
    order = np.argsort(-amp)
    radius = np.linalg.norm(xy - xy[order[0]], axis=1)
    return dict(peak=order[:1], secondary=order[1:5], far=np.flatnonzero(radius >= 30))


def collect(main, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(main.open()))
    sites = sorted({int(r["point"]) for r in rows})
    depths = sorted({float(r["target_mm"]) for r in rows})
    assert len(rows) == 352
    fields = np.full((len(sites), len(depths), 112, 3), np.nan)
    keys = {}
    unique = defaultdict(dict)
    xyz = {}
    cfg = json.loads((ROOT / "settings.json").read_text())
    _, geom = hall_rows(cfg, ROOT)
    xy = geom[:, :2]
    for r in rows:
        s = sites.index(int(r["point"]))
        j = depths.index(float(r["target_mm"]))
        key = (float(r["u_mm"]), float(r["v_mm"]), depths[j])
        a = read_frame(main.parent / r["hall_file"])
        fields[s, j] = a
        keys[key] = (s, j)
        xyz[key] = np.array([float(r["x_mm"]), float(r["y_mm"])])
        unique[key][hashlib.sha256(a.tobytes()).hexdigest()] = a
    assert np.isfinite(fields).all()
    excluded = []
    for path in sorted(main.parent.parent.glob("forefoot*/summary.csv")):
        if path == main:
            continue
        for r in csv.DictReader(path.open()):
            key = tuple(float(r[k]) for k in ("u_mm", "v_mm", "target_mm"))
            f = path.parent / r["hall_file"]
            if key not in keys or not f.is_file():
                continue
            if (
                np.linalg.norm(
                    np.array([float(r["x_mm"]), float(r["y_mm"])]) - xyz[key]
                )
                > 0.25
            ):
                excluded.append(str(f))
                continue
            try:
                a = read_frame(f)
            except (ValueError, KeyError):
                excluded.append(str(f))
                continue
            unique[key][hashlib.sha256(a.tobytes()).hexdigest()] = a
    repeat = []
    baseline = []
    sds = defaultdict(list)
    peak_spread = []
    for s in range(len(sites)):
        a = fields[s, 0]
        baseline.append(
            dict(
                point=sites[s],
                peak_vector_uT=float(np.linalg.norm(a, axis=1).max()),
                component_RMS_uT=float(np.mean(a**2) ** 0.5),
            )
        )
    for key, (s, j) in sorted(keys.items()):
        frames = list(unique[key].values())
        ref = fields[s, j]
        groups = channel_groups(ref, xy)
        ds = {}
        if len(frames) >= 2:
            std = np.std(frames, axis=0, ddof=1)
            peak_spread.append(float(np.linalg.norm(std[groups["peak"][0]])))
            for k, ids in groups.items():
                ds[k] = float(np.sqrt(np.mean(std[ids] ** 2)))
                sds[k].append(ds[k])
        repeat.append(
            dict(
                point=sites[s],
                depth_mm=depths[j],
                unique_Hall_acquisitions=len(frames),
                group_component_SD_uT=ds,
            )
        )
    save_case(
        out / "bench_arrays.npz",
        hall_uT=fields,
        depths=depths,
        sites=sites,
        chip_xy_mm=xy,
    )
    noise = max(r["component_RMS_uT"] for r in baseline)
    # One predeclared conservative instrument scale per group. Keep the case-level
    # estimates, largest SD and independent depth coverage available for interpretation.
    tolerance = {k: max(noise, max(v)) / 3 for k, v in sds.items()}
    stats = dict(
        baseline=baseline,
        repeats=repeat,
        excluded_files=sorted(set(excluded)),
        replicate_counts_by_depth={
            str(d): sum(
                r["unique_Hall_acquisitions"] >= 2 for r in repeat if r["depth_mm"] == d
            )
            for d in depths
        },
        max_within_site_component_SD_uT={k: max(v) for k, v in sds.items()},
        absolute_group_tolerance_uT=tolerance,
        zero_peak_threshold_uT=max(r["peak_vector_uT"] for r in baseline) / 3,
        peak_vector_tolerance_uT=max(
            max(peak_spread), max(r["peak_vector_uT"] for r in baseline)
        )
        / 3,
        note="Duplicate Hall arrays deduplicated by SHA256. Existing complete channel windows used even in interrupted sweeps; the acquisition with a different dwell can contribute to dispersion. Maximum measured within-site component SD or largest zero component RMS, divided by three. Values are instrument scales; relative convergence also normalises by the measured local amplitude.",
    )
    (out / "repeatability.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    r = collect(a.bench, a.out)
    print(r["absolute_group_tolerance_uT"])
