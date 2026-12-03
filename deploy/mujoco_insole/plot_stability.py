"""Plot measured scan results, explicitly distinguishing unfinished and rejected runs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm


def plot(directory):
    rows = []
    summary = directory / "stability.csv"
    completed = {}
    if summary.exists():
        with summary.open() as f:
            completed = {
                (float(r["dt_ms"]), float(r["zeta"])): r for r in csv.DictReader(f)
            }
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    values = np.zeros((3, 5), dtype=int)
    for i, dt in enumerate((0.25, 0.5, 1.0)):
        for j, z in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            rec = completed.get((dt, z), {})
            stem = directory / f"dt{dt:g}_z{z:g}"
            if (stem / "stability.json").exists():
                progress = json.loads((stem / "stability.json").read_text())
            else:
                progress = {}
            reached = progress.get("time_s")
            first = progress.get("first_failed_frame_s")
            failures = progress.get("failed_foot_frames", [])
            passed = rec.get("stable") == "True"
            category = (
                3
                if passed
                else 2
                if first is not None or rec
                else 1
                if reached is not None
                else 0
            )
            values[i, j] = category
            text = "pending" if reached is None else f"{reached:.3f} s"
            if first is not None:
                text = f"fail @ {first:.4f} s"
            if passed:
                text = "PASS  6.0 s"
            ax.text(j, i, text, ha="center", va="center", fontsize=9)
            rows.append(
                dict(
                    dt_ms=dt,
                    zeta=z,
                    reached_s=reached,
                    first_failed_s=first,
                    observed_failed_foot_frames=sum(failures) if failures else None,
                    final_failed_foot_frames=rec.get("full_run_failed_foot_frames"),
                    observed_median_step_ms=progress.get("median_step_ms"),
                    min_J=progress.get("min_J"),
                    complete=rec.get("six_seconds") == "True",
                    status=["pending", "running", "rejected", "pass"][category],
                )
            )
    cmap = ListedColormap(["#f1f2f4", "#daeaf4", "#f3cbbd", "#b9dfc9"])
    ax.imshow(
        values,
        cmap=cmap,
        norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
        aspect="auto",
    )
    ax.set_xticks(range(5), [0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_yticks(range(3), [0.25, 0.5, 1.0])
    ax.set_xlabel("Damping ratio")
    ax.set_ylabel("Physics timestep (ms)")
    ax.set_title("G1 two-way contact · six seconds with zero fallback")
    with (directory / "scan_status.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    fig.savefig(directory / "stability.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    plot(p.parse_args().directory)
