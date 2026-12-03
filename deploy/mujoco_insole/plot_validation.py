"""Plot measured force curves and compare two independently integrated gait trajectories."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plots(bench, observer, proxy, out):
    out.mkdir(parents=True, exist_ok=True)
    with bench.open() as f:
        curves = list(csv.DictReader(f))
    fig, axes = plt.subplots(
        3, 4, figsize=(12, 8), layout="constrained", sharex=True, sharey=True
    )
    for idx, ax in enumerate(axes.flat):
        if idx == 11:
            ax.axis("off")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            ax.legend(handles, labels, loc="center", frameon=False)
            continue
        for law, color in (
            ("log_neo_hookean", "#127875"),
            ("stable_neo_hookean", "#b86429"),
        ):
            r = [s for s in curves if s["law"] == law and int(s["point"]) == idx + 1]
            depth = [float(s["depth_mm"]) for s in r]
            if law.startswith("log"):
                ax.plot(
                    depth,
                    [-float(s["ATI_Fz_N"]) for s in r],
                    color="#24292e",
                    marker=".",
                    lw=1.3,
                    label="ATI",
                )
            ax.plot(
                depth,
                [-float(s["held_out_PCB_Fz_N"]) for s in r],
                color=color,
                ls="-" if law.startswith("log") else "--",
                lw=1.6,
                label=law.split("_")[0] + " FEM",
            )
        ax.set_title(f"Site {idx + 1}")
        ax.grid(alpha=0.2)
    fig.suptitle("Forefoot ball indentation  ·  held-out site predictions", fontsize=15)
    fig.supxlabel("Depth from local contact (mm)")
    fig.supylabel("Compressive force (N)")
    fig.savefig(out / "ati_curves.png", dpi=145)
    plt.close(fig)
    with np.load(observer / "walk.npz") as ref, np.load(proxy / "walk.npz") as actual:
        t = ref["time_s"]
        np.testing.assert_array_equal(t, actual["time_s"])
        a, b = ref["native_vertical_N"], actual["support_vertical_N"]
        fig, axes = plt.subplots(
            2, 1, figsize=(11, 5.5), layout="constrained", sharex=True
        )
        for i, (ax, label) in enumerate(zip(axes, ("Left", "Right"))):
            ax.plot(t, a[:, i], color="#343c46", lw=1.4, label="Native contact")
            ax.plot(t, b[:, i], color="#207e83", lw=1.2, label="Proxy support")
            ax.axvline(1, color="#807d79", ls=":", lw=1)
            ax.set_ylabel(label + " vertical force (N)")
            ax.grid(axis="y", alpha=0.2)
        axes[0].legend(ncol=2, frameon=False)
        axes[1].set_xlabel("Simulation time (s)")
        fig.suptitle(
            "G1 free walking  ·  identical clocks and command, independently integrated poses",
            fontsize=14,
        )
        fig.savefig(out / "gait_comparison.png", dpi=155)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bench", "observer", "proxy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    plots(args.bench, args.observer, args.proxy, args.out)
