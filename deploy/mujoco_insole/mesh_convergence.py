"""Compare full FEM responses on successively finer meshes at fixed material and loads."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from fit_proxy import ROOT, generate


def refine(edge_mm, out, bench, config):
    settings = json.loads(config.read_text())
    settings["mesh"].update(
        silicone_edge_mm=edge_mm, film_edge_mm=edge_mm, solver="full"
    )
    out.mkdir(exist_ok=True, parents=True)
    config_file = out / "mesh_settings.json"
    config_file.write_text(json.dumps(settings, indent=2) + "\n")
    # Flat compression, +2 degree pitch and the first forefoot ball.
    generate(
        out, bench, 6.2, settings["constitutive"], [0, 9, 13], config_path=config_file
    )


def compare(folders, output):
    rows = []
    reference = None
    for folder in folders:
        cfg = json.loads((folder / "settings.json").read_text())
        fixed = {
            key: cfg[key]
            for key in (
                "constitutive",
                "silicone_mm",
                "silicone_E_MPa",
                "poisson",
                "layers",
            )
        }
        fixed["discretization"] = cfg["mesh"]["discretization"]
        fixed["normal_N_mm3"] = cfg["contact"]["normal_N_mm3"]
        if cfg["mesh"]["solver"] != "full" or (
            reference is not None and reference != fixed
        ):
            raise ValueError(
                "mesh comparison requires the same full FEM, material and load law"
            )
        reference = fixed
        with np.load(folder / "coordinates.npz") as g:
            nodes = len(g["nodes_mm"])
        for group in (0, 9, 13):
            with np.load(folder / f"group_{group:02d}.npz") as d:
                if (d["diagnostics"][:, 4] != 0).any() or d["diagnostics"][
                    :, 2
                ].min() <= 0:
                    raise ValueError(f"Unconverged full FEM result in {folder}")
                for k, depth in enumerate(d["depths"]):
                    w = d["wrench"][k]
                    rows.append(
                        dict(
                            edge_mm=cfg["mesh"]["silicone_edge_mm"],
                            nodes=nodes,
                            group=group,
                            fixture=str(d["kind"]),
                            depth_mm=depth,
                            Fz_N=w[2],
                            Mx_Nm=w[3],
                            My_Nm=w[4],
                            peak_pressure_MPa=float(d["pressure_MPa"][k].max()),
                            min_J=d["diagnostics"][k, 2],
                        )
                    )
    finest = min(r["edge_mm"] for r in rows)
    ref = {(r["group"], r["depth_mm"]): r for r in rows if r["edge_mm"] == finest}
    for r in rows:
        fine = ref[r["group"], r["depth_mm"]]
        r["relative_Fz_vs_finest"] = abs(r["Fz_N"] - fine["Fz_N"]) / abs(fine["Fz_N"])
        r["relative_peak_vs_finest"] = (
            abs(r["peak_pressure_MPa"] - fine["peak_pressure_MPa"])
            / fine["peak_pressure_MPa"]
        )
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--edge-mm", type=float, required=True)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--bench", type=Path, required=True)
    gen.add_argument("--config", type=Path, default=ROOT / "settings.json")
    diff = sub.add_parser("compare")
    diff.add_argument("--inputs", nargs="+", type=Path, required=True)
    diff.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "generate":
        refine(a.edge_mm, a.out, a.bench, a.config)
    else:
        compare(a.inputs, a.out)
