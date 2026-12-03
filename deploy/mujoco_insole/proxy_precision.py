"""Generate extra mixed training loads and test the spatially joint proxy against frozen full FEM."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_forces import static_records, tilt_metrics
from fit_proxy import InfeasiblePressureFit, fit, generate
from joint_proxy import TRAIN_ANGLES
from qualification import score_static


def evaluate(base, bench, config, mesh, layout, legacy):
    out = base / "output"
    r = json.loads((out / "T3.json").read_text())
    if r["frozen_edge_mm"] is None:
        old = json.loads(legacy.read_text())
        return dict(
            status="unverified",
            reason="No mesh with demonstrated mechanical and Hall convergence and transferable E. No replacement curve issued.",
            previous_released_holdout={
                k: old[k]
                for k in ("Fz", "max_abs_Fz_error_N", "peak_matches_or_neighbors")
            },
            blocked_by=["T2", "T3"],
            training_additional_angles=TRAIN_ANGLES,
            independent_group_ids=list(range(28, 32)),
        )
    if config is None or mesh is None or layout is None:
        raise ValueError("a qualified proxy fit requires --config, --mesh and --layout")
    cfg = json.loads(config.read_text())
    h = r["frozen_edge_mm"]
    two = json.loads((out / "T2.json").read_text())
    if (
        two["frozen_edge_mm"] != h
        or hashlib.sha256(mesh.read_bytes()).hexdigest()
        != two["meshes"][str(h)]["mesh_sha256"]
    ):
        raise ValueError("the proxy reference requires the frozen T2 tetrahedral mesh")
    law = cfg["constitutive"]
    if cfg["mesh"]["silicone_edge_mm"] != h or not np.isclose(
        cfg["silicone_E_MPa"], r["laws"][law]["meshes"][str(h)]["E_MPa"], rtol=1e-8
    ):
        raise ValueError("wrong mesh or silicone modulus for the qualified fit")
    work = base / "joint"
    train = work / "design"
    cross = work / "cross"
    held = work / "holdout"
    dst = work / "fit"
    for folder, indices in (
        (train, list(range(24))),
        (cross, [24, 25, 26, 27, *range(32, 32 + len(TRAIN_ANGLES))]),
        (held, list(range(28, 32))),
    ):
        generate(
            folder,
            bench,
            6.2,
            law,
            indices,
            config_path=config,
            mesh=mesh,
            mixed=folder != train,
        )
    try:
        fit(
            train,
            bench,
            60,
            extra_design=cross,
            destination=dst,
            layout=layout,
            curve_step=0.1,
            tolerance_fraction=0.989,
            joint_smoothing=0.1,
        )
    except InfeasiblePressureFit as error:
        return dict(
            status="failed",
            reason=str(error),
            training_case_count=297,
            independent_case_count=32,
            points=60,
            graph_regularization=0.1,
        )
    model = dst / "proxy.json"
    primary = static_records(model, train, range(24)) + static_records(
        model, cross, range(24, 28)
    )
    static = score_static(primary)
    additional = static_records(model, cross, range(32, 32 + len(TRAIN_ANGLES)))
    extra = static_records(model, held, range(28, 32))
    score = tilt_metrics(extra)
    assert (
        len(primary) == 169
        and len(extra) == 32
        and len(additional) == 8 * len(TRAIN_ANGLES)
    )
    limits = {
        "uniform": 0.0198,
        "pitch": 0.0297,
        "roll": 0.0297,
        "point": 0.0495,
        "mixed": 0.0297,
    }
    ok = all(
        rec["pass"] and rec["Fz"]["max_relative_error"] <= limits[k] + 2e-12
        for k, rec in static.items()
    )
    passed = (
        ok
        and score["Fz"] < 0.10
        and score["max_abs_Fz_error_N"] < 20
        and score["peak_matches_or_neighbors"] >= 30
    )
    return dict(
        status="passed" if passed else "failed",
        preserved_169=bool(ok),
        static=static,
        additional_training=tilt_metrics(additional),
        holdout=score,
        training_additional_angles=TRAIN_ANGLES,
        all_holdout_rows=extra,
        points=60,
        graph_regularization=0.1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--bench", required=True, type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--layout", type=Path)
    p.add_argument("--legacy-holdout", required=True, type=Path)
    a = p.parse_args()
    r = evaluate(a.base, a.bench, a.config, a.mesh, a.layout, a.legacy_holdout)
    (a.base / "output/T5.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
    print(r["status"])
