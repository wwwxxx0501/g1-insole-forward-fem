"""Audit the paired native force replays and profile the two-modulus inverse problem."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from joint_moduli import LAW, material, same_fixture
from joint_moduli_check import check_folder, parameters
from joint_moduli_fit import (
    REFERENCE_S,
    SITES,
    Response,
    fit,
    measured,
    read_records,
    rms,
)
from joint_moduli_sensitivity import MeshEnergy


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(base, study, design, kind, depths):
    common, held = parameters(base, design, kind)
    ref = next((base / "moduli").glob("log_neo_hookean_h1.5_E*"))
    curves = []
    diagnostics = []
    libs = set()
    for pairs in ([common] * len(SITES), held):
        f = []
        for i, pair in enumerate(pairs, 1):
            folder = check_folder(study, pair)
            same_fixture(folder, ref)
            np.testing.assert_allclose(material(folder), pair, rtol=5e-9)
            with np.load(folder / f"{i}_yaw0.npz") as a:
                np.testing.assert_array_equal(a["depths"], depths)
                assert np.all(a["solverinfo"] == [178098, 1])
                f.append(-a["wrench"][:, 2])
                diagnostics.extend(a["diagnostics"])
                libs.add(str(a["library_sha256"]))
        curves.append(np.array(f))
    d = np.asarray(diagnostics)
    assert (
        np.isfinite(curves).all()
        and not np.any(d[:, 4])
        and np.all(d[:, 2] > 0)
        and np.max(d[:, 0]) <= 1.00001e-5
    )
    return curves, dict(
        frames=len(d),
        failed_frames=int(d[:, 4].sum()),
        min_J=float(d[:, 2].min()),
        max_nodal_residual_N=float(d[:, 0].max()),
        library_sha256=sorted(libs),
    )


def bootstrap(model, y, weights):
    grid = np.unique(np.r_[np.linspace(model.r[0], model.r[-1], 1201), model.r])
    a, b = model.shape(grid), model.radial(grid)
    diff = y - a
    bb = (b * b).sum(axis=2)
    by = (b * diff).sum(axis=2)
    dd = (diff * diff).sum(axis=2)
    g, h, d = by @ weights.T, bb @ weights.T, dd @ weights.T
    z = np.maximum(-REFERENCE_S + 1e-7, g / h)
    score = d + z * (z * h - 2 * g)
    idx = np.argmin(score, axis=0)
    es = REFERENCE_S + z[idx, np.arange(len(weights))]
    ef = es * np.exp(grid[idx])
    ci = lambda a: np.percentile(a, [2.5, 50, 97.5]).tolist()
    return dict(
        resamples=len(weights),
        seed=20261130,
        percentiles=[2.5, 50, 97.5],
        silicone_MPa=ci(es),
        film_MPa=ci(ef),
        lower_ratio_boundary_fraction=float(np.mean(idx == 0)),
        upper_ratio_boundary_fraction=float(np.mean(idx == len(grid) - 1)),
        search_ratio_interval=np.exp(model.r[[0, -1]]).tolist(),
    ), grid


def collect(base, study, eigen, out, design_path):
    design = json.loads(design_path.read_text())
    live, model, records, y, pred, cvpred = fit(base, study, eigen)
    for old, current in zip(
        [design["fit"], *design["folds"]], [live["fit"], *live["folds"]], strict=True
    ):
        np.testing.assert_allclose(
            [old["silicone_MPa"], old["film_MPa"]],
            [current["silicone_MPa"], current["film_MPa"]],
            rtol=3e-8,
            atol=1e-12,
        )
    d, _ = measured(base)
    target = (
        base / "data/experiments/forefoot_deep_20261129_complete_mhew8vor/summary.csv"
    )
    config = json.loads(
        (
            check_folder(study, parameters(base, design, "fixed")[0]) / "metadata.json"
        ).read_text()
    )
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    data = dict(depth_mm=d, site=np.arange(1, 12), measured_compression_N=y)
    diag = {}
    sites = [dict(site=int(i + 1)) for i in SITES]
    for kind in ("fixed", "joint"):
        (f, h), diag[kind] = native(base, study, design, kind, d)
        p, fold = parameters(base, design, kind)
        data.update(
            {
                kind + "_fit_N": f,
                kind + "_heldout_N": h,
                kind + "_heldout_moduli_MPa": np.array(fold),
            }
        )
        res = dict(
            silicone_MPa=p[0],
            film_MPa=p[1],
            in_sample_RMSE_N=rms(f - y),
            held_out_RMSE_N=rms(h - y),
        )
        results[kind] = res
        for i in SITES:
            sites[i].update(
                {
                    kind + "_held_silicone_MPa": fold[i][0],
                    kind + "_held_film_MPa": fold[i][1],
                    kind + "_in_sample_RMSE_N": rms(f[i] - y[i]),
                    kind + "_heldout_RMSE_N": rms(h[i] - y[i]),
                }
            )
    assert (
        diag["fixed"]["library_sha256"] == diag["joint"]["library_sha256"]
        and len(diag["joint"]["library_sha256"]) == 1
    )
    for v in sites:
        v["heldout_improvement_N"] = (
            v["fixed_heldout_RMSE_N"] - v["joint_heldout_RMSE_N"]
        )
    write_csv(out / "site_errors.csv", sites)
    orig = json.loads((base / "output/T3.json").read_text())["laws"][LAW]["meshes"][
        "1.5"
    ]
    diff = {}
    for key in ("in_sample_RMSE_N", "held_out_RMSE_N"):
        n = results["fixed"][key] - results["joint"][key]
        diff[key] = dict(
            reduction_N=n, reduction_percent=100 * n / results["fixed"][key]
        )
    weights = np.random.default_rng(20261130).multinomial(11, [1 / 11] * 11, 2000)
    boot, g = bootstrap(model, y, weights)
    mse = lambda k: np.mean((data[k + "_heldout_N"] - y) ** 2, axis=1)
    repl = np.sqrt(weights @ mse("fixed") / 11) - np.sqrt(weights @ mse("joint") / 11)
    diff["heldout_paired_position_resample_N"] = np.percentile(
        repl, [2.5, 50, 97.5]
    ).tolist()
    diff["heldout_sites_improved"] = sum(v["heldout_improvement_N"] > 0 for v in sites)
    prof = []
    for lr in g:
        err, s, _ = model.profile(lr, y, SITES)
        prof.append(
            dict(
                film_to_silicone_ratio=np.exp(lr),
                silicone_MPa=s,
                film_MPa=s * np.exp(lr),
                in_sample_RMSE_N=err,
            )
        )
    write_csv(out / "profile.csv", prof)
    write_csv(out / "fem_anchors.csv", design["anchors"])
    folder = check_folder(study, parameters(base, design, "joint")[0])
    rec = read_records(base, study, eigen, [folder])[0][0]
    j = rec["jac"].reshape(-1, 2)
    norms = np.linalg.norm(j, axis=0)
    normalized = j / norms
    sv = np.linalg.svd(normalized, compute_uv=False)
    cosine = float(normalized[:, 0] @ normalized[:, 1])
    es, ef = rec["p"]
    approx = Response(records, use_material_tangent=False).fit(y, SITES)[0]
    ident = dict(
        jacobian_column_norm_N_per_MPa=norms.tolist(),
        sensitivity_cosine=cosine,
        local_parameter_correlation=-cosine,
        normalized_singular_values=sv.tolist(),
        normalized_condition_number=float(sv[0] / sv[-1]),
        log_modulus_singular_values_N=np.linalg.svd(
            j * [es, ef], compute_uv=False
        ).tolist(),
        position_bootstrap=boot,
        fold_range_MPa=np.column_stack(
            (
                data["joint_heldout_moduli_MPa"].min(axis=0),
                data["joint_heldout_moduli_MPa"].max(axis=0),
            )
        ).tolist(),
        pure_PCHIP_sensitivity_fit=approx,
        native_work_check_RMSE_N=rec["work_check_RMSE_N"],
    )
    comparable = [
        v for v in prof if v["in_sample_RMSE_N"] <= results["fixed"]["in_sample_RMSE_N"]
    ]
    if comparable:
        ident["profile_as_good_as_fixed_film_range_MPa"] = [
            min(v["film_MPa"] for v in comparable),
            max(v["film_MPa"] for v in comparable),
        ]
    errors = dict(
        fixed_original_T3_in_sample_N=orig["in_sample_Fz_RMSE_N"],
        fixed_original_T3_heldout_N=orig["held_out_Fz_RMSE_N"],
        fixed_T3_to_native_heldout_RMS_N=rms(
            data["fixed_heldout_N"] + np.array(orig["predicted_held_out_Fz_N"])
        ),
        joint_response_to_native_in_sample_RMS_N=rms(pred - data["joint_fit_N"]),
        joint_response_to_native_heldout_RMS_N=rms(cvpred - data["joint_heldout_N"]),
        joint_response_to_native_heldout_max_N=float(
            abs(cvpred - data["joint_heldout_N"]).max()
        ),
    )
    dp = data["joint_heldout_moduli_MPa"] - [es, ef]
    linear_delta = np.einsum("idk,ik->id", rec["jac"], dp)
    native_delta = data["joint_heldout_N"] - data["joint_fit_N"]
    errors["sensitivity_finite_material_change_RMS_N"] = rms(
        native_delta - linear_delta
    )
    errors["native_fold_material_change_RMS_N"] = rms(native_delta)
    np.savez_compressed(
        out / "forces.npz", **data, joint_sensitivity_N_per_MPa=rec["jac"]
    )
    np.savez_compressed(
        out / "calibration_curves.npz",
        depth_mm=d,
        site=SITES + 1,
        moduli_MPa=np.stack([v["p"] for v in records]),
        load_N=np.stack([v["load"] for v in records]),
        sensitivity_N_per_MPa=np.stack([v["jac"] for v in records]),
    )
    report = dict(
        law=LAW,
        poisson=0.49,
        silicone_mm=7.0,
        film_mm=0.4,
        mesh_edge_mm=1.5,
        mesh_sha256=config["mesh_sha256"],
        summary_sha256=digest(target),
        benchmark=target.as_posix(),
        contact_kn_N_mm3=10.0,
        radius_mm=6.2,
        sites=11,
        depths_per_site=32,
        compression_positive=True,
        simulation=mujoco.__version__,
        results=results,
        improvement=diff,
        identifiability=ident,
        replay_checks=errors,
        solver_diagnostics=diag,
        anchors=design["anchors"],
    )
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    ax.semilogx(
        [v["film_MPa"] for v in prof],
        [v["in_sample_RMSE_N"] for v in prof],
        color="#136972",
        label="Profile, silicone refit",
    )
    for k, c in [("fixed", "#bf5633"), ("joint", "#244468")]:
        ax.scatter(
            results[k]["film_MPa"],
            results[k]["in_sample_RMSE_N"],
            color=c,
            label=k.capitalize() + " native FEM",
            zorder=4,
        )
    ax.set(xlabel="Film Young’s modulus (MPa)", ylabel="In-sample force RMSE (N)")
    ax.legend(fontsize=8)
    bx.axhline(0, color="gray", lw=0.7)
    bx.bar(
        SITES + 1,
        [v["heldout_improvement_N"] for v in sites],
        color=[
            "#136972" if v["heldout_improvement_N"] >= 0 else "#bf5633" for v in sites
        ],
    )
    bx.set(
        xticks=SITES + 1,
        xlabel="Held-out indentation position",
        ylabel="Fixed minus joint RMSE (N)",
    )
    fig.savefig(out / "comparison.png", dpi=155)
    plt.close(fig)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "study", "eigen", "out", "design"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    r = collect(a.base, a.study, a.eigen, a.out, a.design)
    print(json.dumps(r["results"], indent=2))
