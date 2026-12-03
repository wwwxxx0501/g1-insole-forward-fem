"""Combine separate stage evidence without promoting missing physical or numerical inputs."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from bench_fields import collect
from compare_forces import tilt_metrics
from gait_events import metrics
from hall_absolute import adjacency, compare
from lateral_diagnostic import evaluate as verify_lateral
from mesh_accuracy import evaluate as verify_mesh
from mesh_modulus import evaluate as verify_moduli


def check_records(actual, expected, name):
    """Keep discrete gate evidence exact, allowing roundoff in offline recomputation."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), name
        for k, v in expected.items():
            check_records(actual[k], v, name + "." + k)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), name
        for i, (a, b) in enumerate(zip(actual, expected)):
            check_records(a, b, f"{name}[{i}]")
    elif isinstance(expected, float):
        assert np.isclose(actual, expected, rtol=1e-10, atol=2e-12), name
    else:
        assert actual == expected, name


def verify(manifest):
    cfg = json.loads(manifest.read_text())
    paths = {k: manifest.parent / v for k, v in cfg.items() if isinstance(v, str)}
    result = paths["results"]
    read = lambda name: json.loads((result / name).read_text())
    t = {str(i): read(f"T{i}.json") for i in range(1, 7)}
    with tempfile.TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        noise = collect(paths["bench"].resolve(), scratch)
        archived_noise = read("repeatability.json")
        for data in (noise, archived_noise):
            data["excluded_files"] = sorted(
                "/".join(Path(f).parts[-2:]) for f in data["excluded_files"]
            )
        check_records(noise, archived_noise, "measured repeatability")
        with (
            np.load(scratch / "bench_arrays.npz") as actual,
            np.load(result / "bench_arrays.npz") as archived,
        ):
            for name in actual.files:
                np.testing.assert_array_equal(archived[name], actual[name])
    control = read("current_build_control.json")
    assert (
        hashlib.sha256(paths["current_library"].read_bytes()).hexdigest()
        == control["library_sha256"]
    )
    assert (
        max(control["differences"].values()) == 0
        and control["legacy_config_length"] == 26
    )
    equilibrium = read("equilibrium.json")
    records = equilibrium["rows"]
    assert len(records) == 225 and all(
        r["failed_frames"] == 0 and r["minJ"] > 0 and r["max_residual_N"] <= 1.00001e-5
        for r in records
    )
    cases = {}
    for record in records:
        cases.setdefault((record["h"], record["fixture"]), []).append(record)
    for (edge, fixture), rows in cases.items():
        folder = paths["mechanics"] / "tasks" / f"refined{edge:g}"
        field = paths["mechanics"] / "fields" / folder.name / f"{fixture}_q4.npz"
        with np.load(folder / f"{fixture}_yaw0.npz") as raw, np.load(field) as fourth:
            diag = raw["diagnostics"]
            np.testing.assert_array_equal(raw["depths"], [r["depth"] for r in rows])
            for column, key in [
                (0, "max_residual_N"),
                (1, "iterations"),
                (2, "minJ"),
                (4, "failed_frames"),
                (5, "max_penetration_mm"),
            ]:
                np.testing.assert_array_equal(diag[:, column], [r[key] for r in rows])
            assert np.isfinite(raw["film_u"]).all() and np.all(raw["pressure"] >= 0)
            np.testing.assert_allclose(
                raw["wrench"], fourth["wrench"], rtol=3e-8, atol=1e-4
            )
    for h, m in equilibrium["meshes"].items():
        assert (
            hashlib.sha256(
                (paths["mechanics"] / "mesh" / f"refined{h}.npz").read_bytes()
            ).hexdigest()
            == m["volume_sha256"]
        )
    old = json.loads(paths["previous_verification"].read_text())
    assert (
        hashlib.sha256(paths["previous_library"].read_bytes()).hexdigest()
        == old["library_sha256"]
    )
    assert (
        old["double_field_max_error_uT"] < 1e-10
        and old["traction_replay_max_mm"] < 1e-3
    )
    assert (
        old["gap_max_abs_error_mm"] <= 2e-12
        and old["pressure_max_abs_error_MPa"] <= 2e-12
        and old["normal_resultant_relative_error"] <= 1e-11
    )
    base = {
        k: old[k]
        for k in (
            "library_sha256",
            "double_field_max_error_uT",
            "traction_replay_max_mm",
            "gap_max_abs_error_mm",
            "pressure_max_abs_error_MPa",
            "normal_resultant_relative_error",
        )
    }
    oldq = old["qualification"]
    old_proxy = oldq["proxy_tilt_holdout"]
    original_proxy_qualified = (
        old_proxy["Fz"] < 0.1
        and old_proxy["max_abs_Fz_error_N"] < 20
        and old_proxy["peak_matches_or_neighbors"] >= 30
    )
    assert all(
        oldq["gates"][k] == "passed"
        for k in ("constitutive", "stability", "Hall_decoupling")
    )
    st = oldq["stability"]
    base.update(
        stable_count=len(st["stable_configurations"]),
        min_J=st["integrated"]["min_J"],
        calibrated_E_min_J=json.loads(paths["previous_ati_stability"].read_text())[
            "min_J"
        ],
        replay_max_uT=oldq["decoupling"]["max_abs_difference_uT"],
        support_difference_N=oldq["decoupling"]["support_difference_N"],
    )
    assert base["stable_count"] == 15 and base["replay_max_uT"] == 0
    gait = metrics(paths["observer"], paths["proxy"])
    check_records(gait, t["6"], "stance events")
    check_records(
        verify_lateral(result / "T1_forces.npz", paths["bench"]), t["1"], "lateral"
    )
    mesh = verify_mesh(paths["mechanics"], result)
    for key in (
        "checks",
        "status",
        "frozen_edge_mm",
        "meshes",
        "quantities",
        "quadrature",
        "adjacent",
        "observed_orders",
        "lateral_sphere_3mm",
    ):
        check_records(mesh[key], t["2"][key], "mesh." + key)
    moduli = verify_moduli(paths["mechanics"], paths["bench"], result)
    check_records(moduli, t["3"], "modulus")
    with (
        np.load(result / "prior_Hall_arrays.npz") as a,
        np.load(result / "bench_arrays.npz") as b,
    ):
        indices = [
            np.flatnonzero(np.isclose(b["depths"], d)).item() for d in a["depth_mm"]
        ]
        np.testing.assert_array_equal(a["measured_uT"], b["hall_uT"][:, indices])
        np.testing.assert_array_equal(
            a["residual_uT"], a["predicted_uT"] - a["measured_uT"]
        )
        observed = np.linalg.norm(a["measured_uT"][:, -1], axis=-1)
        simulated = np.linalg.norm(a["predicted_uT"][:, -1], axis=-1)
        prior_amp = bool(
            np.all(abs(simulated.max(axis=1) / observed.max(axis=1) - 1) < 0.2)
        )
        same_peaks = int(np.sum(simulated.argmax(axis=1) == observed.argmax(axis=1)))
    status = dict(
        archived_constitutive=oldq["gates"]["constitutive"],
        archived_stability=oldq["gates"]["stability"],
        archived_regression="passed",
        current_default_control="passed",
        full_equilibrium="passed",
        prior_Hall_amplitude="passed" if prior_amp else "failed",
        T1_lateral_diagnostic=t["1"]["status"],
        lateral_physical=t["1"]["physical_transverse_validity"],
        mesh_convergence=t["2"]["status"],
        E_mesh_transfer=t["3"]["status"],
        Hall_absolute=t["4"]["status"],
        proxy_joint=t["5"]["status"],
        archived_proxy_holdout="passed" if original_proxy_qualified else "failed",
        gait_stance_events=gait["status"],
        Hall_decoupling=oldq["gates"]["Hall_decoupling"],
    )
    if t["2"]["frozen_edge_mm"] is None or t["3"]["frozen_edge_mm"] is None:
        assert t["4"]["status"] == "unverified" and t["5"]["status"] == "unverified"
    if t["4"].get("site_metrics"):
        with (
            np.load(result / "Hall_absolute_arrays.npz") as v,
            np.load(result / "bench_arrays.npz") as b,
        ):
            np.testing.assert_array_equal(v["measured_uT"], b["hall_uT"])
            adj = adjacency(
                b["chip_xy_mm"], paths["magnetic_fem"], paths.get("measured_triangles")
            )
            rows = compare(
                v["predicted_uT"],
                v["measured_uT"],
                v["depths_mm"],
                b["chip_xy_mm"],
                adj,
            )
            ok = all(r["peak_relative_error"] < 0.2 and r["adjacent"] for r in rows)
            assert ok == t["4"]["peak_accuracy_on_available_geometry"]
            exact = all(r["measured_peak_id"] == r["predicted_peak_id"] for r in rows)
            amplitude = all(r["peak_relative_error"] < 0.2 for r in rows)
            measured = bool(paths.get("measured_triangles"))
            expected = (
                "failed"
                if not amplitude or (measured and not ok)
                else "passed"
                if exact or (measured and ok)
                else "unverified"
            )
            assert expected == status["Hall_absolute"]
    if t["5"].get("all_holdout_rows"):
        held = tilt_metrics(t["5"]["all_holdout_rows"])
        assert held == t["5"]["holdout"]
        assert len(t["5"]["all_holdout_rows"]) == 32
        acceptable = (
            t["5"]["preserved_169"]
            and held["Fz"] < 0.1
            and held["max_abs_Fz_error_N"] < 20
            and held["peak_matches_or_neighbors"] >= 30
        )
        assert (status["proxy_joint"] == "passed") == acceptable
    assert all(v in ("passed", "failed", "unverified") for v in status.values())
    return dict(
        gates=status,
        passed=all(v == "passed" for v in status.values()),
        archived_regression=base,
        prior_instrument_exact_3mm_peak_ids=same_peaks,
        source_hashes={
            k: hashlib.sha256(paths[k].read_bytes()).hexdigest()
            for k in ("bench", "observer", "proxy", "previous_verification")
        },
        unverified_reasons={
            k: v
            for k, v in {
                "lateral_physical": t["1"].get("missing"),
                "mesh_convergence": t["2"].get("missing"),
                "E_mesh_transfer": t["3"].get("missing"),
                "Hall_absolute": t["4"].get("reason", t["4"].get("missing")),
                "proxy_joint": t["5"].get("reason"),
            }.items()
            if k in status and status[k] == "unverified"
        },
    )
