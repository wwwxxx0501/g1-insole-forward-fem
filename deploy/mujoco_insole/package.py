"""Create a relocatable Linux plugin release from the tested binary and G1 model."""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from mount import mounting
from prepare import ROOT, prepare


def package(
    output,
    lib,
    host,
    eigen_notice,
    verification,
    driver=None,
    reference=None,
    results=None,
    policy_config=None,
):
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "mujoco_insole"
        dest.mkdir()
        for file in (
            "README.md",
            "NOTICE.txt",
            "requirements.txt",
            "settings.json",
            "g1_mounts.json",
            "reference_mesh.npz",
            "geometry.json",
            "mesh.py",
            "insole.cc",
            "constitutive.h",
            "cuda_direct.h",
            "static_condensation.h",
            "test_constitutive.cc",
            "verify_constitutive.py",
            "stability_scan.py",
            "proxy.json",
            "fit_proxy.py",
            "joint_proxy.py",
            "gait_events.py",
            "precision_fem.py",
            "precision_cases.py",
            "precision_field.py",
            "precision_quadrature.py",
            "precision_field.cu",
            "bench_fields.py",
            "lateral_diagnostic.py",
            "mesh_accuracy.py",
            "mesh_modulus.py",
            "modulus_sweep.py",
            "hall_absolute.py",
            "proxy_precision.py",
            "precision_verification.py",
            "proxy_force_feasibility.py",
            "mesh_convergence.py",
            "bench_compare.py",
            "compare_forces.py",
            "plot_validation.py",
            "qualification.py",
            "replay_decoupling.py",
            "plot_stability.py",
            "prepare.py",
            "mount.py",
            "build.py",
            "verify.py",
            "demo.py",
            "package.py",
        ):
            shutil.copyfile(ROOT / file, dest / file)
        if driver:
            shutil.copyfile(driver, dest / "walk.py")
            shutil.copyfile(driver.with_name("plots.py"), dest / "plots.py")
        if policy_config:
            (dest / "policy").mkdir()
            shutil.copyfile(policy_config, dest / "policy" / "deploy.yaml")
        if reference:
            shutil.copytree(
                reference,
                dest / "reference_python" / "magnetic_skin",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        shutil.copyfile(lib, dest / "libinsole.so")
        shutil.copyfile(eigen_notice, dest / "EIGEN-COPYRIGHT.txt")
        g1 = dest / "g1"
        g1.mkdir()
        shutil.copyfile(host, g1 / "g1.xml")
        shutil.copyfile(host.parent / "LICENSE", g1 / "LICENSE")
        spec = ET.parse(host).getroot()
        meshdir = Path(spec.find("compiler").get("meshdir", ""))
        for elem in spec.findall("asset/mesh"):
            path = meshdir / elem.get("file")
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Use relocatable G1 mesh paths")
            (g1 / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(host.parent / path, g1 / path)
        example = dest / "example"
        example.mkdir()
        settings = json.loads((ROOT / "settings.json").read_text())
        settings["contact"]["mechanics_Hz"] = 10
        settings["mesh"]["solver"] = "full"
        cfg = example / "settings.json"
        cfg.write_text(json.dumps(settings, indent=2) + "\n")
        prepare(cfg, example)
        mounting(
            g1 / "g1.xml",
            example,
            g1 / "insole.xml",
            json.loads((ROOT / "g1_mounts.json").read_text()),
            add_ground=True,
            lift=0.03,
        )
        if verification:
            audit = dest / "verification"
            audit.mkdir()
            shutil.copyfile(
                verification / "verification.json", audit / "verification.json"
            )
            for mode in ("full", "grid_linear"):
                shutil.copyfile(
                    verification / ("g1_" + mode) / "rollout.npz",
                    audit / (mode + "_rollout.npz"),
                )
        if results:
            audit = dest / "verification"
            audit.mkdir(exist_ok=True)
            for name in (
                "verification.json",
                "REPORT.md",
                "constitutive.json",
                "stability.csv",
                "stability.png",
                "proxy_errors.csv",
                "three_way_forces.csv",
                "bench.json",
                "ati_curves.csv",
                "ati_curves.png",
                "gait_comparison.png",
                "gait_sensitivity.csv",
                "mixed_tilt_errors.csv",
                "mixed_tilt_metrics.json",
                "monotone_feasibility.json",
                "mesh_convergence.csv",
                "archive_verification.json",
                "regression.json",
                "forefoot_bench.csv",
                "observer_trajectory_check.json",
                "design_confirmation.json",
                "build_provenance.json",
                "decoupling.json",
                "qualification_manifest.json",
                "replay.npz",
            ):
                if (results / name).is_file():
                    shutil.copyfile(results / name, audit / name)
            for name in (
                "ati_material",
                "release_walk",
                "observer_release",
                "proxy_support_only",
                "coupled_release",
                "stability",
                "fem_replay",
                "proxy_replay",
            ):
                if (results / name).is_dir():
                    shutil.copytree(
                        results / name,
                        audit / name,
                        ignore=shutil.ignore_patterns("stage_plugin", "__pycache__"),
                    )
            for name in ("full_design", "mixed_design", "independent_mixed"):
                folder = results / name
                if folder.is_dir():
                    target = audit / name
                    target.mkdir()
                    for file in [
                        *folder.glob("group_*.npz"),
                        folder / "settings.json",
                        folder / "coordinates.npz",
                        folder / "metadata.json",
                        folder / "design_manifest.json",
                    ]:
                        if file.exists():
                            shutil.copyfile(file, target / file.name)
            # Replay the archived rollout's exact fitted curve after moving the ZIP.
            for name in ("release_walk", "proxy_replay", "proxy_support_only"):
                cfg = audit / name / "settings.json"
                if cfg.is_file():
                    settings = json.loads(cfg.read_text())
                    settings["contact"]["proxy_file"] = "../../proxy.json"
                    cfg.write_text(json.dumps(settings, indent=2) + "\n")
        output.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for file in sorted(dest.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(dest.parent))
        with ZipFile(output) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("ZIP CRC check failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lib", type=Path, default=ROOT / "libinsole.so")
    p.add_argument("--g1", type=Path, required=True)
    p.add_argument("--eigen-notice", type=Path, required=True)
    p.add_argument("--verification", type=Path)
    p.add_argument(
        "--walk-driver", type=Path, help="walk.py for the G1 velocity policy"
    )
    p.add_argument(
        "--reference", type=Path, help="reference magnetic_skin Python package"
    )
    p.add_argument("--results", type=Path, help="qualified report, tables and figures")
    p.add_argument("--policy-config", type=Path, help="G1 velocity policy deploy.yaml")
    a = p.parse_args()
    package(
        a.output,
        a.lib,
        a.g1,
        a.eigen_notice,
        a.verification,
        a.walk_driver,
        a.reference,
        a.results,
        a.policy_config,
    )
