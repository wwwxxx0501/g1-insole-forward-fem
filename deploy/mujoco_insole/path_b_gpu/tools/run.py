"""Run one bilateral forward FEM, recording each support step and the 50 Hz film field."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMON = dict(INSOLE_REUSE_FACTOR=1, INSOLE_INEXACT=1, G1_INNER=".15", G1_NEWTON=3)
PRESETS = {
    "1p5-full": dict(G1_GAUSS_FACTOR=1, G1_DEVICE_GMRES=12, G1_DSS_POOL=1),
    "1p5-615": dict(G1_DEFECT=1, G1_DUAL_WARM=1, G1_GAUSS_FACTOR=1, G1_DSS_POOL=1, G1_DEVICE_GMRES=12, G1_CAPTURE_RESIDUAL=1),
    "5-full": dict(G1_DUAL_WARM=1, INSOLE_ACTIVE_GRAPH=1),
    "5-615": dict(G1_DUAL_WARM=1, G1_DSS_POOL=1, G1_REFACTOR=1, G1_CAPTURE_RESIDUAL=1, G1_MIXED_PREDICT=1, G1_DUAL_ANDERSON=1),
}
MOTIONS = ("slow", "reverse", "turn", "braking", "side", "dance_102", "gangnam_style")


def variant_environment(variant, omp_threads=4, blas_threads=1):
    build = ROOT / "build" / variant
    data = ROOT / "data" / variant.split("-")[0]
    if not (build / "build.json").is_file():
        raise ValueError(f"Build this variant first with python tools/build.py {variant}")
    meta = json.loads((build / "build.json").read_text())
    for name, expected in meta["sha256"].items():
        if hashlib.sha256((build / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Incomplete build, rebuild the plugin")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("INSOLE_", "G1_", "ROM_"))}
    env.update({k: str(v) for k, v in (COMMON | PRESETS[variant]).items()})
    env.update(INSOLE_ABLATION="E0" if variant.endswith("full") else "E1",
               INSOLE_MATERIAL_PTX=str(build / "material.ptx"),
               OPENBLAS_NUM_THREADS=str(blas_threads), OMP_NUM_THREADS=str(omp_threads), MKL_NUM_THREADS=str(omp_threads))
    if variant.endswith("615"):
        env["INSOLE_ENRICHMENT"] = str(data / "enrichment.bin")
    paths = meta["library_dirs"] + env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=PRESETS)
    p.add_argument("--steps", type=int, default=21)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--config", type=Path, help="override the settings JSON for the selected mesh")
    p.add_argument("--motion", choices=MOTIONS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--omp-threads", type=int, default=4)
    p.add_argument("--blas-threads", type=int, default=1)
    args = p.parse_args()
    if min(args.steps, args.omp_threads, args.blas_threads) < 1:
        p.error("steps and thread counts must be positive")
    build = ROOT / "build" / args.variant
    assets = args.assets.resolve()
    for required in ["unitree_g1/g1.xml", "unitree_g1/assets", "policy/deploy.yaml", "policy/policy.onnx"]:
        if not (assets / required).exists():
            p.error(f"Missing asset {assets / required}. See README.")
    data = ROOT / "data" / args.variant.split("-")[0]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    host = out / "host"
    host.mkdir()
    shutil.copyfile(assets / "unitree_g1/g1.xml", host / "g1.xml")
    (host / "assets").symlink_to(assets / "unitree_g1/assets", target_is_directory=True)
    env = variant_environment(args.variant, args.omp_threads, args.blas_threads)
    env["G1_EXTERNAL_ASSETS"] = str(assets)
    if args.motion:
        env["G1_MOTION_CASE"] = args.motion
    command = [sys.executable, "-u", str(ROOT / "runtime/walk_with_film.py"), "--base", str(build),
               "--policy-dir", str(assets / "policy"), "--mode", "coupled", "--dt", ".001", "--rate", "50",
               "--zeta", ".1", "--duration", str(args.steps / 1000), "--config", str((args.config or (data / "fixture.json")).resolve()),
               "--volume", str(data / "mesh.npz"), "--audit", "--stop-on-failure", "--record-replay", "--out", str(out)]
    if args.replay:
        command += ["--replay-motion", str(args.replay.resolve())]
    shutil.copyfile(build / "build.json", out / "build.json")
    subprocess.run(command, env=env, check=True)
    audit = json.loads((out / "audit.json").read_text())
    if audit["steps"] != args.steps or any(audit["support_failures"] + audit["hall_failures"]):
        raise SystemExit("Incomplete or failed run")
    print(f"Completed {args.steps} steps. Results in {out}")


if __name__ == "__main__":
    main()
