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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=PRESETS)
    p.add_argument("--steps", type=int, default=21)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--motion", choices=MOTIONS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--omp-threads", type=int, default=4)
    p.add_argument("--blas-threads", type=int, default=1)
    args = p.parse_args()
    if min(args.steps, args.omp_threads, args.blas_threads) < 1:
        p.error("steps and thread counts must be positive")
    build = ROOT / "build" / args.variant
    if not (build / "build.json").is_file():
        p.error(f"Build this variant first with python tools/build.py {args.variant}")
    meta = json.loads((build / "build.json").read_text())
    for name, expected in meta["sha256"].items():
        if hashlib.sha256((build / name).read_bytes()).hexdigest() != expected:
            p.error("Incomplete build, rebuild the plugin")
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
    env = {k: v for k, v in os.environ.items() if not k.startswith(("INSOLE_", "G1_", "ROM_"))}
    env.update({k: str(v) for k, v in (COMMON | PRESETS[args.variant]).items()})
    env.update(INSOLE_ABLATION="E0" if args.variant.endswith("full") else "E1",
               INSOLE_MATERIAL_PTX=str(build / "material.ptx"), G1_EXTERNAL_ASSETS=str(assets),
               OPENBLAS_NUM_THREADS=str(args.blas_threads), OMP_NUM_THREADS=str(args.omp_threads), MKL_NUM_THREADS=str(args.omp_threads))
    if args.variant.endswith("615"):
        env["INSOLE_ENRICHMENT"] = str(data / "enrichment.bin")
    if args.motion:
        env["G1_MOTION_CASE"] = args.motion
    env["LD_LIBRARY_PATH"] = os.pathsep.join(meta["library_dirs"] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    command = [sys.executable, "-u", str(ROOT / "runtime/walk_with_film.py"), "--base", str(build),
               "--policy-dir", str(assets / "policy"), "--mode", "coupled", "--dt", ".001", "--rate", "50",
               "--zeta", ".1", "--duration", str(args.steps / 1000), "--config", str(data / "fixture.json"),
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
