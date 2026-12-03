"""Build against the MuJoCo installed in the active virtual environment."""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco

if sys.prefix == sys.base_prefix:
    raise SystemExit("Use a Python virtual environment")
p = argparse.ArgumentParser()
p.add_argument("--eigen", type=Path, default=Path("/usr/include/eigen3"))
p.add_argument("--output", type=Path, default=Path(__file__).parent / "libinsole.so")
backend = p.add_mutually_exclusive_group()
backend.add_argument(
    "--cudss-prefix",
    type=Path,
    help="optional cuDSS prefix containing include/ and lib/ for full-FEM direct solves",
)
backend.add_argument(
    "--mkl-prefix",
    type=Path,
    help="optional private oneMKL installation for direct full-FEM solves",
)
p.add_argument(
    "--condense-sphere",
    action="store_true",
    help="reuse the exterior tangent in offline frictionless sphere tests, with full residual acceptance",
)
p.add_argument(
    "--sphere-lbfgs",
    action="store_true",
    help="apply up to five full-space displacement/gradient pairs to the condensed search direction",
)
a = p.parse_args()
if a.condense_sphere and not a.mkl_prefix:
    p.error("--condense-sphere requires --mkl-prefix")
if a.sphere_lbfgs and not a.condense_sphere:
    p.error("--sphere-lbfgs requires --condense-sphere")
root = Path(mujoco.__file__).parent
lib = next(root.glob("libmujoco.so.*"))
a.output.parent.mkdir(parents=True, exist_ok=True)
extra = []
if a.mkl_prefix:
    prefix = a.mkl_prefix.resolve()
    runtime = next((prefix / "lib").glob("libmkl_rt.so*"))
    extra = [
        "-DINSOLE_PARDISO",
        "-I" + str(prefix / "include"),
        str(runtime),
        "-Wl,-rpath," + str(prefix / "lib"),
    ]
if a.cudss_prefix:
    prefix = a.cudss_prefix.resolve()
    runtime = next((prefix / "lib").glob("libcudss.so*"))
    extra = [
        "-DINSOLE_CUDSS",
        "-I" + str(prefix / "include"),
        str(runtime),
        "-Wl,-rpath," + str(prefix / "lib"),
        "-lcudart",
    ]
if a.condense_sphere:
    extra.append("-DINSOLE_CONDENSE_SPHERE")
if a.sphere_lbfgs:
    extra.append("-DINSOLE_SECANT_CORRECTION")
subprocess.run(
    [
        "g++",
        "-std=c++17",
        "-O3",
        "-fopenmp",
        "-DEIGEN_DONT_PARALLELIZE",
        "-DNDEBUG",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        "-I" + str(root / "include"),
        "-I" + str(a.eigen),
        str(Path(__file__).with_name("insole.cc")),
        str(lib),
        *extra,
        "-o",
        str(a.output),
    ],
    check=True,
)
