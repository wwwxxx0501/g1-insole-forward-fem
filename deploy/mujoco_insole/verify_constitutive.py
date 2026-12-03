"""Cross-language verification of the production PK1, group rule and reference tangent."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def verify(reference, eigen, report):
    sys.path.insert(0, str(reference.resolve().parent.parent))
    from magnetic_skin.constitutive import response
    from magnetic_skin.mechanics import NeoHookeanFEM

    mats = [
        np.diag([a, a, b])
        for a in (0.6, 0.8, 0.9, 1.1, 1.4)
        for b in (0.05, 0.2, 0.5, 1.0, 2.0)
    ]
    for j in np.geomspace(0.05, 5, 31):
        for shear in (-0.5, 0.25, 0.5):
            mats.append(
                np.array([[1.0, shear, 0.0], [0.0, 1.0, -shear], [0.0, 0.0, j]])
            )
    f = np.array(mats)
    mu, bulk = 0.13 / (2 * 1.49), 0.13 / (3 * 0.02)
    lam = bulk - 2 * mu / 3
    results = {}
    responses = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "pk1"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-I" + str(eigen),
                str(Path(__file__).with_name("test_constitutive.cc")),
                "-o",
                str(binary),
            ],
            check=True,
        )
        tangent = np.fromstring(
            subprocess.check_output([binary, "--tangent"], text=True), sep=" "
        )
        for law, stable in [("log_neo_hookean", False), ("stable_neo_hookean", True)]:
            for count in (1, 6):
                fs = f if count == 1 else np.concatenate((f, f[: (-len(f)) % 6]))
                vol = 1 + 0.2 * np.sin(np.arange(len(fs)))
                flags = np.full(len(fs), stable)
                args = (mu * np.ones(len(fs)), lam * np.ones(len(fs)), flags)
                if count == 1:
                    _, expected = response(fs, *args)
                    responses.append(expected)
                else:
                    _, expected = NeoHookeanFEM._patch_response_batch(
                        fs, False, vol, *args, None
                    )
                rows = io.StringIO()
                for k in range(0, len(fs), count):
                    print(count, int(stable), mu, bulk, file=rows)
                    np.savetxt(
                        rows,
                        np.column_stack(
                            (vol[k : k + count], fs[k : k + count].reshape(count, 9))
                        ),
                    )
                raw = subprocess.run(
                    [binary],
                    input=rows.getvalue(),
                    text=True,
                    capture_output=True,
                    check=True,
                )
                actual = np.loadtxt(io.StringIO(raw.stdout)).reshape(fs.shape)
                nz = abs(expected) > 1e-13
                diff = abs(expected - actual)
                results[f"{law}/group{count}"] = dict(
                    samples=len(fs),
                    finite=bool(np.isfinite(actual).all()),
                    relative_error=float(np.max(diff[nz] / abs(expected[nz]))),
                    zero_component_abs_error_MPa=float(diff[~nz].max(initial=0)),
                    stiffness_fd_relative_error=float(
                        tangent[int(stable) * 2 + int(count == 6)]
                    ),
                )
    result = {
        "cases": results,
        "material": {"silicone_E_MPa": 0.13, "poisson": 0.49},
        "difference_convention": "stable PK1 minus log PK1, MPa",
        "strain_cases": [
            {
                "F": m.tolist(),
                "J": float(np.linalg.det(m)),
                "log_PK1_MPa": log.tolist(),
                "stable_PK1_MPa": stable.tolist(),
                "difference_MPa": (stable - log).tolist(),
            }
            for m, log, stable in zip(f, *responses)
        ],
    }
    result["passed"] = all(
        v["finite"]
        and v["relative_error"] < 1e-10
        and v["zero_component_abs_error_MPa"] < 1e-13
        and v["stiffness_fd_relative_error"] < 1e-6
        for v in results.values()
    )
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(results))
    if not result["passed"]:
        raise SystemExit("constitutive verification failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="src/magnetic_skin/constitutive.py",
    )
    p.add_argument("--eigen", type=Path, default=Path("/usr/include/eigen3"))
    p.add_argument(
        "--report", type=Path, default=Path("constitutive_verification.json")
    )
    a = p.parse_args()
    verify(a.reference, a.eigen, a.report)
