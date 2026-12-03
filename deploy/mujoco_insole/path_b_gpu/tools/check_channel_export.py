"""Exercise both walk exporters with custom Hall IDs, both field modes and known biases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parent))
from prepare import hall_rows
from hall_export import read_walk_hall


def main(assets):
    fixture = json.loads((ROOT / "data/5/fixture.json").read_text())
    ids, rows = hall_rows(fixture, ROOT)
    selected = [7, 4, 12, 0, 5, 3, 10, 1]
    sensors = [dict(id=ids[i], xyz_mm=rows[i, :3].tolist(), quat_wxyz=rows[i, 3:7].tolist()) for i in selected]
    ordered = [item["id"] for item in sensors]
    bias = np.array([300., -50., 25.])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "layout.json").write_text(json.dumps(sensors))
        fixture["hall"]["layout"] = "layout.json"
        results = {}
        for driver in ("walk", "film"):
            for name, mode, offset in (("delta", "delta", bias), ("absolute", "absolute", bias), ("zero_bias", "absolute", np.zeros(3))):
                fixture["hall"].update(output=mode, bias_uT=offset.tolist())
                cfg = folder / "fixture.json"
                cfg.write_text(json.dumps(fixture))
                out = folder / f"{driver}-{name}"
                if driver == "walk":
                    cmd = [sys.executable, str(ROOT.parents[2] / "experiments/g1_walking_hall_20261129/walk.py"),
                           "--base", str(assets), "--policy-dir", str(assets / "policy"), "--mode", "coupled",
                           "--support-variant", "5-615", "--duration", ".021", "--rate", "50", "--audit", "--stop-on-failure"]
                else:
                    cmd = [sys.executable, str(ROOT / "tools/run.py"), "5-615", "--assets", str(assets), "--steps", "21"]
                subprocess.run(cmd + ["--config", str(cfg), "--out", str(out)], check=True)
                with np.load(out / "walk.npz") as data:
                    field, saved_mode, saved_ids = read_walk_hall(data, out)
                    assert field.shape == (2, 2, 8, 3) and saved_ids == ordered and saved_mode == mode
                    assert ("hall_delta_uT" in data) == (mode == "delta")
                    assert ("hall_absolute_uT" in data) == (mode == "absolute")
                    assert np.isfinite(field).all()
                    if driver == "film":
                        np.testing.assert_array_equal(field, np.load(out / "hall_uT.npy"))
                    results[driver, name] = field
                    if name == "absolute":
                        legacy = {"time_s": data["time_s"], "hall_delta_uT": field}
                        historical, historical_mode, _ = read_walk_hall(legacy, out)
                        assert historical_mode == "absolute"
                        np.testing.assert_array_equal(historical, field)
                if driver == "film" and name != "zero_bias":
                    subprocess.run([sys.executable, str(ROOT / "tools/check_hall.py"), str(out)], check=True)
            delta = results[driver, "delta"]
            absolute = results[driver, "absolute"]
            np.testing.assert_array_equal(delta[0], np.zeros_like(delta[0]))
            assert np.max(abs(delta[1])) > 0
            np.testing.assert_allclose(absolute - absolute[:1], delta, atol=1e-5, rtol=0)
            np.testing.assert_allclose(absolute - results[driver, "zero_bias"], np.broadcast_to(bias, absolute.shape), atol=1e-5, rtol=0)
        for name in ("delta", "absolute", "zero_bias"):
            np.testing.assert_allclose(results["walk", name], results["film", name], atol=1e-5, rtol=0)
    print("Both exporters passed 8-chip shape, ID order, field mode, bias and delta equivalence checks.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    main(p.parse_args().assets.resolve())
