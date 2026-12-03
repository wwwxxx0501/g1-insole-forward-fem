"""Cross-check the 21-step, 50 Hz B landing against the original CPU magnetic quadrature."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from precision_field import FilmField
from prepare import hall_rows
from hall_export import read_walk_hall


def main(run):
    variant = json.loads((run / "build.json").read_text())["variant"]
    data = ROOT / "data" / variant.split("-")[0]
    with np.load(data / "mesh.npz") as mesh, np.load(run / "walk.npz") as result, tempfile.TemporaryDirectory() as temp:
        cfg = json.loads((run / "settings.json").read_text())
        hall_cfg = cfg["hall"]
        _, chips = hall_rows(cfg, run)
        if (hall_cfg["sequential"] or hall_cfg["rate_Hz"] != 50 or np.any(chips[:, 13:16])
                or hall_cfg["resolution_uT"] or hall_cfg["saturation_uT"]):
            raise ValueError("Use synchronous 50 Hz sampling without noise, quantization or clipping")
        if hall_cfg["layout"] != "pcb":
            hall_cfg["layout"] = str((run / hall_cfg["layout"]).resolve())
        folder = Path(temp)
        (folder / "settings.json").write_text(json.dumps(cfg))
        ids = result["film_node"]
        cells = mesh["cells"][mesh["material"] > 0]
        local = np.searchsorted(ids, cells)
        np.testing.assert_array_equal(ids[local], cells)
        np.savez(folder / "film.npz", x=mesh["nodes"][ids], tet=local, layer=mesh["material"][mesh["material"] > 0])
        engine = FilmField(folder, cfg["magnetic_order"])
        u = result["film_mm"]
        measured, mode, ids = read_walk_hall(result, run)
        np.testing.assert_array_equal(result["time_s"], [0, .02])
        if measured.shape != (2, 2, len(engine.chips), 3):
            raise ValueError("Expected two complete frames per foot")
        expected = np.empty_like(measured)
        if mode == "absolute":
            layer = cfg["layers"][0]
            params = (layer["period_mm"], layer["Br_T"], hall_cfg["sensitive_z_mm"], layer["phase_deg"])
            with np.load(run / "replay.npz") as replay:
                sample_steps = np.rint(result["time_s"] / .001).astype(int)
                rotation = replay["pcb_rotation_world"][sample_steps]
        for frame in range(2):
            for foot in range(2):
                if mode == "delta":
                    expected[frame, foot] = engine.delta(u[frame, foot])
                else:
                    ambient = rotation[frame, foot].T @ np.asarray(hall_cfg["background_world_uT"])
                    chip_ambient = np.einsum("hji,j->hi", engine.rotation, ambient)
                    expected[frame, foot] = (engine.absolute(u[frame, foot], *params)
                                             + engine.gain * chip_ambient + chips[:, 10:13])
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-5)
        print(json.dumps(dict(variant=variant, samples_per_foot=2, chips_per_foot=len(ids), hall_output=mode,
                              peak_abs_uT=float(abs(measured).max()),
                              max_difference_uT=float(abs(measured - expected).max()),
                              tolerance_uT=1e-5)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
