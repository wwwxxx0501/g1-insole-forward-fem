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


def main(run):
    variant = json.loads((run / "build.json").read_text())["variant"]
    data = ROOT / "data" / variant.split("-")[0]
    with np.load(data / "mesh.npz") as mesh, np.load(run / "walk.npz") as result, tempfile.TemporaryDirectory() as temp:
        cfg = json.loads((run / "settings.json").read_text())
        if cfg["hall"]["output"] != "delta" or cfg["hall"]["sequential"] or cfg["hall"]["rate_Hz"] != 50:
            raise ValueError("Use the default synchronous delta-field validation fixture")
        folder = Path(temp)
        (folder / "settings.json").write_text(json.dumps(cfg))
        ids = result["film_node"]
        cells = mesh["cells"][mesh["material"] > 0]
        local = np.searchsorted(ids, cells)
        np.testing.assert_array_equal(ids[local], cells)
        np.savez(folder / "film.npz", x=mesh["nodes"][ids], tet=local, layer=mesh["material"][mesh["material"] > 0])
        engine = FilmField(folder, cfg["magnetic_order"])
        u, measured = result["film_mm"], result["hall_delta_uT"]
        np.testing.assert_array_equal(result["time_s"], [0, .02])
        if measured.shape != (2, 2, 112, 3):
            raise ValueError("Expected two complete frames per foot")
        expected = np.empty_like(measured)
        for frame in range(2):
            for foot in range(2):
                expected[frame, foot] = engine.delta(u[frame, foot])
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-5)
        print(json.dumps(dict(variant=variant, samples_per_foot=2, chips_per_foot=112,
                              peak_abs_uT=float(abs(measured).max()),
                              max_difference_uT=float(abs(measured - expected).max()),
                              tolerance_uT=1e-5)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
