"""Repeat a loaded FR3 Pure IPC trajectory and reassemble its last state."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def capture(output):
    sys.path.insert(0, str(ROOT / 'apps'))
    import fr3_grasp as app

    args = app.parser().parse_args([
        'smoke', '24', '--mesh-file', str(ROOT / 'tests/assets/stl/cylinder256.stl'),
        '--mesh-half-mm', '5', '5', '31.25', '--output', str(output),
    ])
    # Inspect after scoring so the diagnostic cannot affect the trajectory.
    original = app.NativePair.close
    samples = {}

    def inspect(pair):
        try:
            if len(pair.pads) != 2:
                return
            read = pair.lib.inspect_mesh_contact_mode
            read.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int]
            for side, pad in enumerate(pair.pads):
                assert pad.mesh_pure_ipc and pad.lagged_factor is not None
                with pad.stream:
                    n = 3 * pad.nf
                    buf = app.cp.empty(n + 25 * len(pad.faces) * pad.rule.shape[1], 'd')
                    for repeat in range(2):
                        assert read(pair.data._address, side, buf.data.ptr, None, 0) == 0
                        residual = buf[:n].get()
                        force = pad.surface_primitive_force_buffer.get()
                        for key, value in [('residual', residual), ('nodal_force', force)]:
                            name = f'{key}_{side}'
                            assert np.isfinite(value).all() and np.any(value)
                            if repeat:
                                assert samples[name].tobytes() == value.tobytes()
                            samples[name] = value
        finally:
            original(pair)

    app.NativePair.close = inspect
    result = app.run(args, return_result=True)
    assert result['complete'] and len(result['rows']) == args.steps
    for key in ('max_N', 'wrench', 'Hall_uT'):
        samples[key] = np.asarray([row[key] for row in result['rows']])
        assert np.isfinite(samples[key]).all() and np.any(samples[key])
    np.savez(output / 'samples.npz', **samples)


def test_pure_repeatability(tmp_path):
    # Separate processes include fresh cuDSS handles and CUDA workspaces.
    for name in ('a', 'b'):
        subprocess.run([sys.executable, __file__, str(tmp_path / name)], cwd=ROOT,
                       env=dict(os.environ, TACTILE_NODE_GATHER='1', TACTILE_LAG_SPD='1'),
                       check=True, timeout=150)
    with np.load(tmp_path / 'a/samples.npz') as a, np.load(tmp_path / 'b/samples.npz') as b:
        assert len(a.files) == 7 and a.files == b.files
        for key in a:
            assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype
            assert a[key].tobytes() == b[key].tobytes(), key


if __name__ == '__main__':
    capture(Path(sys.argv[1]))
