from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'apps/verification'))
from g1_terrain_cpu import target_rotation


@pytest.mark.parametrize('axis,angle', [('x', 15), ('y', 1), ('y', -1)])
def test_target(tmp_path, axis, angle):
    r = Rotation.from_euler(axis, angle, degrees=True)
    mat = r.as_matrix()
    record = dict(angle_deg=angle, target_normal=mat[:, 2])
    quat = ' '.join(map(str, np.roll(r.as_quat(), 1)))
    xml = tmp_path/'scene.xml'
    xml.write_text(f'<mujoco><worldbody><geom type="plane" size="1 1 .1" name="terrain" quat="{quat}"/></worldbody></mujoco>')
    np.testing.assert_allclose(target_rotation(record, xml), mat, atol=1e-15)
    record['target_rotation'] = mat.ravel().tolist()
    np.testing.assert_array_equal(target_rotation(record), mat)
    with pytest.raises(ValueError):
        target_rotation(dict(record, target_normal=[0, 0, 1]))


@pytest.mark.parametrize('bad', [[], None, [np.nan]*9, np.diag([-1,1,1]).ravel(), (np.eye(3)*1.01).ravel()])
def test_invalid_rotation_never_falls_back(bad):
    with pytest.raises(ValueError):
        target_rotation(dict(target_rotation=bad, angle_deg=10))


def test_legacy():
    with pytest.warns(RuntimeWarning, match="legacy"):
        b = target_rotation(dict(angle_deg=10))
    np.testing.assert_allclose(b, Rotation.from_euler('x', 10, degrees=True).as_matrix())
