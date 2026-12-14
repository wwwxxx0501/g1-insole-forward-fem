from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'apps'))
from g1_walk import support_height


def test_flat_height():
    assert support_height(None, None, None) == 0.


@pytest.mark.parametrize('deg', [-3, -1, 0, 1, 3])
def test_pelvis_above_translated_support(deg):
    R = Rotation.from_euler('y', -deg, degrees=True).as_matrix()
    origin = np.array([.3, -.1, .02])
    data = SimpleNamespace(geom_xpos=[origin - .007*R[:,2]],
                           geom_xmat=[R.ravel()], qpos=np.array([1.5, .1, .49]))
    m = SimpleNamespace(geom=lambda name: SimpleNamespace(id=0), geom_size=np.array([[3.,.65,.007]]))
    height = support_height(m, data, True)
    assert abs(height - (.02 + 1.2*np.tan(np.radians(deg)))) < 1e-14
