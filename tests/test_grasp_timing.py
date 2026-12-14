from pathlib import Path
import sys
import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'apps'))
from fr3_grasp import scoring_midpoint


def test_same_phase_translation():
    model = mj.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0" timestep=".001"/>
        <worldbody><body><freejoint/><geom size=".01"/>
        <site pos="0 .01 0"/><site pos="0 -.01 0"/></body>
        <body pos=".1 0 0"><freejoint/><geom size=".01"/></body></worldbody></mujoco>""")
    d = mj.MjData(model)
    scratch = mj.MjData(model)
    d.qvel[[0, 6]] = .25
    for _ in range(2):
        mj.mj_step(model, d)
        before = [a.copy() for a in (d.qpos, d.site_xpos, d.qvel)]
        old = (d.qpos[7:10] - d.site_xpos.mean(0))*1000
        new = (d.qpos[7:10] - scoring_midpoint(model, d, scratch, [0,1]))*1000
        assert np.linalg.norm(new - [100,0,0]) < 1e-9
        assert np.linalg.norm(old - [100.25,0,0]) < 1e-9
        for x, y in zip(before, (d.qpos, d.site_xpos, d.qvel)):
            assert x.tobytes() == y.tobytes()
