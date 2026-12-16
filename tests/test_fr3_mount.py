"""CPU-only registration checks against the v12A drawing (millimetres)."""
from pathlib import Path
import json
import sys

import mujoco as mj
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'adapters/python'))
import fr3_mount

SCENES = ROOT / 'scenes/fr3'
STATIC = 'fr3_v12a.xml'
FILES = [STATIC, fr3_mount.DYNAMIC_SCENE, 'control_50g.xml', 'control_150g.xml',
         'control_500g.xml', 'cable_16.xml', 'cable_24.xml']
HOME = np.array([0, -np.pi/4, 0, -3*np.pi/4, 0, np.pi/2, np.pi/4])


def set_jaws(model, data, jaw_mm):
    if model.njnt >= 9 and model.joint(0).name == 'fr3_joint1':
        data.qpos[:7] = HOME
    for i in (1, 2):
        data.joint(f'fr3_finger_joint{i}').qpos[0] = jaw_mm * .001
    mj.mj_forward(model, data)


def check_mesh(model, data, datum, name, limits):
    # Undo MuJoCo's mesh centering and principal-axis rotation.
    g = data.geom(name)
    mesh = model.mesh(model.geom(name).dataid[0])
    start = mesh.vertadr[0]
    xyz = model.mesh_vert[start:start+mesh.vertnum[0]] @ g.xmat.reshape(3, 3).T + g.xpos
    local = (xyz - datum.xpos) @ datum.xmat.reshape(3, 3) * 1000
    np.testing.assert_allclose([local.min(0), local.max(0)], limits, atol=.002)  # Triangulated round edges, 2 micrometres.


@pytest.mark.parametrize('filename', FILES)
def test_mount(filename):
    m = mj.MjModel.from_xml_path(str(SCENES / filename))
    d = mj.MjData(m)
    for q in [40, 30, 20, 10, 5.7]:
        set_jaws(m, d, q)
        left, right = d.site('left_face'), d.site('right_face')
        n = left.xmat.reshape(3, 3)[:, 2]
        np.testing.assert_allclose(right.xmat.reshape(3, 3)[:, 2], -n, atol=1e-10)
        np.testing.assert_allclose(1000*(right.xpos-left.xpos), (2*q-11.4)*n, atol=1e-8)
    for side in ('left', 'right'):
        datum = d.body(side+'_datum')
        finger = d.body('fr3_'+side+'finger')
        face = d.site(side+'_face')
        R = face.xmat.reshape(3, 3)
        np.testing.assert_allclose((face.xpos-finger.xpos) @ finger.xmat.reshape(3, 3)*1000,
                                   [0, -5.7, 43.0023623], atol=1e-7)
        np.testing.assert_allclose((face.xpos-datum.xpos) @ R*1000, [0, 2, 15.1], atol=1e-8)
        ids = m.geom_bodyid == datum.id
        assert not np.any(m.geom_contype[ids] | m.geom_conaffinity[ids])
        assert m.body_mass[datum.id] == pytest.approx(0 if filename == STATIC else .00927115, abs=1e-8)
        check_mesh(m, d, datum, side+'_adapter', [[-11, -9, -2], [11, 16, 6]])
        check_mesh(m, d, datum, side+'_hardware', [[-4.5, -4.5, -10.6], [4.5, 4.5, 5.4]])
        check_mesh(m, d, datum, side+'_pads', [[-7.15, 13.7, 7.7], [7.15, 15.3, 7.735]])
        for name, centre, dims in [('pcb', [0, 3.5, 6.9], [22, 25, 1.6]),
                                    ('silicone', [0, 2, 11.2], [20, 20, 7]),
                                    ('film', [0, 2, 14.9], [20, 20, .4])]:
            geom = m.geom(side+'_'+name)
            np.testing.assert_allclose(geom.size*2000, dims)
            np.testing.assert_allclose(geom.pos*1000, centre)
        origin = face.xpos - .0074*R[:, 2]
        for i in range(9):
            chip = d.site(f'{side}_hall_{i}')
            np.testing.assert_allclose((chip.xpos-origin) @ R*1000,
                                       [6*(i%3-1), 6*(i//3-1), .5], atol=1e-8)
            np.testing.assert_allclose(d.geom(f'{side}_hall_package_{i}').xpos, chip.xpos)


def test_dynamic_jaws():
    m = mj.MjModel.from_xml_path(str(SCENES / fr3_mount.DYNAMIC_SCENE))
    d = mj.MjData(m)
    set_jaws(m, d, 1000*fr3_mount.JAW_ZERO_M + 5 + .15)
    assert np.linalg.norm(d.site('left_face').xpos - d.site('right_face').xpos)*1000 == pytest.approx(10.3)
    mount = json.loads((SCENES / 'inertial_check.json').read_text())
    assert sum(p['volume_mm3']*p['effective_density_g_cm3'] for p in mount['parts'])*1e-6 == pytest.approx(mount['mass_per_sensor_kg'])
    for side in ('left', 'right'):
        mass = m.body('fr3_'+side+'finger').subtreemass[0]
        assert mass == pytest.approx(.0291 + mount['mass_per_sensor_kg'])
    d.ctrl[:] = d.qpos
    for _ in range(100):
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        mj.mj_step(m, d)
    assert np.isfinite(d.qpos).all() and d.time == pytest.approx(100*m.opt.timestep)
    np.testing.assert_allclose(d.qpos[7:9], .01085, atol=1e-5)


def test_legacy_snapshot_is_not_a_v12a_seed():
    with np.load(SCENES / 'hold_checkpoint.npz') as state, pytest.raises(ValueError):
        fr3_mount.check_snapshot(state)
    fr3_mount.check_snapshot({'fr3_mount': 'v12a'})
