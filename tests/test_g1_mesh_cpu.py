import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'apps/verification'))
from g1_mesh_cpu import GRID, target, verify


def test_requires_mesh():
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/></worldbody></mujoco>')
    with pytest.raises(ValueError,match='mjGEOM_MESH'):
        target(model,'floor')


@pytest.mark.parametrize('pure',[False,True])
def test_saved_unloaded_bilateral_state(tmp_path,pure):
    slab = tmp_path/'slab.stl'
    trimesh.creation.box(extents=[.4,.3,.01]).export(slab)
    xml = f'<mujoco><asset><mesh name="slab" file="{slab}"/></asset><worldbody><geom name="floor" type="mesh" mesh="slab" contype="0" conaffinity="0"/></worldbody></mujoco>'
    (tmp_path/'walk.xml').write_text(xml)
    model = mj.MjModel.from_xml_string(xml)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot,model.geom_quat[0])
    pose = np.r_[rot.reshape(3,3).T.ravel(),[0,0,-40]]
    with np.load(GRID) as grid:
        zeros = np.zeros((2,*grid['nodes'].shape))
        rule = np.broadcast_to(np.repeat(np.c_[np.eye(3),np.ones(3)/3],8,axis=0),(2,len(grid['top']),24,4))
    wrench = np.zeros((2,6))
    np.savez_compressed(tmp_path/'walk_f0.npz',u=zeros,previous=zeros,pose=[pose,pose],prior=[pose,pose],
                        anchor=zeros,rule=rule,step_dt_s=.001,site_rotation=[np.eye(3)]*2,wrench=wrench)
    path = tmp_path/'walk.json'
    path.write_text(json.dumps(dict(saved_frames=[0],git_commit='fixture',rows=[dict(wrenches=wrench.tolist())],
                   online=dict(max_N=.003),provenance=dict(mesh_contact=dict(mode='pure' if pure else 'sampled',mesh_pure_ipc=pure,projected_face_gap=pure,
                       coefficients=[.5,.5,.35],dh_mm=.005,target_geoms=['floor']*2)))))
    result = verify(path)
    assert result['pass_all'] and result['checked']==2
    assert all(r['min_d_mm']>0 and r['min_J']==1 for r in result['rows'])
    if pure:
        assert all(r['primitive_counts']==[0,0,0] for r in result['rows'])
        # A bad torque on the second foot must fail the independent audit.
        with np.load(tmp_path/'walk_f0.npz') as saved:
            state=dict(saved)
        state['wrench'][1,4]=1e-6
        np.savez_compressed(tmp_path/'walk_f0.npz',**state)
        record=json.loads(path.read_text())
        record['rows'][0]['wrenches']=state['wrench'].tolist()
        path.write_text(json.dumps(record))
        report=verify(path)
        assert [r['passed'] for r in report['rows']]==[True,False]
