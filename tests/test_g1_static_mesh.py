"""Exercise eligibility, board coplanarity, and the repeated unloaded swing resets."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apps'))
from g1_static_mesh import StaticTerrain


@pytest.mark.parametrize('angle',[-3.,3.])
def test_relocation_only_in_unloaded_swing(tmp_path,angle):
    slab=trimesh.creation.box(extents=[460,380,14])
    slab.apply_translation([0,0,-7])
    path=tmp_path/'slab.stl'
    slab.export(path)
    root=ET.fromstring('<mujoco><asset/><worldbody><body><freejoint/><geom size=".01"/><site name="left"/><site name="right"/></body></worldbody></mujoco>')
    terrain=StaticTerrain(root,path,angle,False)
    assert 'pos' not in root.find('asset/mesh').attrib
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    d=mj.MjData(m)
    sites=[m.site(name).id for name in ('left','right')]
    terrain.initialize(m,d,sites,np.array([[0.,0.,0.]]))
    visual=m.geom('visual_floor').id
    floor=m.geom_pos[visual].copy()
    origin=m.geom_pos[terrain.ids].copy()
    resets=[]
    class Library:
        pass
    lib=Library()
    lib.reset_relocated_mesh_pose=lambda model,data,side: resets.append(side) or 0
    d.qpos[0]+=.1
    d.qpos[2]+=.05
    terrain.update_load([5.,5.])
    for i in range(4):
        terrain.update_load([0.,5.])
        assert terrain.relocate(m,d,sites,lib,i,.45)==[]
    terrain.update_load([0.,5.])
    assert terrain.relocate(m,d,sites,lib,4,.45)==[0]
    assert terrain.relocate(m,d,sites,lib,5,.45)==[]
    assert resets==[0]
    assert abs((m.geom_pos[terrain.ids[0]]-origin[0])@terrain.normal)<1e-14
    assert np.array_equal(m.geom_pos[terrain.ids[1]],origin[1])
    assert np.array_equal(m.geom_pos[visual],floor)

    # The foot may travel another board margin before the same swing ends.
    d.qpos[0]+=.11
    terrain.update_load([0.,5.])
    assert terrain.relocate(m,d,sites,lib,6,.45)==[0]
    assert resets==[0,0]
    assert np.array_equal(m.geom_pos[terrain.ids[1]],origin[1])
    assert np.array_equal(m.geom_pos[visual],floor)


def test_pure_static_binding(tmp_path,monkeypatch):
    import subprocess
    import os
    import json
    root=Path(__file__).resolve().parents[1]
    slab=trimesh.creation.box(extents=[460,380,14])
    slab.apply_translation([0,0,-7])
    slab.export(tmp_path/'floor.stl')
    for key in ('TACTILE_MESH_PURE_IPC','TACTILE_PURE_RIGID_SEED','TACTILE_MESH_EXACT_IPC'):
        monkeypatch.delenv(key,raising=False)
    subprocess.run([sys.executable,str(root/'apps/g1_walk.py'),'walk','1',
                    '--terrain-mesh',str(tmp_path/'floor.stl'),'--output',str(tmp_path)],check=True)
    record=json.loads(next(tmp_path.glob('walk*.json')).read_text())
    contact=record['provenance']['mesh_contact']
    assert contact['mesh_pure_ipc'] and contact['rigid_seed'] and record['complete']
    assert record['overflow']==0 and record['rows'][0]['native_force_norm_N']==[0.,0.]
