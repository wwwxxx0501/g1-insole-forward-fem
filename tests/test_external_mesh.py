"""External STL preflight, MuJoCo binding and structured failure contracts."""
from pathlib import Path
import json
import sys

import mujoco as mj
import numpy as np
import pytest
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'apps'),str(ROOT/'apps/verification'),str(ROOT/'adapters/python')]
from prepare_mesh_target import main
from mesh_fem_cpu import target_asset
from unified import NativePair,StepRejected
from fr3_grasp import validate_payload


@pytest.mark.parametrize('scale,hint',[(.001,'--unit m'),(1000.,'--unit um')])
def test_units(tmp_path,scale,hint):
    target=tmp_path/'units.stl'
    trimesh.creation.box(extents=[10*scale]*3).export(target)
    certificate=tmp_path/'result.json'
    assert main(['audit',str(target),'--mass-kg','.05','--json',str(certificate)])==2
    assert hint in json.loads(certificate.read_text())['reason']


def test_hfield_target():
    model=mj.MjModel.from_xml_string('<mujoco><asset><hfield name="surface" nrow="2" ncol="2" size="1 1 1 .1"/></asset><worldbody><geom name="ground" type="hfield" hfield="surface"/></worldbody></mujoco>')
    with pytest.raises(ValueError,match='mjGEOM_MESH'):
        target_asset(model,'ground')
    with pytest.raises(ValueError,match='ground.*hfield'):
        NativePair(None,model,None,kind='auto',object_geom_name='ground')


def test_hole_and_bounded_repair(tmp_path):
    target=tmp_path/'open.stl'
    mesh=trimesh.creation.icosphere(subdivisions=3,radius=1.)
    mesh.update_faces(np.arange(1,len(mesh.faces)))
    mesh.export(target)
    before=target.read_bytes()
    cert=tmp_path/'audit.json'
    args=[str(target),'--mass-kg','.05']
    assert main(['audit',*args,'--json',str(cert)])==2
    report=json.loads(cert.read_text())
    assert report['tier']=='repairable' and 'Boundary edges 3' in report['reason']
    output=tmp_path/'closed.stl'
    assert main(['prepare',*args,'--repair','--output',str(output)])==0
    assert target.read_bytes()==before
    assert trimesh.load_mesh(output).is_watertight


@pytest.mark.parametrize('status,kind',[(6,'equilibrium'),(7,'budget'),(11,'overflow')])
def test_failure_classification(status,kind):
    err=StepRejected(status,1,'test detail')
    assert (err.kind,err.side,err.status,str(err))==(kind,1,status,'test detail')


def test_invalid_inertia():
    with pytest.raises(ValueError,match='mass_kg'):
        validate_payload(float('nan'),None)
    with pytest.raises(ValueError,match='fullinertia_kg_m2'):
        validate_payload(.05,{})
    with pytest.raises(ValueError,match='triangle inequality'):
        validate_payload(.05,dict(fullinertia_kg_m2=[1,1,10,0,0,0]))


def test_self_intersecting_shells_rejected(tmp_path):
    first=trimesh.creation.box([4,4,4])
    second=first.copy()
    second.apply_translation([1,1,1])
    path=tmp_path/'crossing.stl'
    (first+second).export(path)
    cert=tmp_path/'intersection.json'
    assert main(['audit',str(path),'--mass-kg','.05','--json',str(cert)])==2
    assert 'self-intersection between triangles' in json.loads(cert.read_text())['reason']


def test_mug_coplanar_shared_vertex():
    from prepare_mesh_target import native_check,load
    native_check(load(ROOT/'assets/ycb/025_mug/original.stl',1.))


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('seed',[None,'0','1'])
def test_mode_at_native_pair_construction(monkeypatch, legacy, seed):
    import os
    import fr3_grasp
    monkeypatch.setenv('TACTILE_MESH_PURE_IPC','0')
    if seed is None:monkeypatch.delenv('TACTILE_PURE_RIGID_SEED',raising=False)
    else:monkeypatch.setenv('TACTILE_PURE_RIGID_SEED',seed)
    if legacy:
        monkeypatch.setenv('TACTILE_MESH_EXACT_IPC','1')
    else:
        monkeypatch.delenv('TACTILE_MESH_EXACT_IPC',raising=False)
    class Bound(Exception):
        pass
    def capture(*args,**kwargs):
        assert os.environ['TACTILE_MESH_PURE_IPC']==('0' if legacy else '1')
        assert os.environ.get('TACTILE_MESH_EXACT_IPC')==('0' if legacy else None)
        assert os.getenv('TACTILE_PURE_RIGID_SEED')==(seed if legacy else seed or '1')
        raise Bound()
    monkeypatch.setattr(fr3_grasp,'NativePair',capture)
    args=['smoke','1','--mesh-file',str(ROOT/'tests/assets/stl/cylinder256.stl')]
    if legacy:args.append('--legacy-sampled')
    with pytest.raises(Bound):
        fr3_grasp.run(fr3_grasp.parser().parse_args(args))
    assert os.environ['TACTILE_MESH_PURE_IPC']=='0'
    assert os.environ.get('TACTILE_MESH_EXACT_IPC')==('1' if legacy else None)
    assert os.getenv('TACTILE_PURE_RIGID_SEED')==seed


@pytest.mark.parametrize('kg,explicit,expected',[(.066,None,4.),(.028,None,4.),(.370,None,9.07425),
                                                  (.370,4.,4.),(.370,12.,12.)])
def test_mass_based_mesh_clamp(kg,explicit,expected):
    from fr3_grasp import mesh_clamp_force
    assert mesh_clamp_force(kg,explicit)==pytest.approx(expected)
