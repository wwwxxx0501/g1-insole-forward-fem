"""Small deterministic checks. Real CUDA solves are covered by the application probes."""
from pathlib import Path
import sys
import json

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'apps'))
import autotune
import grasp_path
import studio

def plan():
    return dict(version=1,mass_g=50,force_N=4,center=[0,0,0],rotation=np.eye(3).tolist(),
                unit='mm',steps=1700,path=[[170,0,0,0],[390,0,0,35],[590,4,0,35]])

def test_path():
    path=grasp_path.validate(plan()['path'],1700)
    for t,p in [(0,[0,0,0]),(280,[0,0,17.5]),(490,[2,0,35]),(1700,[4,0,35])]:
        assert np.array_equal(grasp_path.sample(path,t),p)

@pytest.mark.parametrize('change',[
    dict(rotation=[[1,0,0],[0,1,0],[0,0,-1]]),dict(force_N=71),dict(mass_g=float('nan')),
    dict(path=[[100,0,0,0],[150,0,0,40]]),dict(steps=1300),
    dict(path=[[100,0,0,0],[500,0,0,-1]]),dict(path=[[100,0,0,0],[100,0,0,10]]),
])
def test_reject_plan(change):
    with pytest.raises(ValueError):studio.parse(dict(plan(),**change))

def test_budget(monkeypatch):
    for key in ['TACTILE_BUDGET_MIB','TACTILE_RESERVE_MIB']:monkeypatch.delenv(key,raising=False)
    d=dict(free_mib=11000,total_mib=12000)
    assert autotune.memory_plan(d)['factor_pool_mib']==256
    assert autotune.memory_plan(dict(free_mib=72000,total_mib=84000))['factor_pool_mib']==512
    monkeypatch.setenv('TACTILE_BUDGET_MIB','2200')
    assert autotune.memory_plan(d)['trim']
    with pytest.raises(RuntimeError):autotune.memory_plan(d,2100)

def test_reject_fast_but_wrong():
    a=dict(candidate='reference',hash='a',mean=10,p95=15)
    b=dict(candidate='paired',hash='a',mean=9,p95=14)
    c=dict(candidate='serial',hash='c',mean=1,p95=2)
    assert autotune.select([a,b,c])[0]=='paired'
    assert autotune.select([a,b,dict(candidate='paired',error='OOM')])[0]=='reference'
    with pytest.raises(RuntimeError):autotune.select([a,dict(a,hash='b')])

def test_prepare_and_preserve_source(tmp_path):
    pytest.importorskip('trimesh')
    data=(ROOT/'tests/assets/stl/cylinder256.stl').read_bytes()
    (tmp_path/'source.stl').write_bytes(data)
    p=plan()
    p.update(center=[0,0,1],rotation=[[0,1,0],[-1,0,0],[0,0,1]])
    args=studio.prepare(tmp_path,p)
    assert (tmp_path/'source.stl').read_bytes()==data
    config=json.loads((tmp_path/'config.json').read_text())
    assert np.allclose(config['half_mm'],[5,5,32.25])
    assert config['argv']==args
    assert json.loads((tmp_path/'trajectory.json').read_text())==p['path']
    p['center']=[0,100,0]
    with pytest.raises(ValueError):studio.prepare(tmp_path,p)

def test_invalid_job():
    with pytest.raises(ValueError):studio.job_path('../outside')

def test_progress_partial(tmp_path):
    studio.status(tmp_path,'running',steps=1700)
    r=dict(wrench=[[0,0,-4],[0,0,4]],frame=42,payload_motion_mm=[0,0,1])
    (tmp_path/'x.progress.jsonl').write_text(json.dumps(r)+'\n{"partial":')
    assert studio.snapshot(tmp_path)['done']==43

def test_studio_budget():
    assert studio.memory_budget(dict(tune_only=True,budget_mib=4096))==4096
    for budget in (True,-1,511,1024.1):
        with pytest.raises(ValueError):studio.memory_budget(dict(budget_mib=budget))
    with pytest.raises(ValueError):studio.memory_budget(dict(auto=False,budget_mib=1024))

def test_journal_reuse(tmp_path,monkeypatch):
    from performance import Telemetry
    monkeypatch.setenv('TACTILE_STREAM_CHECKPOINT','1')
    monkeypatch.setattr(Telemetry,'sample_memory',lambda self:None)
    for n in (1,2):
        perf=Telemetry(tmp_path/'report.json',{},None)
        perf.begin()
        perf.end(0,[n],lambda:None)
        perf.end(20,[n,n+1],lambda:None)
        assert (tmp_path/'report.progress.jsonl').read_text().splitlines()==[str(n),str(n+1)]

def place_plan():
    return dict(plan(),steps=2700,contacts_mm=[[0,-5,7.5],[0,5,7.5]],center=[0,0,7.5],
                path=[[200,0,0,0],[650,0,0,15],[1150,12,0,15],[1450,12,0,15],[2000,12,0,0]],
                motion=dict(end="release",yaw_deg=[0,0,15,15,15]))


def test_selected_surface_and_place(tmp_path):
    pytest.importorskip('trimesh')
    (tmp_path/'source.stl').write_bytes((ROOT/'tests/assets/stl/cylinder256.stl').read_bytes())
    p=place_plan()
    args=studio.prepare(tmp_path,p)
    cfg=json.loads((tmp_path/'config.json').read_text())
    assert cfg['selected_region']['clamp_span_mm']==10
    assert np.allclose(cfg['half_mm'],[5,5,38.75])
    assert cfg['environment']=='exact_convex'
    assert args[-2:]==['--motion','motion.json']
    assert json.loads((tmp_path/'motion.json').read_text())==p['motion']
    for bad in ([[0,-5,7.5],[0,5,5]],[[0,-4,7.5],[0,4,7.5]]):
        with pytest.raises(ValueError):
            studio.prepare(tmp_path,dict(p,contacts_mm=bad))


@pytest.mark.parametrize('angles,end',[
    ([0,0,15,15],"release"),([0,0,15,15,15],"hold"),([0,0,90,90,90],"release"),
    ([2,0,0,0,0],"release"),([0,0,10,10,np.nan],"release"),([0]*5,"drop")])
def test_reject_invalid_motion(angles,end):
    with pytest.raises(ValueError):
        studio.parse(dict(place_plan(),motion=dict(end=end,yaw_deg=angles)))


def test_place_requires_table_support_before_release():
    from grasp_actions import score_motion
    path=np.array([[100,0,0,0],[400,0,0,10],[800,0,0,0]])
    spec=dict(yaw_deg=[0,0,0],end='release')
    def row(i):
        pos=grasp_path.sample(path,i).tolist()
        return dict(frame=i,dt_s=.001,target_mm=pos,payload_motion_mm=pos,
                    payload_quat_wxyz=[1,0,0,0],target_yaw_deg=0,
                    wrench=[[0,0,-4 if i<820 else 0]]*2,opening=i>=820,
                    native_table_N=float(i>=800),relative_mm=[0,0,0])
    rows=[row(t) for t in range(1400)]
    assert score_motion(rows,path,spec,True)['passed']
    assert not score_motion(rows,path,spec,False)['passed']
    rows[819]['native_table_N']=0.
    assert not score_motion(rows,path,spec,True)['released']
    rows[819]=row(819)
    rows[-1]['payload_quat_wxyz']=[0,1,0,0]
    assert not score_motion(rows,path,spec,True)['tracked']
    rows[-1]=row(1399)
    rows[-1]['payload_motion_mm']=[4,0,0]
    assert not score_motion(rows,path,spec,True)['tracked']


@pytest.mark.parametrize("filename,duration,yaw", [
    ("place-15.json", 2700, 15),
    ("turn-45.json", 4500, 45),
])
def test_packaged_studio_plans(filename, duration, yaw):
    import base64

    spec = json.loads((ROOT / "examples/studio" / filename).read_text())
    _, _, mass, force, scale, steps, path = studio.parse(spec)
    assert (mass, force, scale, steps) == (.05, 4, 1, duration)
    assert spec["motion"]["end"] == "release"
    assert spec["motion"]["yaw_deg"][-1] == yaw
    assert path[-1, 3] == 0 and steps - path[-1, 0] >= 500
    assert base64.b64decode(spec["stl"], validate=True) == (ROOT / "tests/assets/stl/cylinder256.stl").read_bytes()
