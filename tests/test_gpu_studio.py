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
