"""GPU integration and independent NumPy reassembly for shared skin triangles."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

ROOT=Path(__file__).resolve().parents[1]


def test_independent_mesh_grip(tmp_path):
    if not (ROOT/'build/libtactile_mujoco.so').exists():
        pytest.skip("build the Linux CUDA plugin first")
    plates=[]
    for i,z in enumerate((4.,5.)):
        path=tmp_path/f'block{i}.stl'
        trimesh.creation.box(extents=[5.9,2.5,z]).export(path)
        plates.append(str(path))
    out=tmp_path/'run'
    env=dict(os.environ,TACTILE_AUTOTUNE='0',TACTILE_SERIAL_PAD_SOLVES='0')
    subprocess.run([sys.executable,'apps/multi_mesh_demo.py','grip',str(out),*plates,
                    '--scale','1','1','--spacing-mm','6.05','--steps','22','--depth','.055',
                    '--audit','16','20','--check-replay'],check=True,cwd=ROOT,env=env,timeout=600)
    result=json.loads((out/'results.json').read_text())
    assert result['complete'] and result['simultaneous_steps']>=5
    assert result['replay']['max_wrench']<1.e-7
    positions=np.array([r['position'] for r in result['rows']])
    assert np.ptp(positions[:,1,0]-positions[:,0,0])>1.e-6
    for row in result['rows']:
        assert row['passive_error']<1.e-7 and row['clearance_lower_mm']>0.
        np.testing.assert_allclose(np.sum(row['wrench'],axis=1),row['total'],rtol=0,atol=1.e-8)
    subprocess.run([sys.executable,'apps/verification/multi_mesh_cpu.py',str(out)],
                   check=True,cwd=ROOT,env=env,timeout=600)
    cpu=json.loads((out/'cpu.json').read_text())
    assert len(cpu)==4 and all(r['passed'] for r in cpu)
    assert max(r['shared_faces'] for r in cpu)>0


def test_parallel_pure_mesh_backend(monkeypatch):
    sys.path.insert(0,str(ROOT/'adapters/python'))
    from unified import _fr3_mg_enabled
    monkeypatch.setenv('TACTILE_FR3_MG','1')
    for name in ('DUAL_PAD','TACTILE_SERIAL_PAD_SOLVES','TACTILE_EXPERIMENTAL_PARALLEL_MESH_MG'):
        monkeypatch.delenv(name,raising=False)
    assert not _fr3_mg_enabled(True)
    assert _fr3_mg_enabled(False)
    monkeypatch.setenv('TACTILE_SERIAL_PAD_SOLVES','1')
    assert _fr3_mg_enabled(True)
    monkeypatch.setenv('TACTILE_SERIAL_PAD_SOLVES','0')
    assert not _fr3_mg_enabled(True)
    monkeypatch.setenv('TACTILE_EXPERIMENTAL_PARALLEL_MESH_MG','1')
    assert _fr3_mg_enabled(True)
    monkeypatch.setenv('TACTILE_FR3_MG','0')
    assert not _fr3_mg_enabled(True)
