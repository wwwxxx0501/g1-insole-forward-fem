"""Bilateral native recovery against an optional archived pre-step G1 impact."""
import ctypes as ct
import json
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'adapters/python'), str(ROOT/'apps/verification')]
from g1_mesh_cpu import GRID, MATERIAL, target, verify_foot
from plane_probe import Log
from unified import NativePair, checked_step


def test_saved_static_impact(monkeypatch):
    source = os.getenv('TACTILE_G1_IMPACT_RECORD')
    if not source:
        pytest.skip('Set TACTILE_G1_IMPACT_RECORD to a saved rejected walking episode')
    record = Path(source)
    meta = json.loads(record.read_text())
    frame = meta['failed_frame']
    with np.load(record.with_name(f'{record.stem}_failed_f{frame}.npz')) as archive:
        state = dict(archive)
    names = meta['provenance']['mesh_contact']['target_geoms']
    libpath = str(ROOT/'build/libtactile_mujoco.so')
    mj.mj_loadPluginLibrary(libpath)
    lib = ct.CDLL(libpath)
    model = mj.MjModel.from_xml_path(str(record.with_suffix('.xml')))
    model.opt.timestep = .001
    data = mj.MjData(model)
    data.qpos[:] = state['qpos']
    data.qvel[:] = state['qvel']
    data.ctrl[:] = meta['rows'][-1]['ctrl']
    for event in meta['relocations']:
        model.geom_pos[model.geom(names[event['side']]).id] += event['displacement_m']
    mj.mj_kinematics(model,data)
    sides = ('left','right')
    rotations = np.stack([data.site(s+'_insole_pcb').xmat.reshape(3,3) for s in sides])
    seeds = list(zip(state['prior'],state['previous']))
    for key in ('TACTILE_EXPERIMENTAL_MESH','TACTILE_MESH_PURE_IPC','TACTILE_PURE_RIGID_SEED'):
        monkeypatch.setenv(key,'1')
    monkeypatch.delenv('TACTILE_MESH_EXACT_IPC',raising=False)
    pair = NativePair(lib,model,data,solver_options=meta['online'],family='g1',mode='Z4B',
                      kind='mesh',target_geoms=names,mesh_environment='disabled',seeds=seeds,
                      linear_solver='g1_mg4',graph_pool=False)
    try:
        checked_step(lib,model,data)
        contact = dict(meta['provenance']['mesh_contact'],mode='pure',mesh_pure_ipc=True,projected_face_gap=True)
        state.update(u=[p.q.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],
                     rule=[p.rule.get() for p in pair.pads],step_dt_s=model.opt.timestep,
                     anchor=np.zeros_like(state['previous']),site_rotation=rotations,wrench=[])
        retries = []
        lib.failure_trace.argtypes = [ct.c_void_p,ct.c_int,ct.POINTER(Log),ct.c_void_p]
        material = json.loads(MATERIAL.read_text())
        with np.load(GRID) as grid:
            for j,side in enumerate(sides):
                force = data.sensor(side+'_force_hall').data[:6].reshape(2,3)
                state['wrench'].append((force@rotations[j].T).ravel())
                check = verify_foot(grid,target(model,names[j]),contact,state,j,material,meta['online']['max_N'])
                assert check['passed'], check
                trace,counts = Log(),np.zeros(3,dtype='i')
                assert lib.failure_trace(data._address,j,ct.byref(trace),counts.ctypes.data)==0
                assert trace.status==0
                retries.append(counts[1])
        assert max(retries)>0, 'fixture must exercise a fallback'
    finally:
        pair.close()
