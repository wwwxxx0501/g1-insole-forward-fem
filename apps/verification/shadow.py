"""Strict single-step controls are replayed AFTER the timed run in a separate mjData."""
import ctypes as ct
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from unified import NativePair

def compare(parent, settings, samples, dest, g1=False):
    dest=Path(dest)
    records=[]
    model=parent.model
    data=mj.MjData(model)
    # The strict reference uses the established coupled physics solver.
    # Initial geometry, history, controls, integration state, material and sensors are replayed.
    for k in ('TACTILE_PRIMARY_LAGGED','TACTILE_LAG_PCG','TACTILE_FR3_MG','TACTILE_FAN32','TACTILE_FEATURE32'):
        os.environ.pop(k,None)
    ref=NativePair(parent.lib,model,data,**settings)
    if g1:
        lib=parent.lib
        for side in (0,1):
            if lib.configure_online_physics(data._address,side,.005,.0001,0,1,1): raise RuntimeError('strict controls')
            if lib.configure_newton_graph(data._address,side,1): raise RuntimeError('strict graph')
            if lib.set_plane_search_merit(data._address,side,2): raise RuntimeError('strict merit')
            if lib.configure_g1_delivery(data._address,side,20,0): raise RuntimeError('strict sensor')
    def rel(a,b):
        delta=float(np.linalg.norm(a-b));den=float(np.linalg.norm(b))
        return 100*delta/den if den else (0. if delta==0 else None)
    try:
        for sample in samples:
            frame,state,output=sample[:3]
            row={'frame':frame}
            try:
                ref.set_state(state)
                mj.mj_step(model,data)
                if g1:
                    # This model publishes IMU and joint sensors ahead of the tactile plugins.
                    offsets=[int(model.sensor(n+'_force_hall').adr[0]) for n in ('left','right')]
                    value=np.stack([data.sensordata[i:i+342] for i in offsets])
                    flat=output.ravel()
                    output=np.stack([flat[i:i+342] for i in offsets])
                else:
                    value=data.sensordata.copy().reshape(2,33)
                trace=np.empty((2,12))
                for i in (0,1):parent.lib.pilot_trace(data._address,i,trace[i].ctypes.data)
                if len(sample)>3:
                    translations=np.flatnonzero(model.jnt_type==mj.mjtJoint.mjJNT_FREE)
                    row['rigid_translation_drift_mm']=max((float(np.linalg.norm(data.qpos[int(model.jnt_qposadr[j]):int(model.jnt_qposadr[j])+3]-sample[3][int(model.jnt_qposadr[j]):int(model.jnt_qposadr[j])+3]))*1000 for j in translations),default=0.)
                row['per_pad_force_pct']=[rel(a[:3],b[:3]) for a,b in zip(output,value)]
                row['per_pad_moment_pct']=[rel(a[3:6],b[3:6]) for a,b in zip(output,value)]
                row.update(strict_max_N=trace[:,9].tolist(),strict_min_J=trace[:,10].tolist(),strict_min_d=trace[:,11].tolist(),
                    reference_valid=bool((trace[:,9]<=1.e-4).all() and (trace[:,10:12]>0.).all()),
                    force_pct=rel(output[:,:3],value[:,:3]),moment_pct=rel(output[:,3:6],value[:,3:6]),
                    hall_pct=rel(output[:,6:],value[:,6:]) if not g1 or frame%20==0 else None)
            except Exception as e:
                row.update(reference_valid=False,error=repr(e))
            records.append(row)
            dest.write_text(json.dumps(records,allow_nan=False,indent=2))
    finally:
        ref.close()
