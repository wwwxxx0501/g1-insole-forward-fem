"""FR3 paired 9+9-chip grasp. Calibration and controller receive separate inputs."""
from pathlib import Path
import argparse
import ctypes as ct
import hashlib
import json
import numpy as np
from controllers.hall_feedback import HallController, subtract

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'deliverables/final_release/waveE'

def scan_empty():
    import mujoco as mj
    from unified import NativePair
    from scene_assets import relocated_scene
    plugin = ROOT/'build/libtactile_mujoco.so'
    mj.mj_loadPluginLibrary(str(plugin))
    model = mj.MjModel.from_xml_string(relocated_scene(ARCHIVE/'hold150_2850_calibrated.xml'))
    d = mj.MjData(model)
    with np.load(ARCHIVE/'hold150_2850_calibrated_video_traj.npz') as z:
        initial = z['qpos'][0].copy()
    initial[9:12] += [0., 0., .4]
    d.qpos[:] = initial
    mj.mj_kinematics(model,d)
    def pose(side):
        site=model.site(side+'_face').id
        rot=d.site_xmat[site].reshape(3,3)
        gid=model.geom('object_native').id
        return np.r_[(d.geom_xmat[gid].reshape(3,3).T@rot).ravel(),
                     1000*rot.T@(d.geom_xpos[gid]-d.site_xpos[site]+.0074*rot[:,2])]
    options=json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3']
    lib=ct.CDLL(str(plugin))
    pair=NativePair(lib,model,d,solver_options=options,family='fr3',mode='online',kind='box',
                    seeds=[(pose(s),None) for s in ('left','right')],compensate=True,box_search=(2,1,1),subdiv=7)
    jaws=np.linspace(.0057,.04,161)
    B=[]
    try:
        for jaw in jaws:
            d.qpos[:]=initial
            d.qpos[7:9]=jaw; d.qvel[:]=0; d.ctrl[:9]=d.qpos[:9]
            mj.mj_step(model,d)
            raw=np.stack([d.sensordata[int(a):int(a)+33] for a in model.sensor_adr[-2:]])
            if np.max(abs(raw[:,:6]))>1e-9:raise ValueError('loaded empty calibration frame')
            B.append(raw[:,6:].reshape(18,3)*1e6)
    finally:
        pair.close()
    B=np.array(B)
    if not np.isfinite(B).all() or np.max(np.ptp(B,axis=0))<.01:raise ValueError('empty sweep has no cross-finger response')
    return jaws,B

def calibrate(out):
    grid,empty=scan_empty()
    design=[];labels=[];inputs={}
    for name in ['hold150_2850_calibrated','hold500_2850_calibrated','pull_fixed_2200_5N']:
        path=ARCHIVE/(name+'_video_traj.npz')
        inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            if not z['complete']:raise ValueError(path)
            for h,q,w in zip(z['Hall_uT'],z['qpos'],z['wrench']):
                fn=np.abs(w[:,2])
                if np.min(fn)<.15:continue
                delta=subtract(h,q[7:9],grid,empty).reshape(2,27)
                design.append(delta)
                # Independent offline labels; torque is Nm, pad-plane height 7.4 mm.
                ft=np.linalg.norm(w[:,:2],axis=1)
                x=(7.4*w[:,0]-1000*w[:,4])/w[:,2]
                labels.append(np.stack([fn,ft,x],axis=1))
    X,Y=np.array(design),np.array(labels);weights=[];scales=[]
    for j in (0,1):
        scale=np.maximum(1,X[:,j].std(axis=0));a=X[:,j]/scale
        weights.append(np.linalg.solve(a.T@a+1.*np.eye(27),a.T@Y[:,j]))
        scales.append(scale)
    np.savez(out,grid=grid,empty=empty,scales=scales,weights=weights)
    out.with_suffix('.json').write_text(json.dumps(dict(training_sources=inputs,training_frames=len(X),outputs=['normal_N','tangential_N_for_ratio','center_x_mm'],sensor_layout='9 chips per finger, 18 total'),indent=2))

def main():
    import fr3_grasp
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['calibrate','adaptive','fixed']);p.add_argument('--cal',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    if args.action=='calibrate':
        calibrate(args.cal);return 0
    opts=fr3_grasp.parser().parse_args(['pull_fixed','2200','--initial-clamp-N','4','--pull-N','3','--tag',args.action,'--output',str(args.output)])
    opts.hall_control=HallController(args.cal,args.action=='adaptive')
    opts.hall_cal_sha=hashlib.sha256(args.cal.read_bytes()).hexdigest()
    return 0 if fr3_grasp.run(opts) else 2

if __name__=='__main__':
    raise SystemExit(main())
