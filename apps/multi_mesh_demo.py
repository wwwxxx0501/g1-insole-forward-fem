"""Coupled multi-STL contact fixtures. Run from repository root after tools/env.sh."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import fr3_mount
from unified import NativePair, checked_step, mesh_path, cp
from runtime_guard import StepWatchdog

IDENTITY = np.r_[np.eye(3).ravel(),np.zeros(3)]
ROOT = Path(__file__).resolve().parents[1]


def run(args):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sole=args.fixture=='insole'
    grip=args.fixture=='grip'
    family,mode=('g1','Z4B') if sole else ('fr3','online')
    count=len(args.files)
    names=[f'piece_{j}' for j in range(count)]
    mass=np.linspace(.016,.024,count)
    dt=args.dt_ms*.001
    # The FR3 joints are prescribed. G1 is the full Z4B insole on a fixed PCB.
    if sole:
        root=ET.fromstring('<mujoco><compiler/><option/><asset/><worldbody/></mujoco>')
        for j,side in enumerate(('left','right')):
            ET.SubElement(root.find('worldbody'),'site',name=side+'_face',pos=f'{.4*j} 0 0')
    else:
        ref=ROOT/'scenes/fr3'
        root=ET.parse(ref/fr3_mount.DYNAMIC_SCENE).getroot()
        root.find('compiler').set('meshdir',str(ref/'assets'))
    root.find('option').set('timestep',str(dt))
    world=root.find('worldbody')
    radius=5. if sole else 1.25
    for j,key in enumerate(names):
        ET.SubElement(root.find('asset'),'mesh',name=key,file=str(args.files[j].resolve()),
                      scale=' '.join([str(args.scale[j]*.001)]*3))
        body=ET.SubElement(world,'body',name=key)
        ET.SubElement(body,'freejoint',name=key)
        ET.SubElement(body,'geom',name=key,type='mesh',mesh=key,contype='0',conaffinity='0',mass=str(mass[j]))
    ext=ET.SubElement(ET.SubElement(root,'extension'),'plugin',plugin='tactile.unified')
    sensors=ET.SubElement(root,'sensor')
    nodes=len(np.load(mesh_path(family,mode))['nodes' if sole else 'xyz_mm'])
    for side in ('left','right'):
        inst=ET.SubElement(ext,'instance',name=side)
        for k,v in dict(face=side+'_face',target=names[0],meshes=' '.join(names),
                        nodes=str(nodes),profile=family).items():
            ET.SubElement(inst,'config',key=k,value=v)
        ET.SubElement(sensors,'plugin',instance=side)
    plugin=str(ROOT/'build/libtactile_mujoco.so')
    mj.mj_loadPluginLibrary(plugin)
    lib=ct.CDLL(plugin)
    lib.pilot_trace.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
    (out/'scene.xml').write_bytes(ET.tostring(root,encoding='utf-8'))
    m=mj.MjModel.from_xml_path(str(out/'scene.xml'))
    d=mj.MjData(m)
    sites=[m.site(s+'_face').id for s in ('left','right')]
    targets=[m.geom(key).id for key in names]
    base=0 if sole else 9
    assert m.nmocap==0 and m.nv==base+6*count and m.nq==base+7*count
    assert all(m.joint(k).type[0]==mj.mjtJoint.mjJNT_FREE for k in names)
    def drive(depth):
        if not sole:
            d.qpos[:7]=[0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4]
            d.qpos[7:9]=fr3_mount.JAW_ZERO_M+(radius-depth)*.001
            if not grip:d.qpos[8]=.028
            d.ctrl[:9]=d.qpos[:9]
            d.qvel[:9]=0
        mj.mj_kinematics(m,d)
    drive(-.05)
    mid=d.site_xpos[sites].mean(0)
    n=d.site_xmat[sites[0]].reshape(3,3)[:,2]
    vertices=[]
    for j,g in enumerate(targets):
        asset=m.geom_dataid[g]
        a=m.mesh_vertadr[asset]
        x=m.mesh_vert[a:a+m.mesh_vertnum[asset]].astype(float)
        vertices.append(x)
        w=x@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        shift=-.5*(w.max(0)+w.min(0))
        half=.5*np.ptp(w@n)*1000
        if grip and abs(half-radius)>1.e-4:raise ValueError('scale each jaw-axis half width to 1.25 mm')
        if sole:
            center=np.array([.048,-.112+.036*(j-(count-1)/2),.0074+(half+.05)*.001])
            d.qvel[6*j+2]=-.09
        else:
            center=(mid if grip else d.site_xpos[sites[0]]+(half+.05)*.001*n)
            center=center+np.array([(j-(count-1)/2)*args.spacing_mm*.001,0.,0.])
        d.qpos[base+7*j:base+7*j+3]=center+shift
        d.qvel[base+6*j]=.012*(j-(count-1)/2)
    drive(-.05)
    opts=json.loads((ROOT/'configs/default_runtime.json').read_text())[family]
    opts.update(fp32=0,cached_lu=0,compact_features=0,max_N=.001,graph=0)
    pair=NativePair(lib,m,d,solver_options=opts,family=family,mode=mode,kind='mesh',
                    seeds=[(IDENTITY,None)]*2,subdiv=3,compensate=not sole,
                    target_geoms=[names[0]]*2,mesh_environment='disabled',
                    graph_pool=not sole,linear_solver='g1_mg4' if sole else 'direct')
    guard=StepWatchdog(out/'timeout.json',seconds=150)
    rows=[]
    meta=dict(files=list(map(str,args.files)),scales=args.scale,fixture=args.fixture,dt=dt,
              mass_kg=mass.tolist(),faces=[int(m.mesh_facenum[m.geom_dataid[g]]) for g in targets],
              dof=3*pair.pads[0].nf,complete=False,rows=rows)
    try:
        for i in range(args.steps):
            depth=float(np.interp(i,[0,20,30+args.hold,50+args.hold],[-.05,args.depth,args.depth,-.05]))
            drive(depth)
            q0=d.qpos[base:].copy().reshape(count,7)
            v0=d.qvel[base:].copy().reshape(count,6)
            rot=d.site_xmat[sites].copy().reshape(2,3,3)
            origin=d.site_xpos[sites].copy()-(0 if sole else .0074)*rot[:,:,2]
            centers=d.xpos[m.geom_bodyid[targets]].copy()
            body_rot=d.xmat[m.geom_bodyid[targets]].reshape(count,3,3).copy()
            bounds=[]
            poses=[]
            for j,g in enumerate(targets):
                b=d.geom_xmat[g].reshape(3,3)
                x=vertices[j]@b.T+d.geom_xpos[g]
                bounds.append([x.min(0),x.max(0)])
                poses.append([np.r_[(b.T@r).ravel(),1000*r.T@(d.geom_xpos[g]-o)] for r,o in zip(rot,origin)])
            gap=min(max(np.maximum(lo-hi2,lo2-hi)) for k,(lo,hi) in enumerate(bounds)
                    for lo2,hi2 in bounds[:k])*1000
            if gap<=0:raise RuntimeError('object AABBs overlap, disjointness not certified')
            check=i in args.audit
            if check:
                snapshot=pair.get_state()
                hist=d.plugin_state.copy()
            guard.arm()
            checked_step(lib,m,d)
            cp.cuda.runtime.deviceSynchronize()
            guard.disarm()
            raw=d.sensordata.reshape(2,-1).copy()
            t=np.zeros((2,12))
            for side in range(2):lib.pilot_trace(d._address,side,t[side].ctypes.data)
            w=np.array([list(pair.mesh_body_wrenches(side).values()) for side in range(2)])
            forces=-np.einsum('pij,pbj->pbi',rot,w[:,:,:3])
            torques=-np.einsum('pij,pbj->pbi',rot,w[:,:,3:])+np.cross(origin[:,None]-centers,forces)
            reaction=np.c_[forces.sum(0),np.einsum('bji,bj->bi',body_rot,torques.sum(0))]
            passive=d.qfrc_passive[base:].reshape(count,6)
            err=np.abs(passive-reaction).max()
            closure=np.abs(w.sum(1)-raw[:,:6]).max()
            if (not all(np.isfinite(a).all() for a in [raw,t,w,passive,reaction,d.qpos,d.qvel])
                    or err>1e-7 or closure>1e-7 or (t[:,9]>.001).any() or (t[:,10:]<=0).any()):
                raise RuntimeError(('gate',i,t[:,9:],err,closure))
            row=dict(frame=i,dt=dt,position=q0.tolist(),v=v0.tolist(),reaction=reaction.tolist(),
                     passive_error=float(err),closure=float(closure),clearance_lower_mm=float(gap),
                     wrench=w.tolist(),total=raw[:,:6].tolist(),Hall_uT=(1.e6*raw[:,6:]).tolist(),
                     max_N=float(t[:,9].max()),min_J=float(t[:,10].min()),min_d_mm=float(t[:,11].min()))
            rows.append(row)
            if check:
                if args.check_replay and 'replay' not in meta:
                    expected=pair.get_state()[0]
                    pair.set_state(snapshot)
                    try:
                        pair.mesh_body_wrenches(0)
                    except RuntimeError:
                        pass
                    else:
                        raise RuntimeError('stale wrench after restore')
                    guard.arm()
                    checked_step(lib,m,d)
                    cp.cuda.runtime.deviceSynchronize()
                    guard.disarm()
                    actual=pair.get_state()[0]
                    again=np.array([list(pair.mesh_body_wrenches(j).values()) for j in range(2)])
                    meta['replay']=dict(frame=i,max_state=float(abs(expected-actual).max()),
                                        max_wrench=float(abs(w-again).max()),
                                        max_sensor=float(abs(d.sensordata.reshape(raw.shape)-raw).max()))
                    if not all(np.isfinite(a) and a<1e-7 for k,a in meta['replay'].items() if k!='frame'):
                        raise RuntimeError(('replay mismatch',meta['replay']))
                pair.get_state()
                np.savez_compressed(out/f'frame_{i}.npz',previous_state=hist,
                    state=d.plugin_state,poses=np.transpose(poses,(1,0,2)))
            if i%10==0:print(i,w[:,:,2],t[:,9:],flush=True)
        loaded=(abs(np.array([r['wrench'] for r in rows])[:,:2 if grip else 1,:,2])>.001).all((1,2))
        meta['simultaneous_steps']=int(loaded.sum())
        if not grip and np.any(np.array([r['total'] for r in rows])[:,1]):raise RuntimeError('inactive side loaded')
        if loaded.sum()<5:raise RuntimeError('too few simultaneous contacts')
        meta['complete']=True
    except Exception as exc:
        meta['failure']=dict(frame=i,error=repr(exc))
        raise
    finally:
        guard.disarm()
        (out/'results.json').write_text(json.dumps(meta,allow_nan=False))
        pair.close()
    print('PASS',len(rows),meta['simultaneous_steps'],max(x['passive_error'] for x in rows))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('fixture',choices=['finger','grip','insole'])
    ap.add_argument('output',type=Path)
    ap.add_argument('files',nargs='+',type=Path)
    ap.add_argument('--scale',nargs='+',type=float,required=True,help='mm per STL unit, one per body')
    ap.add_argument('--steps',type=int,default=51)
    ap.add_argument('--hold',type=int,default=0,help='additional loaded frames before unloading')
    ap.add_argument('--dt-ms',type=float,default=.1)
    ap.add_argument('--depth',type=float,default=.12)
    ap.add_argument('--spacing-mm',type=float,default=6.3)
    ap.add_argument('--check-replay',action='store_true')
    ap.add_argument('--audit',type=int,nargs='*',default=[12,20,29])
    args=ap.parse_args()
    if not 2<=len(args.files)<=24 or len(args.scale)!=len(args.files):
        ap.error('expected 2..24 files and one scale per file')
    os.environ.update(TACTILE_EXPERIMENTAL_MESH='1',TACTILE_MESH_PURE_IPC='1',DUAL_PAD='1')
    run(args)
