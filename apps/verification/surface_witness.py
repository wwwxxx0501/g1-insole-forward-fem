"""Independent FP64 contact and whole-pad residual at extra saved box and cable states."""
import json
from pathlib import Path
import numpy as np
from fr3_cpu import assemble
ROOT=Path(__file__).resolve().parents[2]
cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text())
scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
def previous(pair,model,data):
    pair.get_state()
    result=[]
    for j,p in enumerate(pair.pads):
        n=len(p.X);start=int(model.plugin_stateadr[j]);s=data.plugin_state[start:]
        result.append((s[:3*n].copy().reshape(n,3),s[3*n:3*n+12].copy(),s[3*n+13:6*n+13].copy().reshape(n,3)))
    return result
def chain_tractions(pos,before,area,w,offset,spec):
    rad,half=spec[:2];count=int(spec[6]);links=spec[7:7+24*count].reshape(2,count,12)
    force=np.zeros_like(pos);mask=w[:,:,3]>0.
    if not mask.any():return force
    p=pos[mask];prev=before[mask]
    def owner(points,poses):
        idx=np.zeros(len(points),int);best=np.full(len(points),np.inf)
        for link,pose in enumerate(poses):
            local=(points-pose[9:])@pose[:9].reshape(3,3).T
            local[:,2]-=np.clip(local[:,2],-half,half)
            dist=np.einsum('ij,ij->i',local,local)
            eligible=dist+1.e-12<best
            best[eligible]=dist[eligible];idx[eligible]=link
        return idx,best
    j,r2=owner(p,links[0]);d=np.sqrt(r2)-rad
    assert np.min(d)>0.
    act=d<.005
    if not act.any():return force
    d=d[act];j=j[act]
    old,_=owner(prev[act],links[1]);hist=offset[mask][act]*(abs(j-old)<=1)[:,None]
    q=links[0,j];o=links[1,j];rot=q[:,:9].reshape(-1,3,3);prior=o[:,:9].reshape(-1,3,3)
    x=np.einsum('nij,nj->ni',rot,p[act]-q[:,9:])
    xp=np.einsum('nij,nj->ni',prior,prev[act]-hist-o[:,9:])
    n=x.copy();n[:,2]-=np.clip(x[:,2],-half,half);n/=np.linalg.norm(n,axis=1)[:,None]
    slip=x-xp;slip-=n*(slip*n).sum(1)[:,None]
    length=np.linalg.norm(slip,axis=1)
    phi=np.where(length<.05,2/.05-length/.05**2,1/np.maximum(length,.05))
    t=d/.005;load=(area[:,None]*w[:,:,3])[mask][act]*5*(2*(t-1)*np.log(t)+(t-1)**2/t)
    values=np.zeros_like(p);values[act]=np.einsum('nji,nj->ni',rot,n-.3*phi[:,None]*slip)*load[:,None]
    force[mask]=values
    return force
def score(pair,prev,wrench,kind,*,mesh_names=None):
    model=pair.model
    results=[];pair.get_state()
    for i,(old,prior,anchor) in enumerate(prev):
        p=pair.pads[i];u=p.q.get();pose=p.pose.get();rule=p.rule.get()
        spec=None
        if kind=='chain':
            # Match BoundPad's runtime chain allocation, including short chains.
            count=sum(model.geom(g).name.startswith('segment_') for g in range(model.ngeom))
            size=7+30*count+rule.shape[0]*rule.shape[1]
            buf=[x for x in p.memory if x.dtype==np.float64 and x.ndim==1 and x.size==size]
            assert len(buf)==1;spec=buf[0].get()[:7+24*count]
        geometry={'sphere':('sphere',5.,0.),'cylinder':('cylinder',5.,10.)}.get(kind)
        provider=None;extra=None
        if kind=='mesh':
            from mesh_numpy_reference import MeshReference
            g=model.geom(mesh_names[i] if mesh_names is not None else 'object_native' if any(model.geom(i).name=='object_native' for i in range(model.ngeom)) else 'object_visual').id;mid=model.geom_dataid[g]
            va=model.mesh_vertadr[mid];fa=model.mesh_faceadr[mid]
            ref=MeshReference(1000*np.asarray(model.mesh_vert[va:va+model.mesh_vertnum[mid]],dtype=float),model.mesh_face[fa:fa+model.mesh_facenum[mid]])
            provider=lambda pos,before,area,w,ix:ref.tractions(pos,before,area,w,ix,pose,prior,anchor)
            import os
            if os.getenv('TACTILE_MESH_PURE_IPC')=='1':
                from mesh_exact_numpy import PureReference
                coeff=tuple(float(os.getenv(k,str(v))) for k,v in [('TACTILE_PURE_C_FV',.5),('TACTILE_PURE_C_VF',.5),('TACTILE_PURE_C_EE',.35)])
                extra=PureReference(ref,p.faces).evaluate(p.X,u,pose,old,prior,anchor,coeff)
                provider=lambda pos,before,area,w,ix:np.zeros_like(pos)
            elif os.getenv('TACTILE_MESH_EXACT_IPC')=='1':
                from mesh_exact_numpy import ExactReference
                extra=ExactReference(ref,p.faces).evaluate(p.X,u,pose,float(os.getenv('TACTILE_MESH_EXACT_IPC_WEIGHT','1e-4')))
        stats={};mx,l2,J,F=assemble(p.X,p.T,p.fixed,p.mat,p.faces,rule,u,old,pose,prior,anchor,scale,cal,spec,geometry,dt_s=float(pair.model.opt.timestep),traction_provider=provider,
                            box_half=1000*np.asarray(pair.model.geom('object_native' if any(model.geom(i).name=='object_native' for i in range(model.ngeom)) else 'object_visual').size) if kind=='box' else None,
                            box_edge=p.box_edge_mm if kind=='box' else .5,diagnostics=stats,extra_contact_forces=extra['force'] if extra else None)
        results.append(dict(**stats,max_N=float(mx),L2_N=float(l2),min_J=float(J),
                            wrench_delta_N=float(np.linalg.norm(F-wrench[i,:3])),
                            cpu_pass=bool(mx<=json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3']['max_N'] and np.linalg.norm(F-wrench[i,:3])<1e-9 and J>0)))
    return results
