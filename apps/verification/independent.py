"""CPU FP64 assembly from archived arrays, independently of CUDA kernels or cuDSS."""
from pathlib import Path
import json,hashlib
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[2]
from swept_plane import plane_sweep
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(state,grid,dt,dh=.005,material=None):
    X,T=grid['nodes'],grid['cells'];fixed=grid['fixed'];free=np.ones(len(X),bool);free[fixed]=False
    u,old=state['u_mm'],state['previous_u_mm'];pose,prior=state['pose'],state['previous_pose']
    r=np.zeros_like(X);min_J=np.inf;cfg=material or json.loads((ROOT/'configs/calibrated_shared_material.json').read_text());mu=cfg['bulk_E_MPa']/(2*(1+cfg['bulk_nu']));t=0
    while t<len(T):
        stop=min(t+6*1024,len(T));ix=T[t:stop];mat=grid['material'][t:stop]
        dm=X[ix[:,1:]]-X[ix[:,:1]];v=np.linalg.det(dm)/6
        g=np.linalg.inv(dm).transpose(0,2,1);g=np.concatenate([-g.sum(1)[:,None],g],axis=1)
        eye=np.eye(3);F=eye+np.einsum('tai,taj->tij',u[ix],g);Fold=eye+np.einsum('tai,taj->tij',old[ix],g)
        J=np.linalg.det(F);min_J=min(min_J,float(J.min()));assert np.all(J>0)
        jp=J.reshape(-1,6);vp=v.reshape(-1,6);bar=np.repeat((jp*vp).sum(1)/vp.sum(1),6)
        nu=np.where(mat,cfg['film_nu'],cfg['bulk_nu']);mu0=np.where(mat,cfg['film_E_MPa'],cfg['bulk_E_MPa'])/(2*(1+nu));lam=2*mu0*nu/(1-2*nu);I=(F**2).sum((1,2));s=(bar/J)**(2/3)
        p=np.repeat((v*(mu0*(s*I/3-1)+lam*np.log(bar))).reshape(-1,6).sum(1)/(jp*vp).sum(1),6)
        y=2*J-1;inv=np.where(J<.5,-5*mu0*(2*y*np.log(2*J)+y*y/(2*J)),0)
        P=(mu0*s)[:,None,None]*F+(p+inv-mu0*s*I/(3*J))[:,None,None]*(J[:,None,None]*np.linalg.inv(F).transpose(0,2,1))
        eta_dt=mu*(.1/(2*np.pi*140))/dt
        P+=(mat==0)[:,None,None]*eta_dt*(F@(F.transpose(0,2,1)@F-Fold.transpose(0,2,1)@Fold))
        np.add.at(r,ix.ravel(),(v[:,None,None]*np.einsum('tij,taj->tai',P,g)).reshape(-1,3))
        t=stop
    tri=grid['top'];area=np.linalg.norm(np.cross(X[tri[:,1]]-X[tri[:,0]],X[tri[:,2]]-X[tri[:,0]]),axis=1)/2
    area_per=np.zeros(len(X));np.add.at(area_per,tri.ravel(),np.repeat(area/3,3))
    top=np.flatnonzero(area_per);R=pose[:9].reshape(3,3)
    world=(X[top]+u[top]-pose[9:])@R.T;previous=(X[top]+old[top]-prior[9:])@prior[:9].reshape(3,3).T
    d=world[:,2];assert d.min()>0;t=np.minimum(1,d/dh)
    force=area_per[top]*(1000*dh)*(2*(t-1)*np.log(t)+(t-1)**2/t)
    slip=world[:,:2]-previous[:,:2];mu_local=np.where((previous[:,2]>0)&(previous[:,2]<dh),.3,0.)
    f=np.c_[-(mu_local*force)[:,None]*slip/np.sqrt((slip**2).sum(1)+.05**2)[:,None],force]
    r[top]-=f@R;rn=np.linalg.norm(r[free],axis=1)
    sweep,div=plane_sweep(X[top],old[top],u[top],prior,pose)
    return dict(certified_sweep_min_mm=sweep,sweep_segments=div,max_N=float(rn.max()),L2_N=float(np.linalg.norm(rn)),min_J=min_J,minimum_surface_d_mm=float(d.min()),force_world_N=f.sum(0).tolist(),moment_pad_origin_world_Nm=(.001*np.cross((X[top]+u[top])@R.T,f).sum(0)).tolist())

