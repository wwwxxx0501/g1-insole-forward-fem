"""Independent NumPy FP64 reassembly, using identical material quadrature sites."""
from pathlib import Path
import os, json, itertools, hashlib
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def assemble(X,T,fixed,mat,faces,rule,u,old,pose,prev,anchor,scale,cal,chain=None,geometry=None,dt_s=.001,traction_provider=None,box_half=None,box_edge=.5,extra_contact_forces=None,diagnostics=None,fbar_width=6,experimental_fbar_stab_alpha=0.0):
    if fbar_width not in (3,6):raise ValueError("invalid F-bar width")
    box_core=np.array([6.,2.5,10.] if box_half is None else box_half,dtype=float)-box_edge
    if (box_core<0).any():raise ValueError("invalid rounded box dimensions")
    edges=X[T[:,1:]]-X[T[:,:1]]
    V=np.linalg.det(edges)/6
    g=np.swapaxes(np.linalg.inv(edges),1,2)
    g=np.concatenate([-g.sum(1)[:,None,:],g],axis=1)
    I=np.eye(3);F=I+np.einsum('tai,taj->tij',u[T],g);prior=I+np.einsum('tai,taj->tij',old[T],g)
    J=np.linalg.det(F);assert np.min(J)>0
    if diagnostics is not None:
        from independent import jacobian_stats
        diagnostics.update(jacobian_stats(J,V,fbar_width))
    Vp=V.reshape(-1,fbar_width);Jp=J.reshape(-1,fbar_width);jb=np.repeat((Vp*Jp).sum(1)/Vp.sum(1),fbar_width)
    nu=np.where(mat,cal['film_nu'],cal['bulk_nu'])
    mu=scale*np.where(mat,cal['film_E_MPa'],cal['bulk_E_MPa'])/(2*(1+nu));lam=2*mu*nu/(1-2*nu)
    cof=J[:,None,None]*np.linalg.inv(F).transpose(0,2,1);tr=(F**2).sum((1,2));s=(jb/J)**(2/3)
    mean=(V*(mu*(s*tr/3-1)+lam*np.log(jb))).reshape(-1,fbar_width).sum(1)/(Vp*Jp).sum(1)
    inv=np.zeros_like(J);low=J<.5;y=2*J[low]-1;inv[low]=-5*mu[low]*(2*y*np.log(2*J[low])+y*y/(2*J[low]))
    P=(mu*s)[:,None,None]*F+(np.repeat(mean,fbar_width)+inv-mu*s*tr/(3*J))[:,None,None]*cof
    if experimental_fbar_stab_alpha:
        from independent import stab_response
        if fbar_width != 6:
            raise ValueError("stabilization requires six tets")
        P += stab_response(F,V,lam,experimental_fbar_stab_alpha)[1]
    Cd=F.transpose(0,2,1)@F-prior.transpose(0,2,1)@prior
    eta_dt=cal['bulk_E_MPa']/(2*(1+cal['bulk_nu']))*(.1/(2*np.pi*140))/dt_s
    P+=(~mat.astype(bool))[:,None,None]*eta_dt*(F@Cd)
    nodal=np.zeros_like(X);f=V[:,None,None]*np.einsum('tij,taj->tai',P,g)
    np.add.at(nodal,T.ravel(),f.reshape(-1,3));result=np.zeros(3)
    for i in range(0,len(faces),24):
        ix=faces[i:i+24];w=rule[i:i+24];pos=np.einsum('fqa,faj->fqj',w[:,:,:3],(X+u)[ix]);before=np.einsum('fqa,faj->fqj',w[:,:,:3],(X+old)[ix])
        area=np.linalg.norm(np.cross(X[ix[:,1]]-X[ix[:,0]],X[ix[:,2]]-X[ix[:,0]]),axis=1)/2
        if traction_provider is not None:
            tr=traction_provider(pos,before,area,w,ix)
            result+=tr.sum((0,1))
            np.add.at(nodal,ix.ravel(),-np.einsum('fqa,fqi->fai',w[:,:,:3],tr).reshape(-1,3))
            continue
        if chain is not None:
            from surface_witness import chain_tractions
            offset=np.einsum('fqa,faj->fqj',w[:,:,:3],anchor[ix])
            tr=chain_tractions(pos,before,area,w,offset,chain)
            result+=tr.sum((0,1))
            np.add.at(nodal,ix.ravel(),-np.einsum('fqa,fqi->fai',w[:,:,:3],tr).reshape(-1,3))
            continue
        if geometry is not None:
            kind,radius,half=geometry
            R=pose[:9].reshape(3,3);x=(pos-pose[9:])@R.T
            if kind=='sphere':
                length=np.linalg.norm(x,axis=2);local=x/np.maximum(length,1e-30)[:,:,None];d=length-radius
            else:
                rr=np.linalg.norm(x[:,:,:2],axis=2);a=rr-radius+.5;b=np.abs(x[:,:,2])-half+.5
                ap=np.maximum(a,0);bp=np.maximum(b,0);length=np.hypot(ap,bp)
                d=np.where(length>0,length,np.maximum(a,b))-.5
                wa=np.where(length>0,ap/np.maximum(length,1e-30),(a>=b).astype(float))
                wb=np.where(length>0,bp/np.maximum(length,1e-30),(b>a).astype(float))
                local=np.concatenate([wa[:,:,None]*x[:,:,:2]/np.maximum(rr,1e-30)[:,:,None],(wb*np.sign(x[:,:,2]))[:,:,None]],axis=2)
            used=w[:,:,3]>0;assert (d[used]>0).all()
            d=np.where(used,d,.005);n=local@R
            xp=(before-prev[9:])@prev[:9].reshape(3,3).T
            slip=(x-xp+np.einsum('fqa,faj->fqj',w[:,:,:3],anchor[ix]))@R
            slip-=n*np.sum(n*slip,2)[:,:,None]
            length=np.linalg.norm(slip,axis=2)
            phi=np.where(length<.05,2/.05-length/.05**2,1/np.maximum(length,.05))
            t=np.minimum(d/.005,1);pressure=area[:,None]*w[:,:,3]*5*(2*(t-1)*np.log(t)+(t-1)**2/t)
            tr=pressure[:,:,None]*(n-.3*phi[:,:,None]*slip)
            result+=tr.sum((0,1))
            np.add.at(nodal,ix.ravel(),-np.einsum('fqa,fqi->fai',w[:,:,:3],tr).reshape(-1,3))
            continue
        R=pose[:9].reshape(3,3);x=(pos-pose[9:])@R.T;z=x-np.clip(x,-box_core,box_core)
        nr=44;start=w.shape[1]-2*nr-3;reg=np.ones(w.shape[:2]);mgrad=np.zeros((len(ix),36));rot_edges=[]
        for slot in range(nr):
            j0=start+slot;j1=j0+nr
            if slot>=36:
                corner=box_core*np.array([1 if (slot-36)&(1<<j) else -1 for j in range(3)])
                for a in (j0,j1):z[:,a]=x[:,a]-corner
                continue
            a=slot//12;b=(a+1)%3;axis=slot%12//4;mask=slot%4;core=np.zeros(3)
            for l in (0,1):
                t=(axis+1+l)%3;core[t]=box_core[t]*(1 if mask&(1<<l) else -1)
            lmax=box_core[axis]
            for t in (j0,j1):
                z[:,t]=x[:,t]-core;z[:,t,axis]-=np.clip(x[:,t,axis],-lmax,lmax)
            rest=X[ix[:,b]]-X[ix[:,a]];e=(rest+u[ix[:,b]]-u[ix[:,a]])@R.T;e[:,axis]=0.;rot_edges.append(e)
            th=.001*np.sum(rest*rest,axis=1);y=np.minimum(1.,np.sum(e*e,axis=1)/th)
            reg[:,j0]=reg[:,j1]=y*(2-y);mgrad[:,slot]=2*(1-y)/th
        rad=np.linalg.norm(z,axis=2);n=(z/rad[:,:,None])@R
        d=rad-box_edge;assert d.min()>0
        xp=(before-prev[9:])@prev[:9].reshape(3,3).T
        slip=(x-xp+np.einsum('fqi,fij->fqj',w[:,:,:3],anchor[ix]))@R;slip-=n*np.sum(n*slip,2)[:,:,None]
        t=np.minimum(d/.005,1);pressure=area[:,None]*w[:,:,3]*5*(2*(t-1)*np.log(t)+(t-1)**2/t)
        pressure*=reg
        normal=pressure[:,:,None]*n;normal[:,start+nr:start+2*nr]=0
        slip_length=np.linalg.norm(slip,axis=2);phi=np.where(slip_length<.05,2./.05-slip_length/(.05**2),1./np.maximum(slip_length,.05))
        friction=-.3*pressure[:,:,None]*slip*phi[:,:,None];friction[:,start:start+nr]=0
        tr=normal+friction
        potential=-area[:,None]*w[:,:,3]*.025*(t-1)**2*np.log(t)
        for slot,edge in enumerate(rot_edges):
            a=slot//12;b=(a+1)%3;k=start+slot
            correction=(2*potential[:,k]*mgrad[:,slot])[:,None]*(edge@R)
            tr[:,-3+a]+=correction;tr[:,-3+b]-=correction
        result+=tr.sum((0,1));np.add.at(nodal,ix.ravel(),-np.einsum('fqa,fqi->fai',w[:,:,:3],tr).reshape(-1,3))
    if extra_contact_forces is not None:
        nodal-=extra_contact_forces;result+=extra_contact_forces.sum(0)
    free=nodal[~fixed]
    return np.linalg.norm(free,axis=1).max(),np.linalg.norm(free),J.min(),result

