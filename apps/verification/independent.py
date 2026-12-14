"""CPU FP64 assembly from archived arrays, independently of CUDA kernels or cuDSS."""
from pathlib import Path
import json,hashlib
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[2]
from swept_plane import plane_sweep
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def jacobian_stats(J, V, width=6):
    """Peak over macros of peak tet J divided by its own reference-volume
    weighted J_bar. Report the distinct arithmetic-mean convention separately.
    """
    j, v = J.reshape(-1,width), V.reshape(-1,width)
    bar = (j*v).sum(1)/v.sum(1)
    peak = j.max(1)
    ratio = j / bar[:, None]
    return dict(max_J=float(j.max()), J_bar_min=float(bar.min()),
                J_bar_max=float(bar.max()), macro_ratio_max=float((peak/bar).max()),
                macro_ratio_min=float(ratio.min()),
                max_intra_dev=float(np.max(np.abs(ratio - 1.0))),
                intra_J_spread_max=float((peak / j.min(1)).max()),
                intra_V0_spread_max=float((v.max(1) / v.min(1)).max()),
                macro_ratio_unweighted_max=float((peak/j.mean(1)).max()))


def check(state,grid,dt,dh=.005,material=None,*,fbar_width=6,contact_out=None,experimental_fbar_stab_alpha=0.0):
    if fbar_width not in (3,6):raise ValueError("invalid F-bar width")
    X,T=grid['nodes'],grid['cells'];fixed=grid['fixed'];free=np.ones(len(X),bool);free[fixed]=False
    u,old=state['u_mm'],state['previous_u_mm'];pose,prior=state['pose'],state['previous_pose']
    r=np.zeros_like(X);min_J=np.inf;stats={};cfg=material or json.loads((ROOT/'configs/calibrated_shared_material.json').read_text());mu=cfg['bulk_E_MPa']/(2*(1+cfg['bulk_nu']));t=0
    while t<len(T):
        stop=min(t+6*1024,len(T));ix=T[t:stop];mat=grid['material'][t:stop]
        dm=X[ix[:,1:]]-X[ix[:,:1]];v=np.linalg.det(dm)/6
        g=np.linalg.inv(dm).transpose(0,2,1);g=np.concatenate([-g.sum(1)[:,None],g],axis=1)
        eye=np.eye(3);F=eye+np.einsum('tai,taj->tij',u[ix],g);Fold=eye+np.einsum('tai,taj->tij',old[ix],g)
        J=np.linalg.det(F);min_J=min(min_J,float(J.min()));assert np.all(J>0)
        for key,value in jacobian_stats(J,v,fbar_width).items():
            reduce = min if key.endswith('_min') else max
            stats[key] = reduce(stats.get(key,value),value)
        jp=J.reshape(-1,fbar_width);vp=v.reshape(-1,fbar_width);bar=np.repeat((jp*vp).sum(1)/vp.sum(1),fbar_width)
        nu=np.where(mat,cfg['film_nu'],cfg['bulk_nu']);mu0=np.where(mat,cfg['film_E_MPa'],cfg['bulk_E_MPa'])/(2*(1+nu));lam=2*mu0*nu/(1-2*nu);I=(F**2).sum((1,2));s=(bar/J)**(2/3)
        p=np.repeat((v*(mu0*(s*I/3-1)+lam*np.log(bar))).reshape(-1,fbar_width).sum(1)/(jp*vp).sum(1),fbar_width)
        y=2*J-1;inv=np.where(J<.5,-5*mu0*(2*y*np.log(2*J)+y*y/(2*J)),0)
        P=(mu0*s)[:,None,None]*F+(p+inv-mu0*s*I/(3*J))[:,None,None]*(J[:,None,None]*np.linalg.inv(F).transpose(0,2,1))
        if experimental_fbar_stab_alpha:
            if fbar_width != 6:
                raise ValueError("stabilization requires six tets")
            P += stab_response(F,v,lam,experimental_fbar_stab_alpha)[1]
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
    if contact_out is not None:
        contact_out.update(force=f,points=X[top]+u[top])
    r[top]-=f@R;rn=np.linalg.norm(r[free],axis=1)
    sweep,div=plane_sweep(X[top],old[top],u[top],prior,pose)
    return dict(**stats,certified_sweep_min_mm=sweep,sweep_segments=div,max_N=float(rn.max()),L2_N=float(np.linalg.norm(rn)),min_J=min_J,minimum_surface_d_mm=float(d.min()),force_world_N=f.sum(0).tolist(),moment_pad_origin_world_Nm=(.001*np.cross((X[top]+u[top])@R.T,f).sum(0)).tolist())


def stab_response(F, volume, lam, alpha, direction=None):
    """Return total energy, first Piola stress and optional exact D P[direction].

    w=V/sum(V), H=I-1 w^T, d=H J. Then dE/dJ=V*p, p=alpha H diag(lam) d,
    including the weighted projection for nonuniform Lamé coefficients.
    C=cof(F), P=p C, DP=alpha C H diag(lam) H (C:dF) + p DC[dF].
    The second H couples all six tets. Multiplication by V is deferred until
    nodal assembly. Centering on lane zero keeps equal J exactly stress free.
    """
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("invalid alpha")
    V = volume.reshape(-1,6)
    w = V / V.sum(axis=1,keepdims=True)
    def center(a):
        x = a.reshape(-1,6)
        x = x - x[:,:1]
        return (x - (x*w).sum(axis=1,keepdims=True)).ravel()
    J = np.linalg.det(F)
    diff = center(J)
    energy = .5*alpha*np.dot(volume,lam*diff**2)
    invT = np.linalg.inv(F).transpose(0,2,1)
    C = J[:,None,None]*invT
    pressure = alpha*center(lam*diff)[:,None,None]
    if direction is None:
        return energy, pressure*C
    dJ = np.einsum('tij,tij->t',C,direction)
    dC = dJ[:,None,None]*invT - C @ direction.transpose(0,2,1) @ invT
    dp = alpha*center(lam*center(dJ))
    return energy, pressure*C, dp[:,None,None]*C + pressure*dC


def region_jacobians(J, V, bulk, rim, width=6):
    """Region masks select tets only after forming complete weighted macros."""
    J, V, bulk, rim = map(np.asarray, (J, V, bulk, rim))
    if (not J.shape == V.shape == bulk.shape == rim.shape or
            J.ndim != 1 or bulk.dtype != bool or rim.dtype != bool):
        raise ValueError('one bulk and rim flag per tet required')
    stats = jacobian_stats(J, V, width)
    w = V.reshape(-1, width)
    bar = (J.reshape(w.shape)*w).sum(1)/w.sum(1)
    dev = abs(J/np.repeat(bar, width)-1)
    def peak(a, mask):
        return float(a[mask].max()) if mask.any() else None
    d, interior = peak(dev, bulk), peak(J, ~rim)
    stats.update(min_J=float(J.min()), min_J_bar=stats['J_bar_min'],
                 D_bulk=d, bulk_kept=int(bulk.sum()), bulk_excluded=int((~bulk).sum()),
                 max_J_interior=interior, max_J_rim=peak(J, rim), rim_count=int(rim.sum()),
                 gates=dict(min_J_bar=bool(bar.min() > .5), D_bulk=d is not None and d < .5,
                            max_J_interior=interior is not None and interior < 2.))
    return stats
