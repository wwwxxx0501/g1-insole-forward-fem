"""Surface-only POD and a thin-film magnetic closure.

No volume displacement nodes, volume modes or mechanical force decoder are
stored. A single surface does not specify a finite-thickness magnetic film:
the optional magnetic optimization explicitly assumes an incompressible
Kirchhoff-Love director (or a fixed vertical director as an ablation).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .magnetics import MU0, dipole_field


class SurfacePOD:
    def __init__(self, surface_reference_m, surface_triangles, snapshots_m, rank=24):
        self.reference_m = np.asarray(surface_reference_m,float).copy()
        self.triangles = np.asarray(surface_triangles,int).copy()
        u = np.asarray(snapshots_m,float)
        if self.reference_m.ndim!=2 or self.reference_m.shape[1]!=3 or u.ndim!=3 or u.shape[1:]!=self.reference_m.shape or len(u)<2:
            raise ValueError('expected training data (samples, surface nodes, 3)')
        if not np.isfinite(u).all() or not np.isfinite(self.reference_m).all():
            raise ValueError('nonfinite surface data')
        tri=self.reference_m[self.triangles]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
        mass=np.zeros(len(self.reference_m))
        np.add.at(mass,self.triangles.ravel(),np.repeat(area/3,3))
        if np.any(mass<=0):
            raise ValueError('every surface node must belong to a nondegenerate face')
        self.weights=np.repeat(np.sqrt(mass/mass.mean()),3)
        self.mean_m=u.mean(axis=0)
        _,singular,vt=np.linalg.svd((u-self.mean_m).reshape(len(u),-1)*self.weights,full_matrices=False)
        self.rank=min(rank,int(np.sum(singular>singular[0]*1e-10)))
        self.scales=singular[:self.rank]/np.sqrt(len(u)-1)
        self.unit=vt[:self.rank]
        self.basis_m=(self.unit/self.weights*self.scales[:,None]).reshape(self.rank,-1,3)

    def encode(self,u):
        u=np.asarray(u)
        if u.shape[-2:]!=self.reference_m.shape:
            raise ValueError('surface-only displacement shape mismatch')
        return ((u-self.mean_m).reshape(*u.shape[:-2],-1)*self.weights)@self.unit.T/self.scales

    def decode(self,c):
        return self.mean_m+np.einsum('...k,kni->...ni',c,self.basis_m)


class SurfaceMagneticModel:
    def __init__(self, pod, observers_m, period_m, remanence_t, thickness_m=.0005,
                 cells=72, director='incompressible_normal'):
        if director not in ('incompressible_normal','vertical'):
            raise ValueError('unknown film director closure')
        self.pod,self.observers=pod,np.asarray(observers_m,float)
        self.director=director
        xy=pod.reference_m[:,:2]
        lo,hi=xy.min(axis=0),xy.max(axis=0)
        step=(hi-lo)/cells
        points=np.array([[x,y] for y in np.linspace(lo[1]+step[1]/2,hi[1]-step[1]/2,cells)
                         for x in np.linspace(lo[0]+step[0]/2,hi[0]-step[0]/2,cells)])
        triangles=xy[pod.triangles]
        dm=np.stack((triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=2)
        self.dm_inv=np.linalg.inv(dm)
        candidate=cKDTree(triangles.mean(axis=1)).query(points,k=min(16,len(triangles)))[1]
        local=np.einsum('pkij,pkj->pki',self.dm_inv[candidate],points[:,None]-triangles[candidate,0])
        bary=np.concatenate((1-local.sum(axis=2,keepdims=True),local),axis=2)
        inside=np.min(bary,axis=2)>=-1e-9
        if not inside.any(axis=1).all():
            raise ValueError('surface quadrature cell could not be located')
        selected=inside.argmax(axis=1)
        self.face=candidate[np.arange(len(points)),selected]
        self.bary=bary[np.arange(len(points)),selected]
        self.depths=np.array([-.75,-.25])*thickness_m
        phase=2*np.pi*points[:,0]/period_m
        volume=np.prod(step)*thickness_m/2
        self.m0=remanence_t/MU0*volume*np.column_stack((np.sin(phase),np.zeros(len(points)),np.cos(phase)))
        self.baseline_t=self.field_from_surface(np.zeros_like(pod.reference_m))

    def field_from_surface(self,u):
        tri=(self.pod.reference_m+u)[self.pod.triangles]
        tangents=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2)@self.dm_inv
        tx,ty=tangents[:,:,0],tangents[:,:,1]
        cross=np.cross(tx,ty)
        norm2=np.sum(cross**2,axis=1)
        if np.min(norm2)<.04 or np.min(cross[:,2])<=0:
            raise ValueError('folded or collapsed surface')
        d=cross/norm2[:,None] if self.director=='incompressible_normal' else np.tile([0.,0.,1.],(len(tri),1))
        f=np.stack((tx,ty,d),axis=2)[self.face]
        top=np.einsum('pa,pai->pi',self.bary,tri[self.face])
        positions=np.concatenate([top+z*d[self.face] for z in self.depths])
        moments=np.tile(np.einsum('pij,pj->pi',f,self.m0),(2,1))
        return dipole_field(positions,moments,self.observers)

    def predict(self,c):
        return self.field_from_surface(self.pod.decode(c))-self.baseline_t

    def jacobian(self,c,step=1e-4):
        eye=np.eye(self.pod.rank)*step
        return np.stack([(self.predict(c+v)-self.predict(c-v))/(2*step) for v in eye],axis=-1)

    def fit(self,delta,initial,noise_t,weight=1.,max_nfev=25):
        initial=np.asarray(initial,float)
        noise=np.broadcast_to(noise_t,np.asarray(delta).shape).ravel()
        def residual(c):
            try:
                magnetic=(self.predict(c)-delta).ravel()/noise
            except ValueError:
                magnetic=np.full(np.asarray(delta).size,1e6)
            return np.r_[magnetic,np.sqrt(weight)*(c-initial)]
        fit=least_squares(residual,initial,max_nfev=max_nfev,ftol=1e-5,xtol=1e-5,gtol=1e-5,
                          bounds=(np.minimum(initial-1e-6,-8),np.maximum(initial+1e-6,8)))
        valid=True
        try:
            self.predict(fit.x)
        except ValueError:
            valid=False
        return (fit.x if valid else initial), bool(fit.success and valid), int(fit.nfev)
