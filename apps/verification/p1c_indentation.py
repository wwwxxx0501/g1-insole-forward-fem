"""Quasistatic P1-C fixture. Units N, mm, MPa. No history variable or drag."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import argparse
import json
import subprocess
import time
import numpy as np
import cupy as cp
from direct_setup import DeviceLU
from independent import jacobian_stats

ROOT = Path(__file__).resolve().parents[2]
CAL = json.loads((ROOT/'configs/calibrated_shared_material.json').read_text())
DH = .005
STAB = ['volume_variance::add<false,float>', 'volume_variance::add<true,float>']


@lru_cache(None)
def kernels():
    root = ROOT/'cpp/unified'
    code = (root/'witness.cu').read_text() + (root/'elastic_sympairs.cu').read_text().replace(
        '#include "prism_tangent.cuh"',(root/'prism_tangent.cuh').read_text())
    code += (root/'cpp/runtime/fbar_stab.cuh').read_text()
    code += r"""
    template<int n,class T>
    __global__ void reduce_ordered(int N,const int* offsets,const int* corners,
                                   const T* x,T* y){
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=N*n)return;
        T s=0;
        for(int j=offsets[i/n];j<offsets[i/n+1];++j)s+=x[corners[j]*n+i%n];
        y[i]=s;
    }
    """
    names = STAB + ['reduce_ordered<3,double>','reduce_ordered<9,float>',
                    'witness_el','prism_witness_el','elastic_pairs','prism_elastic_pairs']
    mod = cp.RawModule(code=code,options=('--std=c++17',),name_expressions=names)
    return {name:mod.get_function(name) for name in names}


def mesh(n,nz,film,side,arm,skew):
    a = np.linspace(-side/2,side/2,n+1)
    xy = np.stack(np.meshgrid(a,a),axis=-1).reshape(-1,2)
    z = np.r_[np.linspace(0,7,nz+1),np.linspace(7,7.4,film+1)[1:]]
    N = len(xy)
    y,x = np.indices((n,n)).reshape(2,-1)
    start = y*(n+1)+x
    # Ordered prism extrusion makes all shared vertical face diagonals conform.
    flip = (x+y)%2==1 if arm=='C' else np.zeros(n*n,bool)
    target = (n//2)*n+n//2
    if skew:
        # b-c=1/35, b/(1-c)=1.5. Move the same column in all arms.
        c=(1.5-1/35)/2.5
        xy[start[target]+1] = xy[start[target]] + side/n*np.array([c+1/35,c])
        flip[:]=False
        flip[target]=arm=='C'
    quads = start[:,None]+np.array([0,1,n+1,n+2])
    tri = np.where(flip[:,None,None],[[0,1,2],[1,2,3]],[[0,1,3],[0,2,3]])
    top = np.take_along_axis(quads,tri.reshape(-1,6),axis=1).reshape(-1,3)
    mat = np.repeat(np.arange(nz+film)>=nz,n*n*6)
    X = np.c_[np.tile(xy,(len(z),1)),np.repeat(z,N)]
    ids = np.c_[quads,quads+N]
    ids = (ids[None]+N*np.arange(len(z)-1)[:,None,None]).reshape(-1,8)
    prism = np.concatenate([tri,tri+4],axis=2)
    loc = prism[:,:,[[0,1,2,5],[0,1,4,5],[0,3,4,5]]].reshape(-1,6,4)
    loc = np.tile(loc,(len(z)-1,1,1))
    T = np.take_along_axis(ids,loc.reshape(-1,24),axis=1).reshape(-1,4)
    dm = X[T[:,1:]]-X[T[:,:1]]
    V = np.linalg.det(dm)/6
    # Preserve the local ordering, using absolute integration weights.
    assert np.min(abs(V))>0
    V = abs(V)
    g = np.linalg.inv(dm).transpose(0,2,1)
    g = np.concatenate([-g.sum(1,keepdims=True),g],axis=1)
    area = np.bincount(top.ravel(),weights=np.repeat(V[-6*n*n::3]/(z[-1]-z[-2]),3))
    assert np.isclose(area.sum(),side**2)
    return X,N,ids,loc,T,V,g,mat,area,target


def incidence(index,count):
    a=index.ravel()
    valid=np.flatnonzero(a>=0)
    order=valid[np.argsort(a[valid],kind='stable')]
    offsets=np.r_[0,np.cumsum(np.bincount(a[valid],minlength=count))]
    return cp.asarray(offsets,'i'),cp.asarray(order,'i')


class Pad:
    def __init__(self,n,nz,film,side,arm,skew,ldlt=False):
        self.mtype=1 if ldlt else 3
        X,N,ids,loc,T,V,g,mat,area,target = mesh(n,nz,film,side,arm,skew)
        self.N,self.nf,self.np = N,len(X)-N,len(ids)
        self.V,self.X,self.area = V,cp.asarray(X[N:]),cp.asarray(area)
        self.target = np.arange(target,len(ids),n*n)
        self.width = 3 if arm=='B' else 6
        prefix='prism_' if arm=='B' else ''
        self.fn = kernels()
        self.res = self.fn[prefix+'witness_el']
        self.K = self.fn[prefix+'elastic_pairs']
        self.id,self.loc=cp.asarray(ids-N,'i'),cp.asarray(loc,'i')
        nu = np.where(mat,CAL['film_nu'],CAL['bulk_nu'])
        mu = np.where(mat,CAL['film_E_MPa'],CAL['bulk_E_MPa'])/(2*(1+nu))
        self.data = tuple(cp.ascontiguousarray(cp.asarray(v)) for v in (g,V,mu,2*mu*nu/(1-2*nu)))
        self.small = tuple(v.astype('f') for v in self.data)
        self.r = cp.zeros((len(T)*4,3))
        self.e,self.J = cp.zeros(self.np),cp.ones(len(T))
        self.rmap = incidence(T-N,self.nf)
        a = ids-N
        keys = np.where((a[:,:,None]>=0)&(a[:,None,:]>=0),
                        a[:,:,None]*self.nf+a[:,None,:],-1)
        uniq = np.unique(keys[keys>=0])
        slots = np.where(keys<0,-1,np.searchsorted(uniq,keys))
        self.slots = cp.asarray(slots,'i')
        self.blocks = cp.empty((len(uniq),3,3),'f')
        self.kmap = incidence(slots,len(uniq))
        self.diag = cp.asarray(np.searchsorted(uniq,np.arange(self.nf)*(self.nf+1)))
        self.patch = cp.empty((len(ids)*64,9),'f')
        self.z = dict(ip=np.r_[0,np.bincount(uniq//self.nf).cumsum()].astype('i'),
                      cols=(uniq%self.nf).astype('i'))
        self.lu = DeviceLU(self,mtype=self.mtype,mview=1)
        self.temp = cp.empty(self.e.shape,'f'),cp.empty(self.J.shape,'f')
        self.ready = False

    def add_stab(self,q,tangent):
        if self.alpha:
            assert self.width==6
            self.fn[STAB[tangent]]((self.np,),(128,),(
                self.id,self.loc,self.data[0],self.data[1],self.data[3],q,
                np.float64(self.alpha),self.r,self.e,self.patch,np.uint64(0)))

    def gap(self,q):
        d = self.X[-self.N:]+q[-self.N:]-self.center
        length = cp.linalg.norm(d,axis=1)
        return length-self.radius,d/length[:,None]

    def evaluate(self,q):
        self.res(((8*self.np+127)//128,),(128,),(
            np.int32(self.np),self.id,self.loc,*self.data,q,self.r,self.e,self.J,np.int32(1)))
        self.add_stab(q,False)
        d,n=self.gap(q)
        if d.min().item()<=0 or not cp.isfinite(self.e).all().item():
            return np.inf,None
        t=cp.minimum(1.,d/DH)
        y=t-1
        ln=cp.log(t)
        k=1000*self.area
        f=k*DH*(2*y*ln+y*y/t)
        stiffness=-k*(2*ln+4*y/t-y*y/t**2)
        bend=f/(self.radius+d)
        self.H=(stiffness+bend)[:,None,None]*n[:,:,None]*n[:,None,:]-bend[:,None,None]*cp.eye(3)
        self.force=-(n[:,2]*f).sum().item()
        self.min_d=d.min().item()
        r=cp.empty_like(q)
        self.fn['reduce_ordered<3,double>'](((q.size+127)//128,),(128,),(
            np.int32(self.nf),*self.rmap,self.r,r))
        r[-self.N:]-=f[:,None]*n
        return (self.e.sum()-(k*DH**2*y*y*ln).sum()).item(),r

    def direction(self,q,r,shift):
        self.K((self.np,),(128,),(np.int32(self.np),self.id,self.loc,self.slots,
              *self.small,q.astype('f'),self.patch,*self.temp,np.int32(1)))
        self.add_stab(q,True)
        self.fn['reduce_ordered<9,float>'](((self.blocks.size+127)//128,),(128,),(
            np.int32(len(self.blocks)),*self.kmap,self.patch,self.blocks))
        self.blocks[self.diag[-self.N:]]+=self.H.astype('f')
        if shift:
            self.blocks[self.diag]+=cp.eye(3,dtype='f')*shift
        lu=self.lu
        lu.values[:]=self.blocks.ravel()[lu.order]
        lu.vec[0][0][:]=-r.ravel()
        if not self.ready:
            lu.phase(3,lu.vec)
            self.ready=True
        lu.phase(4,lu.vec)
        info,size=ct.c_int(),ct.c_size_t()
        lu.call('DataGet',lu.h,lu.data,0,ct.byref(info),ct.c_size_t(4),ct.byref(size))
        if size.value!=4 or info.value:
            return cp.full_like(q,cp.nan)
        lu.phase(1008,lu.vec)
        return lu.vec[1][0].reshape(-1,3).astype('d')

    def solve(self,q,depth,radius,alpha,verbose=False):
        self.radius,self.alpha=radius,alpha
        self.center=cp.array([0.,0.,7.4+radius-depth])
        q=q.copy()
        d,_=self.gap(q)
        # Smooth the feasible predictor through the bonded thickness.
        surf=self.X[-self.N:]+q[-self.N:]
        z=self.center[2]-cp.sqrt(cp.maximum(0.,(radius+.0045)**2-(surf[:,:2]**2).sum(1)))
        q[:,2].reshape(-1,self.N)[:]+=cp.minimum(0.,z-surf[:,2])*(self.X[:,2].reshape(-1,self.N)/7.4)
        E,r=self.evaluate(q)
        if r is None:
            raise ValueError('invalid predictor')
        for it in range(120):
            mx=cp.linalg.norm(r,axis=1).max().item()
            if verbose:
                print(depth,it,E,mx,self.force,self.min_d,flush=True)
            if mx<=1.e-6:
                J=self.J.get()
                z=jacobian_stats(J,self.V,self.width)
                z.update(depth_mm=depth,max_N=mx,F_N=self.force,min_d_mm=self.min_d,
                         min_J=float(J.min()),iterations=it,energy_N_mm=E)
                a=J.reshape(-1,6)[self.target].ravel()
                b=self.V.reshape(-1,6)[self.target].ravel()
                z['center_column']=dict(min_J=float(a.min()),**jacobian_stats(a,b,self.width),
                                        pair_V_ratio=float(np.max(np.ptp(b.reshape(-1,6),axis=1)/b.reshape(-1,6).min(1)+1)))
                return q,z
            for shift in ((.12,1.,10.) if it<3 and depth>3 else (0.,.03,.2,1.,10.)):
                oldgap,_=self.gap(q)
                # Normal retraction prevents large tangential Newton updates
                # from losing an entire active contact patch at once.
                limit=cp.where((oldgap<DH-.00001),oldgap+.00035,cp.inf)
                step=self.direction(q,r,shift)
                slope=(step*r).sum().item()
                if verbose and shift: print("shift",shift,slope,cp.max(abs(step)),flush=True)
                if not np.isfinite(slope) or slope>=0:
                    if not np.isfinite(slope):
                        self.lu.close()
                        self.lu=DeviceLU(self,mtype=self.mtype,mview=1)
                        self.ready=False
                    continue
                for j in range(23):
                    t=.5**j
                    trial=q+t*step
                    gap,n=self.gap(trial)
                    trial[-self.N:]+=(cp.clip(gap,cp.minimum(.00478,.92*oldgap),limit)-gap)[:,None]*n
                    new,rr=self.evaluate(trial)
                    if new<=E+1.e-4*t*slope+1.e-11:
                        q,E,r=trial,new,rr
                        break
                else:
                    self.evaluate(q)
                    continue
                break
            else:
                raise RuntimeError(('line search',depth,it,E,mx))
        raise RuntimeError(('iterations',depth,mx))


def run(path,arm,alpha,level,n0=12,z0=2,side=48,skew=False,verbose=False,ldlt=False):
    n,nz,film = n0*2**level,z0*2**level,2**level
    pad=Pad(n,nz,film,side,arm,skew,ldlt)
    q=cp.zeros_like(pad.X)
    rows=[]
    git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    doc=dict(arm=arm,alpha=alpha,fbar_width=pad.width,git=git,source=str(path),
             side_mm=side,h_mm=side/n,n=n,bulk_layers=nz,film_layers=film,
             nodes=pad.nf+pad.N,tets=len(pad.V),radius_mm=35.,dh_mm=DH,
             viscosity=0,friction=0,ldlt=ldlt,material=CAL,level=level,skew=skew,rows=rows)
    try:
        for depth in (1.5,3.,4.,4.8,5.3,5.7):
            start=time.perf_counter()
            q,row=pad.solve(q,depth,doc['radius_mm'],alpha,verbose)
            row['wall_ms']=1000*(time.perf_counter()-start)
            rows.append(row)
            print(path,depth,row['F_N'],row['J_bar_min'],row['max_intra_dev'],row['max_N'],flush=True)
            path.write_text(json.dumps(doc,indent=2,allow_nan=False))
        np.savez_compressed(path.with_suffix('.npz'),q=q.get())
    finally:
        pad.lu.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('arm',choices=['A','B','C'])
    parser.add_argument('alpha',type=float)
    parser.add_argument('level',type=int)
    parser.add_argument('--n0',type=int,default=12)
    parser.add_argument('--z0',type=int,default=2)
    parser.add_argument('--side',type=float,default=48.)
    parser.add_argument('--skew',action='store_true')
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--ldlt',action='store_true')
    opt=parser.parse_args()
    if opt.path.exists() or opt.alpha<0 or (opt.alpha and opt.arm=='B'):
        parser.error('new file and valid arm required')
    run(**vars(opt))
