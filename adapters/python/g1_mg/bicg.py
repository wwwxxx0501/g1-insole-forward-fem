"""Guarded BiCGStab conditional graph, GPU-only branch and stopping test."""
import os
import cupy as cp
import numpy as np
from .control import Conditional
class BoundedBiCG:
    def __init__(self,level,b,stream,core,tol=1.e-3,cap=24,gcr=None):
        self.level=level;self.b=b
        self.x,self.r,self.shadow,self.p,self.v=[cp.zeros_like(b) for _ in range(5)]
        self.norm,self.rho,self.alpha,self.omega=[cp.zeros(1,'f') for _ in range(4)]
        self.it,self.live=[cp.zeros(1,'i') for _ in range(2)]
        self.tol=tol;self.cap=cap;self.pool=[];self.leaves=[]
        if level.fused:
            self.kernels={name:level.raw('mg.cu','bicg_'+name) for name in ('start','scalar0','step1','scalar1','step2','products','scalar2','update','stop')}
            self.eta=tol if isinstance(tol,cp.ndarray) else cp.asarray([tol],dtype='f')
            self.valid=cp.zeros(1,'i');self.partial=cp.empty((128,3),'f')
        self.gcr=level.fused and (os.getenv('TACTILE_MG_GCR')=='1' if gcr is None else gcr)
        if self.gcr:
            self.gcr_op={name:level.raw('mg.cu','gcr_'+name) for name in ('products','reduce','project','coeff','step','check')}
            self.restart=np.int32(int(os.getenv('TACTILE_GCR_RESTART','12')))
            if not 2<=self.restart<=16:raise ValueError('GCR restart must be 2..16')
            self.Z=cp.empty((self.restart,b.size),'f');self.W=cp.empty_like(self.Z)
            self.sums=cp.zeros((self.restart,128),'f');self.dots=cp.zeros(self.restart,'f');self.coeff=cp.zeros(2,'f')
            self.panel=level.raw('mg.cu','gcr_panel') if os.getenv('TACTILE_GCR_PANEL')=='1' else None
            self.resident_gcr=None
            if os.getenv('TACTILE_RESIDENT_GCR')=='1':
                if not hasattr(level,'cycle_header'):raise ValueError('resident GCR requires resident V-cycle')
                self.resident_gcr=level.raw('mg.cu','resident_gcr')
                self.search_vector=cp.empty_like(b);self.image_vector=cp.empty_like(b)
        for fn in (self.start,self.iterate):
            a=cp.cuda.MemoryPool();self.pool.append(a)
            with cp.cuda.using_allocator(a.malloc):
                stream.use();fn();stream.synchronize();stream.begin_capture();fn();self.leaves.append(stream.end_capture())
        self.gate=Conditional(core);stream.use();stream.begin_capture()
        self.gate.insert(stream,self.leaves[0]);h=self.gate.handle(stream);self.gate.predicate(h,self.live)
        with self.gate.body(h,stream,True):
            self.gate.insert(self.gate.child,self.leaves[1]);self.gate.predicate(h,self.live)
        self.graph=stream.end_capture();stream.use()
    def start(self):
        if self.level.fused:
            n=self.b.size;self.kernels['start'](((n+127)//128,),(128,),(np.int32(n),self.b,self.x,self.r,self.shadow,self.p,self.v))
            self.norm[:]=cp.linalg.norm(self.r)
            self.kernels['scalar0']((1,),(1,),(self.norm,self.rho,self.alpha,self.omega,self.it,self.live))
            return
        self.x.fill(0);self.r[:]=self.b;self.shadow[:]=self.r;self.p.fill(0);self.v.fill(0)
        self.rho.fill(1);self.alpha.fill(1);self.omega.fill(1);self.norm[:]=cp.linalg.norm(self.r)
        self.it.fill(0);self.live[:]=(self.norm>0)&cp.isfinite(self.norm)
    def iterate_gcr(self):
        n=np.int32(self.b.size);grid=((self.b.size+127)//128,);op=self.gcr_op
        if self.resident_gcr:
            self.resident_gcr((min(112,max(8,(self.b.size+255)//256)),),(256,),(self.level.cycle_header,np.int32(len(self.level.cycle_header)),self.restart,np.int32(self.cap),self.level.bad,self.x,self.r,self.search_vector,self.image_vector,self.Z,self.W,self.sums,self.dots,self.norm,self.eta,self.it,self.live))
            return
        z=self.level.pre(self.r);w=self.level.mv(z)
        if self.panel:
            self.panel((min(112,max(8,(self.b.size+255)//256)),),(256,),(n,self.restart,np.int32(self.cap),self.x,self.r,z,w,self.Z,self.W,self.sums,self.dots,self.norm,self.eta,self.it,self.live))
            return
        def products(phase):
            op['products']((self.restart*128,),(128,),(n,w,self.r,self.W,self.it,np.int32(phase),self.sums,self.restart))
            op['reduce']((self.restart,),(128,),(self.sums,self.dots))
        for _ in range(2):
            products(0)
            op['project'](grid,(128,),(n,z,w,self.Z,self.W,self.dots,self.it,self.restart))
        products(1)
        op['coeff']((1,),(1,),(self.dots,self.coeff,self.valid))
        op['step'](grid,(128,),(n,self.x,self.r,z,w,self.coeff,self.it,self.Z,self.W,self.restart))
        products(2)
        op['check']((1,),(1,),(self.dots,self.eta,self.norm,self.valid,np.int32(self.cap),self.it,self.live))
    def split_iteration(self, capture):
        if self.gcr or not self.level.fused:
            raise ValueError('split iteration requires fused BiCGStab')
        n=np.int32(self.b.size);grid=((int(n)+127)//128,);op=self.kernels
        gate=self.level.raw('mg.cu','bicg_half_gate')
        rho=cp.zeros(1,'f');residual=cp.empty_like(self.r);second=cp.zeros(1,'i')
        def first():
            rho[:]=cp.dot(self.shadow,self.r)
            op['step1'](grid,(128,),(n,rho,self.rho,self.alpha,self.omega,self.r,self.v,self.p))
            z=self.level.pre(self.p);self.v[:]=self.level.mv(z)
            dv=cp.dot(self.shadow,self.v)
            op['scalar1']((1,),(1,),(rho,self.rho,dv,self.omega,self.alpha,self.valid))
            op['step2'](grid,(128,),(n,self.r,self.v,z,self.alpha,residual,self.x))
            self.r[:]=residual
            snorm=cp.linalg.norm(residual)
            gate((1,),(1,),(snorm,self.eta,self.norm,self.valid,self.it,self.live,second))
        def finish():
            q=self.level.pre(residual);t=self.level.mv(q)
            op['products']((128,),(128,),(n,t,residual,self.partial))
            op['scalar2']((1,),(32,),(np.int32(128),self.partial,self.eta,self.norm,self.valid,self.omega))
            op['update'](grid,(128,),(n,residual,t,q,self.omega,self.r,self.x))
            rr=cp.linalg.norm(self.r)
            op['stop']((1,),(1,),(rho,self.rho,rr,self.eta,self.norm,self.valid,np.int32(self.cap),self.it,self.live))
        head,hpool=capture(first);tail,tpool=capture(finish)
        self.split_storage=(rho,residual,second,head,tail,hpool,tpool)
        return head,tail,second

    def iterate(self):
        if self.gcr:
            self.iterate_gcr()
            return
        if self.level.fused:
            n=np.int32(self.b.size);grid=((int(n)+127)//128,);op=self.kernels
            rho=cp.dot(self.shadow,self.r)
            op['step1'](grid,(128,),(n,rho,self.rho,self.alpha,self.omega,self.r,self.v,self.p))
            z=self.level.pre(self.p);self.v[:]=self.level.mv(z)
            dv=cp.dot(self.shadow,self.v)
            op['scalar1']((1,),(1,),(rho,self.rho,dv,self.omega,self.alpha,self.valid))
            s=cp.empty_like(self.r);op['step2'](grid,(128,),(n,self.r,self.v,z,self.alpha,s,self.x))
            q=self.level.pre(s);t=self.level.mv(q)
            op['products']((128,),(128,),(n,t,s,self.partial))
            op['scalar2']((1,),(32,),(np.int32(128),self.partial,self.eta,self.norm,self.valid,self.omega))
            op['update'](grid,(128,),(n,s,t,q,self.omega,self.r,self.x))
            rr=cp.linalg.norm(self.r)
            op['stop']((1,),(1,),(rho,self.rho,rr,self.eta,self.norm,self.valid,np.int32(self.cap),self.it,self.live))
            return
        rho=cp.dot(self.shadow,self.r)
        ok=cp.isfinite(rho)&(cp.abs(rho)>1.e-30)&(cp.abs(self.rho)>1.e-30)&(cp.abs(self.omega)>1.e-30)
        self.p[:]=self.r+cp.where(ok,rho/cp.where(ok,self.rho,1)*self.alpha/cp.where(ok,self.omega,1),0)*(self.p-self.omega*self.v)
        z=self.level.pre(self.p);self.v[:]=self.level.mv(z)
        dv=cp.dot(self.shadow,self.v);ok&=(cp.abs(dv)>1.e-30)&cp.isfinite(dv)
        self.alpha[:]=cp.where(ok,rho/cp.where(ok,dv,1),0)
        s=self.r-self.alpha*self.v;self.x+=self.alpha*z
        q=self.level.pre(s);t=self.level.mv(q);tt=cp.dot(t,t)
        early=cp.linalg.norm(s)<=self.tol*self.norm
        ok&=early|((tt>1.e-30)&cp.isfinite(tt));self.omega[:]=cp.where(ok&~early,cp.dot(t,s)/cp.where(tt>1.e-30,tt,1),0)
        self.r[:]=s-self.omega*t;self.x+=self.omega*q;self.rho[:]=rho
        rr=cp.linalg.norm(self.r);self.it+=1
        self.live[:]=ok&cp.isfinite(rr)&(rr>self.tol*self.norm)&(self.it<self.cap)


class BoundedPCG(BoundedBiCG):
    """One symmetric V-cycle per direction, with positive-curvature checks."""
    def __init__(self, level, *args, **kwargs):
        self.direction_kernel = level.raw("mg.cu", "pcg_direction")
        self.update_kernel = level.raw("mg.cu", "pcg_update")
        kwargs["gcr"]=False
        super().__init__(level, *args, **kwargs)

    def start(self):
        self.x.fill(0)
        self.r[:] = self.b
        self.p.fill(0)
        self.it.fill(0)
        self.rho.fill(1)
        self.norm[:] = cp.linalg.norm(self.r)
        self.live[:] = cp.isfinite(self.norm) & (self.norm > 0)

    def iterate(self):
        z = self.level.pre(self.r)
        rho = cp.dot(self.r, z)
        valid = cp.isfinite(rho) & (rho > 0) & (self.rho > 0)
        n = np.int32(self.b.size)
        grid = ((int(n) + 127) // 128,)
        self.direction_kernel(grid, (128,), (n, rho, self.rho, self.it, z, self.p))
        image = self.level.mv(self.p)
        curvature = cp.dot(image, self.p)
        valid &= cp.isfinite(curvature) & (curvature > 0)
        self.update_kernel(grid, (128,), (n, rho, curvature, self.p, image, self.x, self.r))
        self.it += 1
        self.rho[:] = cp.where(valid, rho, cp.float32(1))
        norm = cp.linalg.norm(self.r)
        self.live[:] = valid & cp.isfinite(norm) & (norm > self.tol * self.norm) & (self.it < self.cap)
