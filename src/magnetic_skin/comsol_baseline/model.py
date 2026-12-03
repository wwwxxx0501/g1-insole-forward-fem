"""High-order quasistatic elasticity with frictionless analytic contact.

SI units. A quarter-domain is valid only for centered axisymmetric indenters;
normal displacement is zero on symmetry planes, all DOFs fixed at bottom.
The full displacement and gradient are reconstructed with reflection parity.
"""
from dataclasses import dataclass,asdict
import numpy as np
import ngsolve as ng
from ngsolve.meshes import MakeStructured3DMesh
from .profiling import Profile
from .contact import Indenter, indenters, obstacle_ngsolve

@dataclass(frozen=True)
class BaselineConfig:
    nx:int=8
    ns:int=4
    nf:int=2
    order:int=2
    head:str='sphere'
    contact_order:int=24
    bulk_order:int=6
    penalty:float=2e11
    residual_tol:float=1e-8
    threads:int=4
    width_m:float=.01
    domain:str="quarter"
    indenters:tuple[Indenter,...]=()

    def __post_init__(self):
        object.__setattr__(self, 'indenters', tuple(Indenter(**h) if isinstance(h, dict) else h for h in self.indenters))
        if self.domain not in ('quarter', 'full'):raise ValueError('domain must be full or quarter')
        if self.indenters and self.domain != 'full':raise ValueError('parameterized contact requires the full domain')
        if any(abs(h.x_m)>self.width_m/2 or abs(h.y_m)>self.width_m/2 for h in self.indenters):
            raise ValueError('indenter centers must lie within the film, including its boundary')
        if self.order not in (2,3):raise ValueError('Baseline supports Q2 or Q3')
        if self.bulk_order<2*self.order or self.contact_order<2:raise ValueError('Insufficient quadrature order')
        if self.penalty<=0 or self.residual_tol<=0 or self.threads<1:raise ValueError('Invalid solver parameter')
        if not np.isfinite(self.width_m) or self.width_m<=0:raise ValueError('Invalid lateral width')

class BaselineFEM:
    def __init__(self,c:BaselineConfig):
        if c.nx%2 or c.nx<2 or min(c.ns,c.nf)<1:raise ValueError('Even positive nx and positive layer counts required')
        if c.head not in ('sphere','paraboloid','ellipsoid'):raise ValueError(c.head)
        self.config=c;ng.SetNumThreads(c.threads)
        self.zlevels=np.r_[np.linspace(-.0035,0,c.ns+1),np.linspace(0,.0005,c.nf+1)[1:]]
        half=c.width_m/2
        self.symmetry_factor = 4 if c.domain == 'quarter' else 1
        count = c.nx//2 if c.domain == 'quarter' else c.nx
        lower = 0. if c.domain == 'quarter' else -half
        extent = half if c.domain == 'quarter' else c.width_m
        self.mesh=MakeStructured3DMesh(nx=count,ny=count,nz=c.ns+c.nf,mapping=lambda a,b,d:(lower+extent*a,lower+extent*b,float(np.interp(d,np.linspace(0,1,len(self.zlevels)),self.zlevels))),cuboid_mapping=True)
        # Determine boundaries geometrically, avoiding hardcoded library names.
        labels={}
        for name in self.mesh.GetBoundaries():
            area=ng.Integrate(ng.CF(1)*ng.ds(name),self.mesh)
            centroid=np.array([ng.Integrate(t*ng.ds(name),self.mesh)/area for t in [ng.x,ng.y,ng.z]])
            if c.domain == 'quarter' and abs(centroid[0])<1e-10:labels['symx']=name
            if c.domain == 'quarter' and abs(centroid[1])<1e-10:labels['symy']=name
            if abs(centroid[2]+.0035)<1e-10:labels['bottom']=name
            if abs(centroid[2]-.0005)<1e-10:labels['top']=name
        self.labels=labels
        self.space=ng.VectorH1(self.mesh,order=c.order,dirichlet=labels['bottom'],dirichletx=labels.get('symx',''),dirichlety=labels.get('symy',''))
        self.solution=ng.GridFunction(self.space,name='displacement')
        self.depth=ng.Parameter(0)
        u=self.space.TrialFunction();self.u=u
        F=ng.Id(3)+ng.Grad(u);J=ng.Det(F);I=ng.InnerProduct(F,F)
        E=ng.IfPos(ng.z,2e6,83000);mu=E/(2*1.49);lam=E*.49/(1.49*.02);mh=4*mu/3;lh=lam+5*mu/6
        W=.5*mh*(I-3-ng.log((I+1)/4))+.5*lh*(J-1)**2-.75*mh*(J-1)
        self.bulk_rule={ng.ET.HEX:ng.IntegrationRule(ng.ET.HEX,c.bulk_order)}
        self.contact_rule={ng.ET.QUAD:ng.IntegrationRule(ng.ET.QUAD,c.contact_order)}
        self.form=ng.BilinearForm(self.space,symmetric=True)
        self.form+=ng.Variation(W*ng.dx(intrules=self.bulk_rule))
        for head in indenters(c):
            gap,_=obstacle_ngsolve(u,self.depth,head);pen=ng.IfPos(gap,gap,0)
            self.form+=ng.Variation(.5*c.penalty*pen**2*ng.ds(labels['top'],intrules=self.contact_rule))
        self.free=np.array(self.space.FreeDofs(),bool)
        self.logs=[]
        self.profile=Profile()
    def gap(self,u):
        gaps=[obstacle_ngsolve(u,self.depth,h)[0] for h in indenters(self.config)]
        result=gaps[0]
        for gap in gaps[1:]:result=ng.IfPos(gap-result,gap,result)
        return result
    def evaluate(self,points):
        p=np.asarray(points,float)
        half=self.config.width_m/2
        if np.any(abs(p[:,:2])>half+1e-12):raise ValueError('evaluation outside full film extent')
        q=p.copy();sgn=np.ones((len(p),2))
        if self.config.domain=='quarter':
            sgn=np.where(p[:,:2]<0,-1.,1.);q[:,:2]=abs(q[:,:2])
        mip=self.mesh(q[:,0],q[:,1],q[:,2]);u=np.asarray(self.solution(mip)).copy();u[:,:2]*=sgn
        F=np.asarray((ng.Id(3)+ng.Grad(self.solution))(mip)).reshape(-1,3,3).copy()
        s=np.column_stack([sgn,np.ones(len(p))]);F*=s[:,:,None]*s[:,None,:]
        return u,F
    def newton(self,depth,maxit=60):
        self.profile.counts['newton_attempts']+=1
        self.depth.Set(depth);r=self.solution.vec.CreateVector();du=r.CreateVector();old=r.CreateVector()
        for it in range(maxit):
            with self.profile.measure('residual'):
                self.form.Apply(self.solution.vec,r)
            res=float(np.max(abs(r.FV().NumPy()[self.free])))
            if res<self.config.residual_tol:return dict(depth_m=depth,iterations=it,residual_max_N=res)
            self.profile.counts['newton_updates']+=1
            with self.profile.measure('tangent'):
                self.form.AssembleLinearization(self.solution.vec)
            with self.profile.measure('factorization'):
                inv=self.form.mat.Inverse(self.space.FreeDofs(),inverse='pardiso')
            with self.profile.measure('linear_solve'):
                du.data=inv*r
            descent=float(ng.InnerProduct(r,du));old.data=self.solution.vec
            with self.profile.measure('energy'):
                energy=self.form.Energy(old)
            if not np.isfinite(descent) or descent<=0:raise RuntimeError(f'Non-descent Newton direction at {depth}: {descent}')
            accepted=False
            for ls in range(22):
                self.profile.counts['line_search_trials']+=1
                alpha=.5**ls;self.solution.vec.data=old-alpha*du
                with self.profile.measure('energy'):
                    en=self.form.Energy(self.solution.vec)
                if np.isfinite(en) and en<=energy-1e-4*alpha*descent+1e-16:
                    accepted=True;break
            if not accepted:
                self.solution.vec.data=old;raise RuntimeError(f'Line search failed at {depth}')
        raise RuntimeError(f'Newton iteration limit at {depth}, residual {res}')
    def advance(self,previous,target,min_step=1e-7):
        old=self.solution.vec.FV().NumPy().copy()
        try:
            log=self.newton(target);self.logs.append(log);return
        except RuntimeError as exc:
            self.solution.vec.FV().NumPy()[:]=old
            self.depth.Set(previous)
            self.profile.counts['retries']+=1
            self.logs.append(dict(depth_m=target,retry=True,error=str(exc)))
            if abs(target-previous)<min_step:raise
            mid=(previous+target)/2
            self.advance(previous,mid,min_step);self.advance(mid,target,min_step)
    def diagnostic(self,order=None,include_energy=True):
        ir=self.contact_rule if order is None else {ng.ET.QUAD:ng.IntegrationRule(ng.ET.QUAD,order)}
        forces=[]
        for head in indenters(self.config):
            gap,dg=obstacle_ngsolve(self.solution,self.depth,head);pen=ng.IfPos(gap,gap,0)
            force=self.symmetry_factor*ng.Integrate(self.config.penalty*pen*dg/head.depth_scale*ng.ds(self.labels['top'],intrules=ir),self.mesh)
            forces.append(float(force))
        result=dict(force_N=sum(forces),per_head_force_N=forces)
        if include_energy:result['energy_J']=float(self.symmetry_factor*self.form.Energy(self.solution.vec))
        return result
