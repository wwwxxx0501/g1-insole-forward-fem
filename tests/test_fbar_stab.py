"""Directional derivatives, GPU corner residuals, and exact patch cross blocks."""
from pathlib import Path
import numpy as np
import cupy as cp
from independent import stab_response

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT/'cpp/unified/cpp/runtime/fbar_stab.cuh'


def test_stab_derivatives():
    rng = np.random.default_rng(31)
    F = np.eye(3) + rng.normal(size=(12,3,3))*.15
    V, lam = rng.uniform(.1,2,(2,12))
    def run(x, d=None):
        return stab_response(x,V,lam,.25,d)
    eps = 2.e-6
    errors = []
    for d in [rng.normal(size=F.shape), F*(np.arange(12)==0)[:,None,None]]:
        E,P,K = run(F,d)
        ep,sp = run(F+eps*d)
        em,sm = run(F-eps*d)
        analytic = np.sum(P*d*V[:,None,None])
        errors.extend([abs((ep-em)/(2*eps)/analytic-1),
                       np.linalg.norm((sp-sm)/(2*eps)-K)/np.linalg.norm(K)])
    print('FD relative errors',errors)
    assert max(errors)<1e-7 and np.linalg.norm(K[1:6])>0
    for x in (np.eye(3),np.diag([.75,.75,.75])):
        E,P = run(np.tile(x,(12,1,1)))
        assert E==0 and not np.any(P)


def test_gpu_variance():
    rng = np.random.default_rng(42)
    X = np.array(list(np.ndindex(2,2,2)),float)
    T = np.array([[0,4,6,7],[0,4,5,7],[0,1,5,7],
                  [0,2,6,7],[0,2,3,7],[0,1,3,7]],'i')
    A = X[T[:,1:]]-X[T[:,:1]]
    g = np.linalg.inv(A).transpose(0,2,1)
    g = np.concatenate([-g.sum(1,keepdims=True),g],axis=1)
    V,lam = rng.uniform(.1,2,(2,6))
    names = ['volume_variance::add<false,double>','volume_variance::add<true,double>']
    mod = cp.RawModule(code=KERNEL.read_text(),options=('--std=c++17',),name_expressions=names)
    def gpu(u,alpha):
        args = tuple(map(cp.asarray,[np.arange(8,dtype='i'),T,g,V,lam,u]))+(np.float64(alpha),)
        r,e,K = cp.zeros((6,4,3)),cp.zeros(1),cp.zeros((8,8,3,3))
        for name in names:
            mod.get_function(name)((1,),(128,),args+(r,e,K,np.uint64(0)))
        return e.item(),r.get(),K.transpose(0,2,1,3).reshape(24,24).get()
    u = rng.normal(size=X.shape)*.07
    d = rng.normal(size=X.shape)
    grad = lambda u: np.einsum('tbi,tbj->tij',u[T],g)
    E,P,H = stab_response(np.eye(3)+grad(u),V,lam,.25,grad(d))
    corners = lambda p: np.einsum('t,tij,tbj->tbi',V,p,g)
    def assemble(c):
        v=np.zeros_like(u)
        np.add.at(v,T,c)
        return v
    e,r,K = gpu(u,.25)
    R = np.linalg.qr(rng.normal(size=(3,3)))[0]
    er,rr,_ = gpu((X+u)@R.T-X,.25)
    errors = [abs(e-E),abs(er-e),abs(r-corners(P)).max(),
              abs(assemble(r)-assemble(corners(P))).max(),abs(rr-r@R.T).max(),
              abs(K@d.ravel()-assemble(corners(H)).ravel()).max()]
    print('GPU energy, rotation, corner, assembly, covariance, tangent',errors)
    assert max(errors)<1e-9
    for v,alpha in [(-.25*X,.25),(u,0.)]:
        e,r,k = gpu(v,alpha)
        assert e==0 and not np.any(r)
        if not alpha:
            assert not np.any(k)
