"""Offline colored finite-difference Jacobian; exact residual, FP32 LU corrections.
No change to material/contact/history. Every accepted straight path checks tet
determinant extrema and fixed-plane gap endpoints. Not a timed online solver.
"""
import ctypes as ct,time
import numpy as np
import cupy as cp
from scipy.sparse import csr_matrix,bsr_matrix,diags
from scipy.sparse.linalg import splu
def refine(lib,data,pad,seconds=135):
 deadline=time.monotonic()+seconds;free=np.flatnonzero(~pad.fixed);nf=len(free);n=3*nf
 lib.inspect_plane_linearization.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int]
 rr=cp.empty(n,'d');ip=pad.z['ip'];col=pad.z['cols'];br=np.repeat(np.arange(nf),np.diff(ip))
 S=csr_matrix((np.ones(len(col),'i'),col,ip),shape=(nf,nf));conflict=(S.T@S).tocsr();colors=np.full(nf,-1,'i')
 for i in np.argsort(-np.diff(conflict.indptr),kind='stable'):
  used=set(colors[conflict.indices[conflict.indptr[i]:conflict.indptr[i+1]]]);c=0
  while c in used:c+=1
  colors[i]=c
 groups=[np.flatnonzero(colors==c) for c in range(int(colors.max())+1)]
 slots=[np.flatnonzero(colors[col]==c) for c in range(len(groups))]
 pose=pad.pose.get();top=np.unique(pad.faces);X=pad.X;T=pad.T
 dm=X[T[:,1:]]-X[T[:,:1]];G=np.linalg.inv(dm).transpose(0,2,1);G=np.concatenate([-G.sum(1)[:,None],G],axis=1)
 def ev(full):
  if time.monotonic()>deadline:raise TimeoutError('offline colored Newton budget')
  with pad.stream:
   pad.q.set(np.ascontiguousarray(full));rc=lib.inspect_plane_linearization(data._address,0,rr.data.ptr,n,2)
   if rc:raise RuntimeError(('FP64 residual',rc))
   return rr.get().copy(),float(pad.elastic_outputs[2].min().get())
 def sweep(base,q):
  F=np.eye(3)+np.einsum('tai,taj->tij',base[T],G);H=np.einsum('tai,taj->tij',(q-base)[T],G)
  def co(A):return np.stack([np.cross(A[:,1],A[:,2]),np.cross(A[:,2],A[:,0]),np.cross(A[:,0],A[:,1])],axis=1)
  c0=np.linalg.det(F);c1=np.einsum('eij,eij->e',co(F),H);c2=np.einsum('eij,eij->e',co(H),F);c3=np.linalg.det(H)
  bound=np.minimum(c0,c0+c1+c2+c3)
  disc=np.maximum(0.,4*c2*c2-12*c3*c1)
  for sign in [-1,1]:
   t=np.where(abs(c3)>1e-25,(-2*c2+sign*np.sqrt(disc))/np.where(abs(c3)>1e-25,6*c3,1.),-c1/np.where(abs(c2)>1e-25,2*c2,1.))
   active=(t>0)&(t<1);v=((c3*t+c2)*t+c1)*t+c0;bound=np.minimum(bound,np.where(active,v,np.inf))
  gap=np.min((X[top]+q[top]-pose[9:])@pose[6:9])
  return float(bound.min()),float(gap)
 base=pad.q.get();rows=[]
 for it in range(16):
  r,J=ev(base);mx=float(np.linalg.norm(r.reshape(-1,3),axis=1).max());norm=float(np.linalg.norm(r));row=dict(it=it,max_N=mx,L2_N=norm,min_J=J,colors=len(groups));rows.append(row)
  if mx<=5e-5 and norm<=.008:return rows
  gap=float(np.min((X[top]+base[top]-pose[9:])@pose[6:9]));h=min(2e-6,.002*gap)
  if not h>1e-11:raise RuntimeError(('FD step unresolved',h,gap))
  blocks=np.zeros((len(col),3,3),'f');tick=time.monotonic()
  for c,nodes in enumerate(groups):
   for axis in range(3):
    plus=base.copy();minus=base.copy();plus[free[nodes],axis]+=h;minus[free[nodes],axis]-=h
    rp,_=ev(plus);rm,_=ev(minus);diff=((rp-rm)/(2*h)).reshape(-1,3)
    blocks[slots[c],:,axis]=diff[br[slots[c]]]
  A=bsr_matrix((blocks,col,ip),shape=(n,n)).tocsc();D=np.maximum(abs(A.diagonal()),1e-5);row['jacobian_ms']=1000*(time.monotonic()-tick)
  accepted=False;tries=[]
  for ridge in [0.,1e-5,1e-4,1e-3,.01,.1,1.]:
   if time.monotonic()>deadline:raise TimeoutError(('offline colored Newton factor budget',rows))
   try:lu=splu((A+diags((ridge*D).astype('f'))).astype('f'))
   except RuntimeError:continue
   du=lu.solve(-r.astype('f')).astype('d')
   # FP64 residual with the same FP32 factors for bounded iterative refinement.
   for _ in range(2):du+=lu.solve((-r-(A@du+ridge*D*du)).astype('f')).astype('d')
   slope=float(r@(A@du))
   if not slope<0:tries.append(dict(ridge=ridge,slope=slope));continue
   a=min(1.,.05/max(np.max(abs(du)),1e-30))
   for bt in range(24):
    q=base.copy();q[free]+=a*du.reshape(-1,3)
    pathJ,d=sweep(base,q)
    if pathJ>0 and d>0:
     tr,tJ=ev(q)
     if tJ>0 and np.linalg.norm(tr)<(1-1e-4*a)*norm:
      base=q;accepted=True;break
    a*=.5
   tries.append(dict(ridge=ridge,alpha=a,bt=bt,du_inf_mm=float(np.max(abs(du))),sweep_J=pathJ))
   if accepted:break
  row['trials']=tries
  if not accepted:raise RuntimeError(('offline colored Newton no descent',rows))
 raise RuntimeError(('offline colored Newton iteration cap',rows))
