"""Offline numerical-Jv Newton rescue of the unchanged FP64 physical residual.
FP32 sparse LU is only a preconditioner. Never used in production timing.
"""
import ctypes as ct,time
import numpy as np
import cupy as cp
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import splu,LinearOperator,gmres
def refine(lib,data,pad,seconds=120):
 deadline=time.monotonic()+seconds;free=np.flatnonzero(~pad.fixed);n=3*len(free)
 lib.inspect_plane_linearization.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int]
 rr=cp.empty(n,'d');rows=[]
 def ev(full,matrix=False):
  if time.monotonic()>deadline:raise TimeoutError('offline FD Newton budget')
  with pad.stream:
   pad.q.set(np.ascontiguousarray(full))
   rc=lib.inspect_plane_linearization(data._address,0,rr.data.ptr,n,3 if matrix else 2)
   if rc:raise RuntimeError(('FP64 residual',rc))
   out=rr.get().copy();J=float(pad.elastic_outputs[2].min().get())
  return out,J
 base=pad.q.get()
 for it in range(12):
  r,J=ev(base,True);norm=np.linalg.norm(r);mx=np.linalg.norm(r.reshape(-1,3),axis=1).max()
  row=dict(iteration=it,max_N=float(mx),L2_N=float(norm),min_J=J);rows.append(row)
  if mx<=5e-5 and norm<=.008:return rows
  K=bsr_matrix((pad.block_matrix.get(),pad.z['cols'],pad.z['ip']),shape=(n,n)).tocsc()
  lu=splu(K.astype('f'))
  def pre(v):return lu.solve(v.astype('f')).astype('d')
  pose=pad.pose.get();X=pad.X;top=np.unique(pad.faces)
  gap=np.min((X[top]+base[top]-pose[9:])@pose[6:9])
  def jv(v):
   mag=np.max(abs(v))
   if mag==0:return v.copy()
   h=min(2e-6,max(1e-8,.005*gap))/mag
   plus=base.copy();minus=base.copy();plus[free]+=h*v.reshape(-1,3);minus[free]-=h*v.reshape(-1,3)
   rp,_=ev(plus);rm,_=ev(minus)
   return (rp-rm)/(2*h)
  histories=[]
  du,info=gmres(LinearOperator((n,n),matvec=jv,dtype='d'),-r,M=LinearOperator((n,n),matvec=pre,dtype='d'),rtol=1e-5,atol=1e-10,restart=12,maxiter=5,callback=lambda v:histories.append(float(v)),callback_type='pr_norm')
  row.update(linear_info=info,krylov=histories,du_inf_mm=float(np.max(abs(du))))
  a=min(1.,.1/max(np.max(abs(du)),1e-30));accepted=False
  for bt in range(24):
   q=base.copy();q[free]+=a*du.reshape(-1,3)
   # Linear plane gaps are an exact feasibility test; tet J is reassembled.
   if np.min((X[top]+q[top]-pose[9:])@pose[6:9])>0:
    tr,tJ=ev(q)
    if tJ>0 and np.linalg.norm(tr)<(1-1e-4*a)*norm:
     base=q;accepted=True;break
   a*=.5
  row.update(alpha=a,backtracks=bt)
  if not accepted:raise RuntimeError(('offline FD line search',rows))
 raise RuntimeError(('offline FD iteration cap',rows))
