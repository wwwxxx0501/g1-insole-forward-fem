"""Independent sharp rectangular-box CPU traction for controlled interior-face A/B.
Extra analytic edge/corner reaction slots must be inactive in this fixture.
"""
import numpy as np
def tractions(pos,before,area,w,ix,pose,prior,anchor,half):
 R=pose[:9].reshape(3,3);x=(pos-pose[9:])@R.T
 gap=np.abs(x)-np.asarray(half);delta=np.sign(x)*np.maximum(gap,0.)
 distance=np.linalg.norm(delta,axis=2)
 n=delta/np.maximum(distance,1e-30)[:,:,None]
 d=np.where(distance>0,distance,gap.max(2))
 used=w[:,:,3]>0
 used[:,w.shape[1]-91:]=False
 if not (d[used]>0).all():raise ValueError('nonpositive independent sharp-box gap')
 # Only isolated planar faces are certified by this oracle. Sharp feature
 # reactions are covered by the separate mesh pair reference, not omitted here.
 active=used&(d<.005)
 if np.any((gap[active]>0).sum(1)!=1):raise ValueError('A/B reference requires planar interior contact')
 d=np.where(used,d,.005);normal=n@R
 xp=(before-prior[9:])@prior[:9].reshape(3,3).T
 slip=(x-xp+np.einsum('fqa,faj->fqj',w[:,:,:3],anchor[ix]))@R
 slip-=normal*(normal*slip).sum(2)[:,:,None]
 ell=np.linalg.norm(slip,axis=2);phi=np.where(ell<.05,2/.05-ell/.05**2,1/np.maximum(ell,.05))
 t=np.minimum(d/.005,1.);pressure=area[:,None]*w[:,:,3]*5*(2*(t-1)*np.log(t)+(t-1)**2/t)
 return pressure[:,:,None]*(normal-.3*phi[:,:,None]*slip)

