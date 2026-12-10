"""Certified minimum height under affinely interpolated deformation and SLERP pose."""
import numpy as np
from scipy.spatial.transform import Rotation
def plane_sweep(points,u0,u1,pose0,pose1):
    R0=pose0[:9].reshape(3,3);R1=pose1[:9].reshape(3,3)
    t0=-R0@pose0[9:];t1=-R1@pose1[9:]
    delta=Rotation.from_matrix(R1@R0.T).as_rotvec();angle=np.linalg.norm(delta)
    a=points+u0;v=u1-u0
    second=angle**2*np.maximum(np.linalg.norm(a,axis=1),np.linalg.norm(a+v,axis=1))+2*angle*np.linalg.norm(v,axis=1)
    for div in [1,2,4,8,16,32,64]:
        t=np.linspace(0,1,div+1);normal=(Rotation.from_rotvec(t[:,None]*delta).as_matrix()@R0)[:,2,:]
        height=normal@a.T+(normal@v.T)*t[:,None]+(t0[2]+t*(t1[2]-t0[2]))[:,None]
        lo=float(np.min(np.min(height,axis=0)-second/(8*div**2)))
        if lo>0:return lo,div
    return lo,div
