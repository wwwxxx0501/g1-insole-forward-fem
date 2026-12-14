"""Time in ms, commanded jaw midpoint displacement in world mm."""
import numpy as np

def validate(points, duration):
    a=np.asarray(points,dtype=float)
    if a.ndim!=2 or a.shape[1]!=4 or not 2<=len(a)<=64 or not np.isfinite(a).all():
        raise ValueError('Use 2 to 64 finite [ms,x,y,z] waypoints')
    if np.any(a[0,1:]!=0) or a[0,0]<100 or a[-1,0]>duration or np.any(np.diff(a[:,0])<10):
        raise ValueError('Start at zero after >=100 ms. Use increasing times within the run (>=10 ms apart).')
    if np.any(np.abs(a[:,1:])>100) or np.any(a[:,3]<0):
        raise ValueError('Stay within ±100 mm, Z >= 0')
    if np.max(np.linalg.norm(np.diff(a[:,1:],axis=0),axis=1)/np.diff(a[:,0]))>.35:
        raise ValueError('Requested segment exceeds 350 mm/s. Increase its duration.')
    return a

def sample(a,t):
    j=np.searchsorted(a[:,0],t,side='right')
    if j==0:return a[0,1:]
    if j>=len(a):return a[-1,1:]
    f=(t-a[j-1,0])/(a[j,0]-a[j-1,0])
    return a[j-1,1:]+f*(a[j,1:]-a[j-1,1:])
