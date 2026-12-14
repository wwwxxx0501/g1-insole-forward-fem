"""Causal feedback from the paired FR3 Hall array and jaw encoders only."""
import numpy as np

def subtract(hall,jaw,grid,empty):
    # The two parallel sliders set relative film translation by their sum.
    x=float(np.mean(jaw))
    if not grid[0]<=x<=grid[-1]:raise ValueError('jaw encoder outside calibrated range')
    i=np.searchsorted(grid,x).clip(1,len(grid)-1)
    w=(x-grid[i-1])/(grid[i]-grid[i-1])
    return hall-((1-w)*empty[i-1]+w*empty[i])

class HallController:
    __slots__=('grid','empty','scales','weights','adaptive','target')
    def __init__(self,cal,adaptive):
        with np.load(cal,allow_pickle=False) as z:
            self.grid,self.empty,self.scales,self.weights=[z[k].copy() for k in ('grid','empty','scales','weights')]
        self.adaptive=adaptive;self.target=4.
    def step(self,*,Hall_uT,jaw_m):
        if type(Hall_uT) is not np.ndarray or Hall_uT.shape!=(18,3) or type(jaw_m) is not np.ndarray or jaw_m.shape!=(2,):
            raise ValueError('controller requires 18x3 Hall and two jaw encoders')
        if not np.isfinite(Hall_uT).all() or not np.isfinite(jaw_m).all():raise ValueError('nonfinite sensor')
        delta=subtract(Hall_uT,jaw_m,self.grid,self.empty)
        y=np.einsum('sf,sfk->sk',delta.reshape(2,27)/self.scales,self.weights)
        fn=np.maximum(0.,y[:,0]);ratio=np.maximum(0.,y[:,1])/(.3*np.maximum(1.,fn))
        if self.adaptive and np.min(fn)>1. and np.max(ratio)>.55:
            self.target=min(14.,self.target+.06)
        return fn, self.target, dict(Fn_hat_N=fn.tolist(),slip_ratio=ratio.tolist(),center_x_mm=y[:,2].tolist(),
                                     delta_B_uT=delta.tolist(),jaw_m=jaw_m.tolist())

