"""Open-boundary magnetostatics for mu_r=1, coupled to FE kinematics.

The volume Green-function solution is independent of an exterior air mesh.
It is not a magnetic FEM discretization; scalar_potential.py provides that
independent comparison. Source moments are integrated over reference volume.
"""
from dataclasses import dataclass
import numpy as np
from magnetic_skin.magnetics import dipole_field

@dataclass(frozen=True)
class MagneticParameters:
    magnetization_A_per_m:float=120335.
    period_m:float=.006
    phase_rad:float=-.235
    pattern:str='sinusoidal'
    transport:str='push_forward'

    def __post_init__(self):
        if not np.isfinite(self.period_m) or self.period_m <= 0:
            raise ValueError('magnetic period must be positive')

def hall_array_3x3(pitch_x_m=.006,pitch_y_m=.006,z_m=-.0035):
    """User's 3x3 layout: center-to-center pitch at least 6 mm on each axis."""
    if not np.all(np.isfinite([pitch_x_m,pitch_y_m,z_m])) or min(pitch_x_m,pitch_y_m)<.006:
        raise ValueError('Hall pitch must be at least 6 mm in both directions')
    return np.array([[x,y,z_m] for y in [-pitch_y_m,0,pitch_y_m] for x in [-pitch_x_m,0,pitch_x_m]])

def tensor_quadrature(xlevels,ylevels,zlevels,order):
    xi,wi=np.polynomial.legendre.leggauss(order)
    def line(levels):
        levels=np.asarray(levels);h=np.diff(levels)
        return (levels[:-1,None]+(xi+1)*h[:,None]/2).ravel(),(h[:,None]*wi/2).ravel()
    xp,wx=line(xlevels);yp,wy=line(ylevels);zp,wz=line(zlevels)
    z,y,x=np.meshgrid(zp,yp,xp,indexing='ij');zz,yy,xx=np.meshgrid(wz,wy,wx,indexing='ij')
    return np.column_stack([x.ravel(),y.ravel(),z.ravel()]),(xx*yy*zz).ravel()

def reference_magnetization(points,c=MagneticParameters()):
    if c.pattern=='uniform':return np.tile([0,0,c.magnetization_A_per_m],(len(points),1))
    if c.pattern!='sinusoidal':raise ValueError(c.pattern)
    phase=2*np.pi*points[:,0]/c.period_m+c.phase_rad
    return c.magnetization_A_per_m*np.column_stack([np.sin(phase),np.zeros(len(points)),np.cos(phase)])

def transport_moments(F,m0,law):
    if law=='push_forward':T=F
    elif law=='rotate_only':
        u,_,v=np.linalg.svd(F);T=u@v
        if np.any(np.linalg.det(T)<0):raise ValueError('Improper rotation or inverted deformation')
    else:raise ValueError(law)
    return np.einsum('nij,nj->ni',T,m0)

def field_blocked(positions,moments,observers,block=8192):
    out=np.zeros((len(observers),3))
    for start in range(0,len(positions),block):out+=dipole_field(positions[start:start+block],moments[start:start+block],observers)
    return out

class MagneticForward:
    def __init__(self,model,order=4,parameters=MagneticParameters(),observers=None):
        c=model.config;self.model=model;self.parameters=parameters
        self.observers=np.array([[x,y,-.0035] for y in [-.003,0,.003] for x in [-.003,0,.003]]) if observers is None else np.asarray(observers,float)
        half=c.width_m/2
        self.X,self.dv=tensor_quadrature(np.linspace(-half,half,c.nx+1),np.linspace(-half,half,c.nx+1),np.linspace(0,.0005,c.nf+1),order)
        self.m0=reference_magnetization(self.X,parameters)*self.dv[:,None]
        self.B0=field_blocked(self.X,self.m0,self.observers)
    def evaluate(self):
        u,F=self.model.evaluate(self.X)
        if np.min(np.linalg.det(F))<=0:raise RuntimeError('Inverted magnetic region')
        moments=transport_moments(F,self.m0,self.parameters.transport)
        return field_blocked(self.X+u,moments,self.observers)
