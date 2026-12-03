"""FEM-aligned volume quadrature for rapidly varying prescribed magnetization.

Unlike Cartesian midpoint mapping, no integration cell straddles a jump in F.
Duffy-transformed Gauss rules integrate each reference magnetic tetrahedron.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from .magnetics import MU0


def tetrahedron_rule(order):
    if not isinstance(order,int) or order<2:
        raise ValueError('quadrature order must be an integer >=2')
    x,w=leggauss(order);x=(x+1)/2;w=w/2
    a,b,c=np.meshgrid(x,x,x,indexing='ij')
    wa,wb,wc=np.meshgrid(w,w,w,indexing='ij')
    bary=np.stack((1-a,a*(1-b),a*b*(1-c),a*b*c),axis=-1).reshape(-1,4)
    weight=(6*wa*wb*wc*a*a*b).ravel()
    return bary,weight


class TetMagneticQuadrature:
    def __init__(self,mechanics,observers_m,remanence_t,order=4,periods_m=(.003,.005)):
        self.mechanics=mechanics;self.observers=np.asarray(observers_m)
        self.bary,weights=tetrahedron_rule(order)
        self.ids=np.flatnonzero(mechanics.element_material=='magnetic_film')
        if not len(self.ids):raise ValueError('explicit magnetic-film elements required')
        self.tets=mechanics.tetrahedra[self.ids]
        ref=np.einsum('qa,eai->eqi',self.bary,mechanics.reference_nodes[self.tets])
        phase=2*np.pi*ref[None,:,:,0]/np.asarray(periods_m)[:,None,None]
        volume=mechanics._volumes[self.ids,None]*weights
        scale=remanence_t/MU0*volume
        self.m0=np.stack((np.sin(phase)*scale,np.zeros_like(phase),np.cos(phase)*scale),axis=-1)
        self.baseline_t=self.fields(np.zeros_like(mechanics.reference_nodes))

    def fields(self,u):
        nodes=self.mechanics.reference_nodes+u
        positions=np.einsum('qa,eai->eqi',self.bary,nodes[self.tets]).reshape(-1,3)
        f=self.mechanics.deformation_gradients(nodes)[self.ids]
        moments=np.einsum('eij,pe qj->peqi',f,self.m0).reshape(len(self.m0),-1,3)
        result=np.zeros((len(self.m0),len(self.observers),3))
        for start in range(0,len(positions),2048):
            p=positions[start:start+2048];m=moments[:,start:start+2048]
            r=self.observers[:,None]-p
            r2=np.sum(r*r,axis=-1)
            if np.any(r2<1e-18):raise ValueError('Hall observer overlaps magnetic source')
            inv3=r2**-1.5;inv5=r2**-2.5
            dot=np.einsum('oqi,pqi->poq',r,m)
            result+=3*np.einsum('oqi,poq,oq->poi',r,dot,inv5)-np.einsum('pqi,oq->poi',m,inv3)
        return MU0/(4*np.pi)*result
