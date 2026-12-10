"""Independent float64 whole-domain chip readout using the Gauss-14 rule and polar SVD."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
def meshpath(grid):
    if Path(grid).is_file():return Path(grid)
    path=ROOT/f'profiles/g1/compact_{grid}.npz'
    if not path.exists():raise FileNotFoundError('Pass an explicit reference mesh path: '+str(grid))
    return path
def field(grid,u):
    with np.load(meshpath(grid)) as m:
        X=m['nodes'];idx=m['cells'][m['material']==1]
    if u is None:u=np.zeros_like(X)
    cfg=json.loads((ROOT/'configs/g1_insole_sensor_cal.json').read_text())
    a=np.asarray(cfg['source']);theta=np.deg2rad(cfg['angle_deg'])
    basis=np.array([[np.cos(theta),np.sin(theta),0],[0.,0.,1.],[-np.sin(theta),np.cos(theta),0.]])
    law=np.load(ROOT/'profiles/g1/chips.npy');chips=law[:,:3].copy();chips[:,2]=cfg['chip_z_mm']
    rot=Rotation.from_quat(law[:,[4,5,6,3]]).as_matrix()
    orient=(rot[:,:,[1,0,2]]*np.array([-1.,1.,1.])).transpose(0,2,1)
    rule=np.load(ROOT/'profiles/tetra14.npy')
    B=np.zeros((112,3))
    for begin in range(0,len(idx),512):
        tet=idx[begin:begin+512];v=X[tet];deformed=v+u[tet];dm=v[:,1:]-v[:,:1]
        F=np.linalg.solve(dm,deformed[:,1:]-deformed[:,:1]).transpose(0,2,1)
        if not np.all(np.linalg.det(F)>0):raise ValueError('invalid J in CPU field')
        U,_,V=np.linalg.svd(F);rot=U@V
        x=np.einsum('qa,eaj->eqj',rule[:,:4],v);y=np.einsum('qa,eaj->eqj',rule[:,:4],deformed)
        ph=x@basis[0]*(2*np.pi/cfg['period_mm'])
        m=(np.sin(ph)[:,:,None]*a[::2]+np.cos(ph)[:,:,None]*a[1::2])@basis
        M=np.einsum('eij,eqj->eqi',rot,m)*(np.linalg.det(dm)[:,None,None]*rule[None,:,4,None]/(24*np.pi))
        y=y.reshape(-1,3);M=M.reshape(-1,3)
        for i,chip in enumerate(chips):
            r=chip-y;ir2=1/np.einsum('ni,ni->n',r,r);ir3=ir2*np.sqrt(ir2)
            d=np.einsum('ni,ni->n',r,M)*ir2
            B[i]+=3*np.einsum('n,ni->i',d*ir3,r)-ir3@M
    return np.einsum('nij,nj->ni',orient,B)
if __name__=='__main__':
    grid=sys.argv[1]
    steps=sys.argv[2:] or ['rest']
    for item in steps:
        q=None if item=='rest' else np.load(D/'results'/item)['u']
        B=field(grid,q)
        name=grid+'_rest' if q is None else Path(item).stem
        np.save(D/'results'/('cpu_field_'+name+'.npy'),B)
