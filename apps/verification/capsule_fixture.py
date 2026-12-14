"""Archive capsule equilibrium, in a separate interpreter, no writes into source archives."""
import os,sys,time,hashlib,json
from pathlib import Path
import numpy as np
from direct_setup import DeviceLU as Setup
class DeviceLU(Setup):
    def factor(self,K):
        self.values[:]=K.ravel()[self.order]
        if not self.ready:
            self.phase(3,self.vec)
            self.ready=True
        self.phase(4,self.vec)
    def solve(self,b):
        self.vec[0][0][0]=b
        self.phase(1008,self.vec)
        return self.vec[1][0][0]

def rule(n):
    assert n==14
    return np.load('profiles/tetra14.npy')

def main():
    folder=Path(os.environ["D4_DIR"]).resolve()
    archive=Path(os.environ['A']).resolve()
    path=archive/'src/trajectory.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='2532ea1fdcd97a26353080e59667269680f0452eb5a7f470d97f4389e15a0114'
    code=path.read_text().split('def main():')[0].replace('from device_lu import DeviceLU','').replace('from opt_hall import rule','')
    code=code.replace('L2<=.01','L2<=.003').replace('norm2<=.01','norm2<=.003')
    os.environ.update(RUN_ID=str(folder),CONTACT_SUBDIV='12')
    ns=dict(__file__=str(path),DeviceLU=DeviceLU,rule=rule)
    exec(compile(code,str(path),'exec'),ns)
    import cupy as cp
    grid,regime,arm=sys.argv[1:]
    name={'14':'h1.4_z4f1','05':'band_full_h0.5_z8f2','0375':'band_full_h0.375_z8f2'}[grid]
    m=ns['Model'](name,'capsule')
    cal=json.loads(Path('configs/calibrated_shared_material.json').read_text())
    s=json.loads(Path('profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
    sc={'1':1.,'2':s,'3':s}.get(arm)
    if sc is None:sc=float(arm)
    dt={'qs':1.,'dyn':.001}[regime]
    nu=cp.where(m.mat,cal['film_nu'],cal['bulk_nu'])
    m.mu[:]=sc*cp.where(m.mat,cal['film_E_MPa'],cal['bulk_E_MPa'])/(2*(1+nu))
    m.lam[:]=m.mu*2*nu/(1-2*nu)
    m.fmu[:]=m.mu
    m.flam[:]=m.lam
    m.eta=(sc if arm=='3' else 1.)*cal['bulk_E_MPa']/(2*(1+cal['bulk_nu']))*.1/(2*np.pi*140)/dt
    zero=m.hall(m.q)
    rows=[]
    dst=folder/f'{grid}_{regime}_{arm}'
    top=m.X[:,2]==7.4
    film=m.X[:,2]>=7
    from scipy.interpolate import RegularGridInterpolator
    xy=np.unique(m.X[top,0])
    sample=np.stack(np.meshgrid(*[np.linspace(-10,10,21)]*2),-1).reshape(-1,2)
    for k in range(1,(30 if regime=='dyn' and arm in ('1','2','3') else 15)+1):
        tic=time.monotonic()
        ok,trace,cause=m.solve(k)
        print(dst.name,k,ok,cause,len(trace),round(time.monotonic()-tic,3),flush=True)
        if not ok:
            dst.with_suffix('.failure').write_text(json.dumps(trace))
            raise RuntimeError(cause)
        rr=m.physics(m.q)
        f=m.field.sum(0).get()
        moment=cp.cross(m.at,m.field).sum(0).get()
        B=m.hall(m.q)-zero
        u=m.q.get()
        disp=RegularGridInterpolator((xy,xy),u[top].reshape(len(xy),len(xy),3))(sample)
        row=dict(frame=k,dt_s=dt,sc=sc,eta_dt=m.eta,pose=m.pose.get().tolist(),force_N=f.tolist(),moment_Nmm=moment.tolist(),hall_uT=B.tolist(),
                 film_mm=disp.tolist(),film_peak_mm=float(np.linalg.norm(u[film],axis=1).max()),max_N=float(cp.linalg.norm(rr,axis=1).max()),
                 L2_N=float(cp.linalg.norm(rr)),min_J=float(m.J.min()),min_d_mm=m.bounds(m.q,m.q),wall_ms=1000*(time.monotonic()-tic),iterations=len(trace))
        assert row['max_N']<=1e-4 and row['L2_N']<=.003 and row['min_J']>0 and row['min_d_mm']>0
        rows.append(row)
        np.savez_compressed(str(dst)+f'_{k}.npz',u=u,previous=m.prev.get(),pose=m.pose.get())
        Path(str(dst)+'.json').write_text(json.dumps(rows,allow_nan=False))

if __name__ == "__main__":
    main()
