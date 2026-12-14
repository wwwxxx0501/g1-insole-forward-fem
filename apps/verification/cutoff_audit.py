"""Frozen u only. Lengths in mm, fields in uT. No mechanical reference."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation


RULE = np.load('profiles/tetra14.npy')
P1 = Path('runs/WAVE4_V2_P1_20261213')
W3 = Path('runs/WAVE3C_STABILITY_V040_20261212/ycb')
N = np.linalg.norm


def save(path, data):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x.item()
    path.write_text(json.dumps(data, default=encode, ensure_ascii=False, allow_nan=False))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cases(extra=False):
    config = json.loads(Path('configs/default_runtime.json').read_text())
    g,f = (Path(config[k]['mesh']) for k in ('g1','fr3'))
    for arm, start, frame in [('A',940,954), ('A',1530,1539), ('BC',940,954)]:
        grid = g if arm == 'A' else g.parent/'candidates'/(g.stem+'_diagfix.npz')
        yield f'flat_{arm}_{frame}',grid,P1/f'flat_{arm}_{start}/step_f{frame}.npz'
    for obj in ['011_banana','061_foam_brick'][:2 if extra else 1]:
        for frame in [499,1699]:
            yield f'{obj}_{frame}',f,W3/obj/'run'/f'smoke_1700_{obj}_f{frame}.npz'
    if extra:
        yield 'up_A_929',g,P1/'up_A/step_f929.npz'
    yield 'iso30',g,None


class Pad:
    def __init__(self, grid):
        self.grid = Path(grid)
        z = np.load(grid)
        self.fr = 'tet' in z
        if self.fr:
            self.X, t, mat = z['xyz_mm'], z['tet'], z['mat']
            c = json.loads(Path('configs/fr3_v11_sensor_cal.json').read_text())
            self.period, self.yaw = c['pitch_mm'],0.
            assert c['phase_deg'] == 0.
            self.amps = np.array([1,0,0,1,0,0])*c['Br_eff_T']
            self.chips = np.array([[i,j,c['chip_height_mm']] for j in (-6,0,6) for i in (-6,0,6)])
            self.axes = np.tile(np.eye(3),(len(self.chips),1,1))
        else:
            self.X, t, mat = z['nodes'],z['cells'],z['material']
            c = json.loads(Path('configs/g1_insole_sensor_cal.json').read_text())
            self.period, self.yaw = c['period_mm'],np.deg2rad(c['angle_deg'])
            self.amps = np.array(c['source'])
            law = np.load('profiles/g1/chips.npy')
            self.chips = law[:,:3].copy()
            self.chips[:,2] = c['chip_z_mm']
            self.axes = np.array(c['reported_axes_from_package']) @ (
                Rotation.from_quat(law[:,[4,5,6,3]]).as_matrix().transpose(0,2,1)*law[:,7:10,None])
        self.law = 'F' if self.fr else c['transport']
        self.ids = np.flatnonzero(mat==1)
        self.T = t[self.ids]
        self.v = self.X[self.T]
        d = self.v[:,1:]-self.v[:,:1]
        g = np.linalg.inv(d).transpose(0,2,1)
        self.grad = np.concatenate([-g.sum(1)[:,None,:],g],1)
        self.vol = np.linalg.det(d)/6
        assert self.vol.min()>0
        a,b = np.cos(self.yaw),np.sin(self.yaw)
        self.basis = np.array([[a,b,0],[0,0,1],[-b,a,0]])

    def states(self, path=None, stretch=None):
        if path is not None:
            data = np.load(path)
            self.u = data['u']
            if self.fr:
                self.pose = data['pose']
        else:
            if stretch is None:
                stretch = [1/np.sqrt(.7)]*2+[.7]
            self.u = np.array([self.X*(np.array(stretch)-1)]*(2 if self.fr else 1))
            if self.fr:
                # Symmetric prescribed fixture from the historical capsule audit.
                self.pose = np.array([np.r_[np.eye(3).ravel(),0,0,17.5],
                                      np.r_[np.diag([1,-1,-1]).ravel(),0,0,17.5]])
        self.F = np.eye(3)+self.u[:,self.T].transpose(0,1,3,2)@self.grad
        assert np.linalg.det(self.F).min()>0
        a,self.s,b = np.linalg.svd(self.F)
        self.R = a@b
        return self

    def sources(self, side, law=None, ids=slice(None), rule=RULE):
        v = self.v[ids]
        x = rule[:,:4]@v
        y = rule[:,:4]@(v+self.u[side,self.T[ids]])
        phase = (x@self.basis[0])*(2*np.pi/self.period)
        b = (np.sin(phase)[...,None]*self.amps[::2]+np.cos(phase)[...,None]*self.amps[1::2])@self.basis
        m = b*(self.vol[ids,None,None]*rule[None,:,4,None]*(1e6/(4*np.pi)))
        transform = getattr(self,law or self.law)[side,ids]
        return tuple(a.reshape(-1,3) for a in (x,y,m,m@transform.transpose(0,2,1)))

    def view(self, side, law=None):
        own = self.sources(side,law)
        if not self.fr:
            return own
        p,q = self.pose[side],self.pose[1-side]
        rot = p[:9].reshape(3,3).T@q[:9].reshape(3,3)
        tr = p[9:]-rot@q[9:]
        return tuple(np.vstack([a,b@rot.T+(tr if j<2 else 0.)])
                     for j,(a,b) in enumerate(zip(own,self.sources(1-side,law))))

    def orient(self, B):
        return np.einsum('ijk,ik->ij',self.axes,B)


def score(a,b,peak=0.):
    d = a-b
    err,amp = N(d,axis=1),N(b,axis=1)
    floor = .1*max(amp.max(),peak)
    strong = (amp>=floor)&(amp>0)
    raw = np.divide(100*err,amp,out=np.full_like(err,np.nan),where=amp>0)
    protected = np.maximum(amp,floor)
    den = max(N(b),floor)
    return dict(rel_L2_pct=100*N(d)/den if den else None,
                raw_L2_pct=100*N(d)/N(b) if N(b) else None,
                chip_floor_L2_pct=100*N(d)/N(protected) if N(protected) else None,
                floor_uT=floor,strong_n=strong.sum(),
                strong_p95_pct=np.percentile(raw[strong],95) if strong.any() else None,
                strong_max_pct=raw[strong].max() if strong.any() else None,
                worst_chip_abs=err.argmax(),worst_chip_strong=np.where(strong,raw,-1).argmax() if strong.any() else None,
                max_abs_uT=err.max(),max_axis_uT=abs(d).max(),bias_uT=d.mean(0),
                axes_uT=d,chip_pct=[v if np.isfinite(v) else None for v in raw],
                protected_chip_pct=[100*v/w if w else None for v,w in zip(err,protected)])


def field(r,m,d2):
    inv = 1/np.sqrt(d2)
    dot = np.einsum('ij,ij->i',m,r)
    return (inv**3)[:,None]*((3*dot/d2)[:,None]*r-m)


def sq(x):
    return np.einsum('ij,ij->i',x,x)


def read(p, src, cutoff=False, chips=None):
    x,y,m,w = src
    if chips is None:
        chips = np.arange(len(p.chips))
    results = []
    nearest = np.inf
    entered = left = 0
    for chip in p.chips[chips]:
        r0,r = chip-x,chip-y
        a,b = sq(r0),sq(r)
        nearest = min(nearest,b.min())
        rest = field(r0,m,a)
        delta = field(r,w,b)-rest
        row = [delta.sum(0),rest.sum(0)]
        if cutoff:
            ref,cur = a<=1600,b<=1600
            entered += np.sum(~ref&cur)
            left += np.sum(ref&~cur)
            row.extend([delta[ref].sum(0),delta[cur].sum(0)])
        results.append(row)
    values = np.einsum('cij,ckj->kci',p.axes[chips],results)
    return values,np.sqrt(nearest),entered,left


def candidate(p,src,mode):
    # Triangle inequality. A single bound on displacement suffices for every chip.
    t = perf_counter()
    x,y,m,w = src
    radius = 40+np.sqrt(sq(y-x).max()) if mode!='reference' else 40.
    tests = used = 0
    out = []
    for c in p.chips:
        ids = np.flatnonzero(sq(c-x)<=(radius+1e-10)**2)
        tests += len(ids)
        if mode!='reference':
            ids = ids[sq(c-y[ids])<=1600]
        used += len(ids)
        r0,r = c-x[ids],c-y[ids]
        d = field(r,w[ids],sq(r))-field(r0,m[ids],sq(r0))
        if mode=='smooth':
            u = np.clip((40-N(r,axis=1))/8,0,1)
            d *= (u*u*(3-2*u))[:,None]
        out.append(d.sum(0))
    return p.orient(out),dict(radius_mm=radius,prefilter_pairs=tests,used=used,wall_ms=1e3*(perf_counter()-t))


def main(folder):
    rows = {}
    for label,grid,path in cases():
        p = Pad(grid).states(path)
        for i in range(len(p.u)):
            src = p.view(i)
            t = perf_counter()
            (full,rest,ref,cur),near,entered,left = read(p,src,True)
            wall = 1e3*(perf_counter()-t)
            key = f'{label}/{i}'
            row = rows[key] = dict(mesh=str(grid),mesh_sha256=sha(grid),snapshot=str(path),sha256=sha(path) if path else None,
                cutoff_definition='full' if p.fr else 'reference',polar_rotation=p.law,min_r_mm=near,
                entered=entered,left=left,full=full,reference=ref,current=cur,
                current_full=score(cur,full),reference_current=score(ref,cur),reference_full=score(ref,full))
            print(key,near,entered,*[row[k]['rel_L2_pct'] for k in ('current_full','reference_current','reference_full')],flush=True)
            if not p.fr:
                # If motion exceeds the entire taper width, use a direct full
                # reduction. This dispatch heuristic is not an error certificate.
                for mode in ('reference','current','smooth'):
                    v,stats = candidate(p,src,mode)
                    if mode!='smooth':
                        np.testing.assert_allclose(v,ref if mode=='reference' else cur,atol=1e-9,rtol=0)
                    row['trial_'+mode] = dict(**stats,error=score(v,full),vs_current=score(v,cur))
                motion = row['trial_current']['radius_mm']-40
                if motion>8:
                    t = perf_counter()
                    alt = read(p,src)[0][0]
                    row['dispatch'] = dict(mode='full',error=score(alt,full),wall_ms=1e3*(perf_counter()-t))
                else:
                    row['dispatch'] = dict(mode='smooth',error=score(v,full),wall_ms=stats['wall_ms'])
                row['max_displacement_mm'] = motion
            row['joint_scan_ms'] = wall
            save(folder/'cutoff_audit.json',dict(rows=rows,physical_accuracy='未定',
                units='uT, mm, percent. Common mask on each source delta. 0-based side/chip.',
                strong='>=10% peak and >0 uT (numerical only)',smooth='current smoothstep 32..40 mm'))
if __name__=='__main__':
    main(Path(sys.argv[1]))
