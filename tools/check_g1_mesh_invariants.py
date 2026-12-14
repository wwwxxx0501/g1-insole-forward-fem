"""G1 preflight. The reference contour is the perimeter of the production top."""
import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'apps/verification'))
from j_audit import outline, volumes, ratios, quality, sha


def directed(src, dst):
    """Continuous polyline Hausdorff by capsule coverage, to 1e-10 mm.
    For each source segment find the radius covering its entire parameter interval.
    A target segment's capsule is a rectangle and two disks.
    """
    if np.array_equal(src, dst):
        return 0.
    a, b = dst.transpose(1, 0, 2)
    v = b-a
    length = np.linalg.norm(v, axis=1)
    unit = v/length[:, None]
    normal = unit[:, ::-1]*[-1, 1]
    result = 0.
    for p, q in src:
        d = q-p
        size = np.linalg.norm(d)
        e = d/size
        upper = np.linalg.norm(a-p, axis=1).min()+size
        k = (np.linalg.norm((a+b-p-q)/2, axis=1) <= upper+(length+size)/2+1e-9)
        ends = np.vstack([a[k], b[k]])-p
        center = ends@e
        perp = ends@np.array([-e[1], e[0]])
        axes = np.stack([unit[k], normal[k]])
        origin = ((p-a[k])*axes).sum(2)
        slope = axes@e
        def covers(r):
            valid = abs(perp) <= r
            delta = np.sqrt(np.maximum(0, r*r-perp[valid]**2))
            lo = np.array([np.zeros(k.sum()), np.full(k.sum(), -r)])
            hi = np.array([length[k], np.full(k.sum(), r)])
            parallel = abs(slope) < 1e-15
            ok = (~parallel | ((lo <= origin) & (origin <= hi))).all(0)
            l, h = [(z-origin)/np.where(parallel, 1., slope) for z in (lo, hi)]
            left = np.where(parallel, -np.inf, np.minimum(l,h)).max(0)
            right = np.where(parallel, np.inf, np.maximum(l,h)).min(0)
            ok &= left <= right
            start = np.r_[center[valid]-delta, left[ok]]
            end = np.r_[center[valid]+delta, right[ok]]
            order = np.argsort(start)
            reach = 0.
            for i in order:
                if start[i] > reach+1e-12:
                    break
                reach = max(reach, end[i])
            return reach >= size-1e-12
        if covers(result):
            continue
        while upper-result > 1e-10:
            mid = (upper+result)/2
            if covers(mid):
                upper = mid
            else:
                result = mid
        result = max(result, upper)
    return result


def inspect(path, ref):
    with np.load(path) as m, np.load(ref) as base:
        x,t,f = m['nodes'],m['cells'],m['fixed']
        line, target = outline(x,m['top']), outline(base['nodes'],base['top'])
    fixed = np.zeros(len(x), bool)
    fixed[f] = True
    mask = fixed[t]
    count = mask.sum(1)
    z = x[t, 2]
    high = (mask & (z == 1)).any(1)
    cross = high & (mask & (z == 0)).any(1)
    # A split ramp can have no direct 0-to-1 edges while still being inclined.
    mixed = (count >= 2) & (np.where(mask,z,-np.inf).max(1) > np.where(mask,z,np.inf).min(1))
    faces = np.sort(np.vstack([np.delete(t,i,1) for i in range(4)]),1)
    faces, incidence = np.unique(faces, axis=0, return_counts=True)
    skin = faces[(incidence == 1) & fixed[faces].all(1)]
    v1,v2 = (x[skin[:,i]]-x[skin[:,0]] for i in (1,2))
    normal = np.cross(v1,v2)
    inclined = ((np.abs(normal[:,2])>1e-10) & (np.ptp(x[skin,2],axis=1)>1e-10))
    vol = volumes(x,t)
    if not np.all(vol > 0):
        raise ValueError('nonpositive volume')
    edge = min(np.linalg.norm(x[t[:,i]]-x[t[:,j]], axis=1).min()
               for i,j in itertools.combinations(range(4),2))
    aligned = (len(f)>0 and len(x)%len(f)==0 and
               np.all(x[~fixed,:2].reshape(-1,len(f),2)==x[f,:2]))
    h = [directed(line,target), directed(target,line)]
    return dict(mesh=str(path), sha256=sha(path), nodes=len(x), free_dof=3*int((~fixed).sum()),
                cells=len(t), fixed_histogram=np.bincount(count,minlength=5).tolist(),
                fixed_boundary_faces=len(skin), inclined_fixed_faces=int(inclined.sum()),
                mixed_fixed_heights=int(mixed.sum()), nonmanifold_faces=int((incidence>2).sum()),
                fixed_ge3=int((count>=3).sum()), step_cross=int(cross.sum()),
                step_cross_ge3=int((cross & (count>=3)).sum()),
                touches_high_ge3=int((high & (count>=3)).sum()),
                min_edge_mm=float(edge), min_outline_edge_mm=float(np.linalg.norm(
                    line[:,1]-line[:,0],axis=1).min()), min_q=float(quality(x,t,vol).min()),
                intra_V0_spread_max=float(ratios(vol,6)[1].max()),
                outline_reference=str(ref), directed_mm=h, hausdorff_mm=max(h),
                g1_mg_aligned=bool(aligned), gates=dict(edge=bool(edge>=.05),
                no_step_cross=not cross.any(), no_three_fixed=not (count>=3).any()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', nargs='+',type=Path)
    parser.add_argument('--ref',type=Path,default=ROOT/json.loads(
        (ROOT/'configs/default_runtime.json').read_text())['g1']['mesh'])
    args = parser.parse_args()
    print(json.dumps([inspect(p,args.ref) for p in args.paths],indent=2,allow_nan=False))
