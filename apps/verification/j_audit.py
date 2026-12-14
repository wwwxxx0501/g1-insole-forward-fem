"""Audit actual saved displacements. Indices are zero-based in source order."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np

from independent import jacobian_stats, region_jacobians


def outline(x, top):
    e = np.sort(np.stack((top, np.roll(top, 1, axis=1)), -1).reshape(-1, 2), 1)
    e, count = np.unique(e, axis=0, return_counts=True)
    if count.max() > 2 or not np.any(count == 1):
        raise ValueError('invalid top surface')
    return x[e[count == 1], :2]


def regions(grid):
    """First two vertex-adjacent shells from all fixed surfaces, including risers.
    Rim uses undeformed XY barycentres and actual piecewise linear segments.
    """
    from scipy.spatial import cKDTree
    x, t = grid['nodes'], grid['cells']
    seen = np.zeros(len(x), bool)
    seen[grid['fixed']] = True
    for _ in range(2):
        excluded = seen[t].any(1)
        seen[t[excluded]] = True
    seg = outline(x, grid['top'])
    center = x[t, :2].mean(1)
    radius = 2 + np.linalg.norm(seg[:, 0]-seg[:, 1], axis=1).max()/2
    pairs = cKDTree(center).sparse_distance_matrix(
        cKDTree(seg.mean(1)), radius+1e-10, output_type='coo_matrix')
    a, b = seg[pairs.col].transpose(1, 0, 2)
    r, v = center[pairs.row]-a, b-a
    h = np.clip((r*v).sum(1)/(v*v).sum(1), 0, 1)
    rim = np.zeros(len(t), bool)
    rim[pairs.row[np.linalg.norm(r-h[:, None]*v, axis=1) <= 2]] = True
    return ~excluded, rim


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def volumes(x, t):
    return np.linalg.det(x[t[:, 1:]] - x[t[:, :1]]) / 6


def quality(x, t, v):
    longest = np.maximum.reduce([np.linalg.norm(x[t[:, i]] - x[t[:, j]], axis=1)
                                 for i, j in itertools.combinations(range(4), 2)])
    return 6*np.sqrt(2)*v/longest**3


def ratios(v, width):
    groups = v.reshape(-1, width)
    fraction = groups / groups.sum(1, keepdims=True)
    spread = groups.max(1) / groups.min(1)
    return fraction, spread


def describe(values):
    return dict(zip(('min','p01','median','p99','max'),
                    np.percentile(values,[0,1,50,99,100]).tolist()))


def inputs(folder):
    for wave, cases in [('WAVE3B_CLOSURE_V040_20261211',
                         dict(up_upright=873, down=993, threshold=950, down_upright=822, up=739)),
                        ('WAVE3D_G1_PURE_IPC_V040_20261212',
                         dict(up=930, down=984, threshold=955, gentle_up=1499, gentle_down=1499))]:
        for case, n in cases.items():
            failed = n != 1499
            suffix = ('failed_' if failed else '') + f'f{n}.npz'
            path, = (Path('runs')/wave/'terrain'/case).glob('walk*_'+suffix)
            yield path, n-int(failed), failed
    for n in [954, 959, 1539]:
        path, = (folder/'base').glob(f'walk*_f{n}.npz')
        yield path, n, False


def audit(output):
    folder = output.parent
    mesh = Path(json.loads(Path('configs/default_runtime.json').read_text())['g1']['mesh'])
    with np.load(mesh) as grid:
        bulk,rim = regions(grid)
        x,t,mat = (grid[k] for k in ['nodes','cells','material'])
    v = volumes(x,t)
    assert v.min()>0
    q = quality(x,t,v)
    f6,s6 = ratios(v,6)
    f3,s3 = ratios(v,3)
    assert all(len(np.unique(prism))==6 for prism in t.reshape(-1,12))
    fields = dict(V_tet_mm3=v, V_tet_over_V_macro=f6, V_tet_over_V_prism=f3,
                  macro_spread=s6, prism_spread=s3, quality=q, tet=t, material=mat,
                  xyz_mm=x[t].mean(1))
    result = dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  mesh=str(mesh), mesh_sha256=sha(mesh), index_base=0,
                  J_bar='sum(V0*J)/sum(V0) per contiguous 6 tets',
                  macro_ratio_max='max over macros of max(J_tet)/J_bar',
                  macro_ratio_min='minimum J_tet/J_bar over all tets',
                  max_intra_dev='maximum absolute deviation of J_tet/J_bar from 1',
                  intra_J_spread_max='maximum within-group max(J)/min(J)',
                  intra_V0_spread_max='maximum within-group max(V0)/min(V0)',
                  macro_ratio_unweighted_max='max over macros of max(J_tet)/mean(J_tet)',
                  quality='6 sqrt(2) V0 / longest_edge^3',
                  V_tet_over_V_macro=describe(f6), V_tet_over_V_prism=describe(f3),
                  macro_spread=describe(s6), prism_spread=describe(s3),
                  reference_quality=describe(q), worst_macro=int(s6.argmax()),
                  worst_macro_fractions=f6[s6.argmax()].tolist(),snapshots=[])
    for n,(path,frame,failed) in enumerate(inputs(folder)):
        log, = path.parent.glob('walk*.json')
        doc = json.loads(log.read_bytes())
        row = doc['rows'][frame]
        field = 'previous' if failed else 'u'
        state = np.load(path)
        assert np.array_equal(state['qpos'],row['joint_qpos'])
        displacement = state[field]
        J = np.array([volumes(x+u,t)/v for u in displacement])
        assert J.min()>0
        bar = (J.reshape(2,-1,6)*f6).sum(2)
        ratio = J / bar.repeat(6,axis=1)
        unweighted = J.reshape(2,-1,6)
        prefix = f's{n:02}_'
        for name,a in dict(J=J,J_bar=bar,J_over_bar=ratio,
                           min_over_bar=ratio.reshape(2,-1,6).min(2),
                           intra_dev=np.abs(ratio.reshape(2,-1,6)-1).max(2),
                           intra_J_spread=unweighted.max(2)/unweighted.min(2),
                           peak_over_bar=ratio.reshape(2,-1,6).max(2),
                           peak_over_mean=unweighted.max(2)/unweighted.mean(2)).items():
            fields[prefix+name]=a
        order = np.argsort(-np.maximum(J,1/J).ravel(),kind='stable')[:20]
        worst = []
        for index in order.tolist():
            side,i = divmod(index,len(t))
            worst.append(dict(side=side,tet=i,macro=i//6,prism=i//3,within_macro=(i%6)//3,
                              xyz_mm=x[t[i]].mean(0).tolist(),
                              deformed_mm=(x+displacement[side])[t[i]].mean(0).tolist(),
                              layer='film' if mat[i] else 'bulk',V0_mm3=v[i],quality=q[i],
                              J_tet=J[side,i],J_bar=bar[side,i//6],J_over_bar=ratio[side,i]))
        r = dict(path=str(path),sha256=sha(path),source_json=str(log),producer=doc['git_commit'],
                 frame=frame,field=field,pose_field='prior' if failed else 'pose',
                 fields=state.files,array_prefix=prefix,worst20=worst,
                 **region_jacobians(J.ravel(),np.tile(v,2),np.tile(bulk,2),np.tile(rim,2)))
        r['per_side']=[dict(logged_min_J=row['check'][side][1],
                            **region_jacobians(j,v,bulk,rim)) for side,j in enumerate(J)]
        if failed:
            r['uncommitted_u_range'] = [[float(a.min()),float(a.max())] for a in
                                        [volumes(x+u,t)/v for u in state['u']]]
        assert all(abs(v['min_J']-v['logged_min_J'])<1e-9 for v in r['per_side'])
        result['snapshots'].append(r)
        print(path,field,frame,r['min_J'],r['max_J'],r['macro_ratio_max'],flush=True)
    sidecar = output.with_suffix('.npz')
    np.savez_compressed(sidecar,**fields)
    result.update(arrays=str(sidecar),array_sha256=sha(sidecar),array_shapes={k:a.shape for k,a in fields.items()})
    output.write_text(json.dumps(result,indent=2,allow_nan=False))
    a,b = result['snapshots'][0],result['snapshots'][5]
    assert round(s6.max(),1)==42.4 and round(a['min_J'],4)==.0056
    assert round(result['snapshots'][1]['max_J'],2)==16.22 and round(b['max_J'],2)==23.13


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    audit(p.parse_args().output)
