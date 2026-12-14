"""Certify a connectivity-only candidate against the production G1 geometry."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apps/verification'))
from j_audit import describe, quality, ratios, sha, volumes


def boundary(tri):
    edges = np.sort(np.concatenate([tri[:,[i,(i+1)%3]] for i in range(3)]),1)
    e,n = np.unique(edges,axis=0,return_counts=True)
    assert n.max()==2
    return e[n==1]


def geometry(path):
    m=np.load(path)
    x,t,s=m['nodes'],m['cells'],m['top']
    v=volumes(x,t)
    assert v.min()>0
    tr=x[s]
    e=np.linalg.norm(tr-np.roll(tr,1,axis=1),axis=2)
    area=np.linalg.norm(np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]),axis=1)/2
    q=4*np.sqrt(3)*area/(e**2).sum(1)
    r=dict(mesh=str(path),sha256=sha(path),nodes=len(x),cells=len(t),
           layer_z_mm=np.unique(x[:,2]).tolist(),top_quality=describe(q),
           tet_quality=describe(quality(x,t,v)),shortest_edge_mm=float(e.min()),
           volume_by_material_mm3=[v[m['material']==i].sum() for i in [0,1]])
    for width in [3,6]:
        f,spread=ratios(v,width)
        r[str(width)]=dict(fraction=describe(f),spread=describe(spread))
    return r


def verify(a,b):
    x=a['nodes']
    for key in ('nodes','fixed','material'):
        assert np.array_equal(a[key],b[key])
    assert np.array_equal(boundary(a['top']),boundary(b['top']))
    # Each changed pair must triangulate the same coplanar quadrilateral at
    # every interface. Vertical walls are identical extrusions of boundary edges.
    n=len(a['fixed'])
    assert np.array_equal(x[:n,:2],x[-n:,:2])
    pairs=[m['top'].reshape(-1,2,3)%n for m in (a,b)]
    changed=0
    max_nonplanarity=0.
    for left,right in zip(*pairs):
        assert np.array_equal(boundary(left),boundary(right))
        if np.array_equal(np.sort(left,1),np.sort(right,1)):continue
        changed+=1
        vertices=np.unique(left)
        assert len(vertices)==4
        for layer in x.reshape(-1,n,3):
            y=layer[vertices]
            normal=np.cross(y[1]-y[0],y[2]-y[0])
            max_nonplanarity=max(max_nonplanarity,abs(normal@(y[3]-y[0]))/np.linalg.norm(normal))
            def area(t):
                u=layer[t]
                return np.linalg.norm(np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0]),axis=1).sum()/2
            assert abs(area(left)-area(right))<1e-9
    assert max_nonplanarity<1e-10
    return dict(changed_pairs=changed, boundary_edges=len(boundary(a['top'])),
                node_correspondence_max_mm=0, outline_Hausdorff_mm=0,
                interface_planarity_max_mm=float(max_nonplanarity),
                proof='identical nodes, perimeter segments, fixed nodes, layer and material ids; equal-area planar retriangulation')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    base=Path(json.loads(Path('configs/default_runtime.json').read_text())['g1']['mesh'])
    fix=base.parent/'candidates'/(base.stem+'_diagfix.npz')
    local=base.parent/'candidates'/(base.stem+'_diaglocal.npz')
    report=dict(A=geometry(base),C=geometry(fix),local_only=geometry(local),
                fidelity=verify(np.load(base),np.load(fix)))
    print(report['fidelity'])
    args.out.write_text(json.dumps(report,indent=2))
