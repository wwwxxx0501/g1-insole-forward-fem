"""Offline G1 paired-prism controls. No implicit production output."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'profiles/g1/candidates'


def edges(t):
    return np.sort(np.stack([t,np.roll(t,1,1)],-1).reshape(-1,2),1)


def signed(x,t):
    a,b,c = x[t].transpose(1,0,2)
    v,w = b-a,c-a
    return v[:,0]*w[:,1]-v[:,1]*w[:,0]


def condition(x,t):
    return abs(signed(x,t))/np.square(x[t]-x[np.roll(t,1,1)]).sum((1,2))


def clean(x,t):
    """Tangential boundary redistribution with locked corners and local quality check."""
    x=x.copy()
    e,count=np.unique(edges(t),axis=0,return_counts=True)
    adj=defaultdict(list)
    bd=defaultdict(list)
    fan=defaultdict(list)
    for i,tri in enumerate(t):
        for a in tri:fan[a].append(i)
    for (a,b),c in zip(e,count):
        adj[a].append(b)
        adj[b].append(a)
        if c==1:
            bd[a].append(b)
            bd[b].append(a)
    orig=x.copy()
    near=cKDTree(x[list(bd)]).query(x)[0]<3.
    for step in range(14):
        for i in np.flatnonzero(near):
            if i in bd:
                a,b=bd[i]
                v,w=orig[a]-orig[i],orig[b]-orig[i]
                if v@w>-.98*np.linalg.norm(v)*np.linalg.norm(w):continue
                delta=x[[a,b]].mean(0)-x[i]
                axis=orig[a]-orig[b]
                delta=axis*(delta@axis)/(axis@axis)
                if np.linalg.norm(x[i]+delta-orig[i])>.45:continue
            else:
                delta=x[adj[i]].mean(0)-x[i]
            local=t[fan[i]]
            old=x[i].copy()
            before=signed(x,local)
            q=condition(x,local).min()
            x[i]+=.65*delta
            if (signed(x,local)*before<=0).any() or condition(x,local).min()<min(q,.12)*.995:
                x[i]=old
    for _ in range(6):
        for a,b in e[np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)<.305]:
            if b in bd:a,b=b,a
            if b in bd:continue
            local=t[fan[b]]
            old=x[b].copy()
            before=signed(x,local)
            x[b]=x[a]+.308*(old-x[a])/np.linalg.norm(old-x[a])
            if (signed(x,local)*before<=0).any() or condition(x,local).min()<.03:
                x[b]=old
    return x


def couple(tris):
    if not tris:
        yield []
        return
    for j in range(1,len(tris)):
        if len(set(tris[0]) & set(tris[j]))==2:
            for tail in couple(tris[1:j]+tris[j+1:]):
                yield [tris[0],tris[j]]+tail


def bisect(coords,t,flag):
    """Split every edge across the binary cut. Each triangle has 0 or 2 splits.
    Enumerate the two possible diagonals and pair children within the parent macro.
    """
    e=np.unique(edges(t),axis=0)
    e=e[flag[e[:,0]]!=flag[e[:,1]]]
    mid={tuple(p):i+len(coords) for i,p in enumerate(e)}
    coords=np.vstack([coords,coords[e].mean(1)])
    def options(row):
        s=flag[row]
        if s.all() or not s.any():
            return [[row.tolist()]]
        a,b,c=np.roll(row,-int(np.flatnonzero(s==(s.sum()==1))[0]))
        u,v=(mid[tuple(sorted([a,w]))] for w in (b,c))
        return [[[a,u,v],[u,b,c],[u,c,v]],[[a,u,v],[u,b,v],[b,c,v]]]
    out=[]
    for l,r in t.reshape(-1,2,3):
        if np.ptp(flag[np.r_[l,r]].astype(int))==0:
            out.extend([l,r])
            continue
        best=None
        for a,b in product(options(l),options(r)):
            for trial in couple(a+b):
                tt=np.array(trial)
                areas=abs(signed(coords[:,:2],tt)).reshape(-1,2)
                score=condition(coords[:,:2],tt).min()/(areas.max(1)/areas.min(1)).max()**.5
                if best is None or score>best[0]:best=(score,trial)
        if best is None:raise ValueError((l,r))
        out.extend(best[1])
    return coords,np.asarray(out),e


def footprint(x,t,high):
    """Quantize sampled elevations to whole paired prisms. Cover each high sample.
    Resolve diagonal pinches so the riser is a manifold, including at the rim.
    """
    q=np.array([np.unique(p) for p in t.reshape(-1,6)])
    center=x[q].mean(1)
    raised=high[q].sum(1)>=2
    for i in np.flatnonzero(high):
        ids=np.flatnonzero((q==i).any(1))
        if not raised[ids].any():
            raised[ids[np.linalg.norm(center[ids]-x[i],axis=1).argmin()]]=True
    while True:
        wall,n=np.unique(edges(t[np.repeat(raised,2)]),axis=0,return_counts=True)
        bad=np.flatnonzero(np.bincount(wall[n==1].ravel())>2)
        if not len(bad):break
        raised[np.isin(q,bad).any(1)]=True
    return np.repeat(raised,2)


def extrude(coords,t,raised=None):
    n=len(coords)
    heights=coords[:,2:].T
    x=np.vstack([np.c_[coords[:,:2],h] for h in heights])
    fixed=np.zeros(len(x),bool)
    fixed[:n]=True
    if raised is not None:
        wall_nodes=np.unique(t[raised])
        fixed[n+wall_nodes]=fixed[2*n+wall_nodes]=True
    groups=[]
    for i in range(len(heights)-1):
        sel=t if raised is None or i>=2 else t[~raised]
        a,b,c=np.sort(sel,axis=1).T+i*n
        block=np.stack([[a,b,c,c+n],[a,b,b+n,c+n],[a,a+n,b+n,c+n]],axis=1)
        groups.append(block.transpose(2,1,0).reshape(-1,4))
    cells=np.vstack(groups)
    flip=np.linalg.det(x[cells[:,1:]]-x[cells[:,:1]])<0
    cells[flip,:2]=cells[flip,1::-1]
    material=np.zeros(len(cells),int)
    material[-len(groups[-1]):]=1
    keep=np.unique(cells)
    index=np.full(len(x),-1)
    index[keep]=np.arange(len(keep))
    top=index[t+len(x)-n]
    cells=index[cells].astype('i')
    x,fixed=x[keep],fixed[keep]
    assert np.all(np.linalg.det(x[cells[:,1:]]-x[cells[:,:1]])>0)
    assert all(len(np.unique(g))==8 for g in cells.reshape(-1,24))
    # Every singleton face belongs to the exterior. Its edges have valence two.
    faces=np.sort(np.vstack([np.delete(cells,i,1) for i in range(4)]),1)
    faces,count=np.unique(faces,axis=0,return_counts=True)
    assert count.max()==2
    shell=faces[count==1]
    assert np.all(np.unique(edges(shell),axis=0,return_counts=True)[1]==2)
    assert len(shell[(x[shell,2]==heights[-1,0]).all(1)])==len(t)
    return dict(nodes=x,cells=cells,material=material,top=top,fixed=np.flatnonzero(fixed),
                independent_xyz=x[~fixed],experimental_g1_version=np.array(1),
                stepped=np.array(raised is not None))


def make(arm,center=None,depth=0):
    with np.load(FOLDER/'compact_Z4B_diagfix.npz') as m:
        n=len(m['fixed'])
        layers=m['nodes'].reshape(-1,n,3)
        t=m['top']%n
    x=layers[0,:,:2]
    h=layers[0,:,2]==1
    if arm=='s1':
        data,t,_=bisect(np.c_[x,layers[:,:,2].T],t,h)
        return extrude(data,t)
    if arm.startswith('p1r'):
        x=clean(x,t)
    if arm=='p1r_column':
        return extrude(np.c_[x,layers[:,:,2].T],t)
    raised=footprint(x,t,h)
    for level in range(depth):
        a,b=np.asarray(center)
        ids=cKDTree(x).query([a,b])[1]
        mask=np.arange(len(x))==ids
        # Children remain inside their own macro. Inherit the cutout exactly.
        split=(mask[t].any(1)).reshape(-1,2).sum(1)
        raised=np.repeat(np.repeat(raised[::2],1+split),2)
        x,t,_=bisect(x,t,mask)
    z=np.tile([0.,.5,1.,2.25,3.5,5.25,7.,7.4],(len(x),1))
    return extrude(np.c_[x,z],t,raised)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['s1','s2','p1r','p1r_column'])
    p.add_argument('--center',type=float,nargs=2)
    p.add_argument('--depth',type=int,default=0,choices=[0,1,2])
    a=p.parse_args()
    data=make(a.arm,a.center,a.depth)
    suffix='_h'+str(2**a.depth) if a.depth else ''
    path=FOLDER/('compact_Z4B_'+a.arm+suffix+'.npz')
    with path.open('xb') as f:np.savez_compressed(f,**data)
    print(path,len(data['nodes']),len(data['cells']))
