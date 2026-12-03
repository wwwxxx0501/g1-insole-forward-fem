"""Deterministic full-domain contact scans and factor-specific held-out suites.

Cases are trajectories. Training alone supplies every POD and sampling state.
One global path coordinate scales independently specified per-tip depths.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from itertools import product
import numpy as np
from .contact import Indenter


@dataclass(frozen=True)
class ContactCase:
    case_id: str
    split: str
    suite: str
    heads: tuple[Indenter, ...]
    depths_m: tuple[float, ...]

    def to_dict(self):
        return asdict(self)


def scene_key(heads):
    # Head ordering has no physical effect.
    return json.dumps(sorted([asdict(h) for h in heads], key=lambda d: json.dumps(d, sort_keys=True)), sort_keys=True)


def validate_cases(cases, width_m=.014):
    seen = set()
    for case in cases:
        if not case.heads or not case.depths_m or min(case.depths_m) <= 0 or np.any(np.diff(case.depths_m) <= 0):
            raise ValueError('positive increasing loading paths required')
        if any(max(abs(h.x_m),abs(h.y_m)) > width_m/2+1e-12 for h in case.heads):
            raise ValueError('center outside film')
        # Disjoint horizontal bounding disks prevent intersecting rigid heads
        # and double-counted contact. Film boundaries intentionally truncate contact.
        for i, a in enumerate(case.heads):
            for b in case.heads[i+1:]:
                def bound(h):
                    return h.radius_m*(max(h.aspect_x,h.aspect_y) if h.shape=='ellipsoid' else 1.)
                if np.hypot(a.x_m-b.x_m,a.y_m-b.y_m) < bound(a)+bound(b)+.00005:
                    raise ValueError('overlapping indenter bounding disks')
        for d in case.depths_m:
            if any(d*h.depth_scale >= h.radius_m for h in case.heads):
                raise ValueError('loading exceeds supported lower cap of obstacle')
            key=(scene_key(case.heads),round(d,12))
            if key in seen:raise ValueError('duplicate physical state across dataset')
            seen.add(key)
    if len({c.case_id for c in cases}) != len(cases):raise ValueError('duplicate case ID')


def build_cases(seed=20260928):
    rng=np.random.default_rng(seed)
    cases=[]
    depths=(.00025,.00055,.00085)
    train_grid=list(product([-7.,-3.5,0.,3.5,7.],repeat=2))
    def add(split,suite,heads,ds=depths):
        payload=scene_key(heads)+json.dumps(ds)+split+suite
        identity=hashlib.sha256(payload.encode()).hexdigest()[:12]
        cases.append(ContactCase(f'{split}_{suite}_{identity}',split,suite,tuple(heads),tuple(ds)))
    def head(p,shape='sphere',r=2.5,scale=1.,ax=.65,ay=1.15):
        return Indenter(shape,p[0]/1000,p[1]/1000,r/1000,ax,ay,scale)
    def layout(pool,count,minimum=6.1):
        for _ in range(10000):
            chosen=[pool[i] for i in rng.choice(len(pool),count,replace=False)]
            if all(np.linalg.norm(np.subtract(a,b)) >= minimum for i,a in enumerate(chosen) for b in chosen[i+1:]):
                return chosen
        raise RuntimeError('cannot pack requested heads')
    def multi(points,shape,r,variant=0):
        return [head(p,shape if i%2==0 or shape=='ellipsoid' else 'paraboloid',r,
                     1. if variant%2==0 else [1.,.7,.85, .6][i]) for i,p in enumerate(points)]
    # Explicit single-tip factorial grid includes every side and corner.
    for p,shape,r in product(train_grid,['sphere','paraboloid'],[1.5,2.5]):
        add('train','scan', [head(p,shape,r)])
    # Multi-tip spatial layouts, count, shape, size and unequal depths are scanned.
    for count in [2,3]:
        for variant in range(6):
            points=layout(train_grid,count)
            for shape,r in product(['sphere','paraboloid'],[1.5,2.5]):
                add('train','scan',multi(points,shape,r,variant))
    # Independent validation scenes; used for rank / sample-budget selection only.
    validation_pool=list(product([-6.5,-2.,2.,6.5],repeat=2))
    for count in [1,2,3]:
        for v in range(4):
            add('validation','selection',multi(layout(validation_pool,count),'sphere' if v%2==0 else 'paraboloid',
                                                [1.5,2.5][v//2],v),(.00035,.00065,.00095))
    # Position-only novelty: other factors remain at training levels.
    position_pool=list(product([-6.,-1.75,1.75,6.],repeat=2))+[(a,b) for a,b in
                    [(-7.,-5.25),(-7.,5.25),(7.,-5.25),(7.,5.25),(-5.25,-7.),(5.25,-7.),(-5.25,7.),(5.25,7.)]]
    for v,p in enumerate(position_pool):
        add('test','position',[head(p,['sphere','paraboloid'][v%2],[1.5,2.5][(v//2)%2])])
    for count in [2,3]:
        for v in range(4):add('test','position',multi(layout(position_pool,count),'sphere',2.5,v))
    # Count extrapolation to four tips; centers/sizes/shapes/depths seen in train.
    for v in range(4):add('test','count',multi(layout(train_grid,4),'sphere', [1.5,2.5][v%2],v))
    # Size interpolation and extrapolation, and separately unseen head family.
    for count in [1,2,3]:
        for r in [1.8,2.2,3.]:
            add('test','size',multi(layout(train_grid,count),'sphere',r))
        for v in range(4):
            hs=multi(layout(train_grid,count),'ellipsoid',[1.5,2.5][v%2])
            if v>=2:hs=[Indenter(**{**asdict(h),'aspect_x':h.aspect_y,'aspect_y':h.aspect_x}) for h in hs]
            add('test','shape',hs)
    # Identical trained scenes at strictly held-out depths, no retraining.
    for count in [1,2,3]:
        candidates=[c for c in cases if c.split=='train' and len(c.heads)==count]
        for idx in np.linspace(0,len(candidates)-1,4,dtype=int):
            add('test','depth',candidates[idx].heads,(.0004,.0007,.00105))
    # Novel factors combined, reported separately from single-factor suites.
    for v in range(6):
        add('test','joint',multi(layout(position_pool,4),'ellipsoid',[1.8,2.2][v%2],v),(.0004,.0007,.00105))
    validate_cases(cases)
    return cases


def coverage(cases):
    result={}
    for split in ['train','validation','test']:
        subset=[c for c in cases if c.split==split]
        heads=[h for c in subset for h in c.heads]
        result[split]=dict(trajectories=len(subset),states=sum(len(c.depths_m) for c in subset),
                           counts=sorted({len(c.heads) for c in subset}),
                           shapes=sorted({h.shape for h in heads}),
                           radius_mm=sorted({round(h.radius_m*1000,6) for h in heads}),
                           x_range_mm=[min(h.x_m for h in heads)*1000,max(h.x_m for h in heads)*1000],
                           y_range_mm=[min(h.y_m for h in heads)*1000,max(h.y_m for h in heads)*1000],
                           suites={s:sum(len(c.depths_m) for c in subset if c.suite==s) for s in sorted({c.suite for c in subset})})
    return result
