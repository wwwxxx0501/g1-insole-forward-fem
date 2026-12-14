"""Four-cell magnetic audit. CUDA bindings are isolated from simulator state."""
import ctypes as ct
import sys
from pathlib import Path
from time import perf_counter
import cupy as cp
import numpy as np
from cutoff_audit import RULE, N, Pad, cases, read, save, score, sha
from g1_field_cpu import field as independent

P,I,F = ct.c_void_p,ct.c_int,ct.c_float
LIB = ct.CDLL('build/libtactile_sim.so')


class Law(ct.Structure):
    _fields_ = [('v', F*10), ('polar', I)]


class View(ct.Structure):
    _fields_ = [('x',P),('m',P),('n',I),('event',P)]


class Pose(ct.Structure):
    _fields_ = [('rt', F*12)]


class Bin(ct.Structure):
    _fields_ = [('n',I)]+[(k,P) for k in 'order start size ptr chips x m base partial offsets entries'.split()]


def call(fn, types, *args):
    f = getattr(LIB,fn)
    f.argtypes = types
    status = f(*args)
    if status:
        raise RuntimeError((fn,status))


def gpu(p,i):
    """Production emit and gather twice with identical tiles, only baseline differs."""
    keep = []
    def dev(a,dtype='f'):
        v = cp.ascontiguousarray(cp.asarray(a,dtype=dtype))
        keep.append(v)
        return v.data.ptr
    n = 14*len(p.T)
    nc = len(p.chips)
    stream = cp.cuda.get_current_stream()
    ready = cp.cuda.Event()
    law = Law((F*10)(p.period,np.cos(np.float32(p.yaw)),np.sin(np.float32(p.yaw)),0,*p.amps),int(p.law=='R'))
    args = [dev(p.X),dev(p.T,'i'),dev(p.grad),dev(p.vol),dev(RULE)]
    sensors = dev(p.chips)
    def emit(u):
        x,m = [cp.empty((n,3),'f') for _ in range(2)]
        bad = cp.zeros(1,'i')
        call('emit_film_source',[I]+[P]*6+[Law]+[P]*4,len(p.T),*args,dev(u),law,
             x.data.ptr,m.data.ptr,bad.data.ptr,stream.ptr)
        ready.record()
        assert not bad.get()[0]
        keep.extend([x,m])
        return x,m,View(x.data.ptr,m.data.ptr,n,ready.ptr)
    x,m,rest = emit(np.zeros_like(p.X))
    y,w,deformed = emit(p.u[i])
    ident = Pose((F*12)(*np.eye(3).ravel(),0,0,0))
    def native(view,other=None):
        out = cp.empty((nc,3),'f')
        buf = cp.empty((nc,(n+127)//128,3),'f')
        if other is None:
            call('single_readout',[View,Pose,P,I,P,P,P],view,ident,sensors,nc,buf.data.ptr,out.data.ptr,stream.ptr)
        else:
            buf2 = cp.empty_like(buf)
            call('paired_readout',[View,View,Pose,Pose,P,I,P,P,P,P],view,other,ident,rel,
                 sensors,nc,buf.data.ptr,buf2.data.ptr,out.data.ptr,stream.ptr)
        stream.synchronize()
        return out
    if p.fr:
        a,b = p.pose[i],p.pose[1-i]
        rot = a[:9].reshape(3,3).T@b[:9].reshape(3,3)
        tr = a[9:]-rot@b[9:]
        rel = Pose((F*12)(*rot.ravel(),*tr))
        yy,ww,peer = emit(p.u[1-i])
        base = native(rest,rest)
        value = native(deformed,peer)
        def pair(a,b,shift=True):
            return cp.concatenate([a,b@cp.asarray(rot.T,'f')+(cp.asarray(tr,'f') if shift else 0)])
        x,y,m,w = pair(x,x),pair(y,yy),pair(m,m,False),pair(w,ww,False)
    else:
        base = native(rest)
        pts = np.einsum('qa,eaj->eqj',RULE[:,:4],p.v).reshape(-1,3)
        labels = np.unique(np.floor(pts[:,:2]/8).astype('i'),axis=0,return_inverse=True)[1]
        order = np.argsort(labels,kind='stable')
        edges = np.r_[0,np.flatnonzero(np.diff(labels[order]))+1,n]
        starts,sizes,ptr,nei = [],[],[0],[]
        for a,b in zip(edges,edges[1:]):
            for j in range(a,b,128):
                v = pts[order[j:min(j+128,b)]]
                d = np.maximum(0,np.maximum(v.min(0)-p.chips,p.chips-v.max(0)))
                nei.extend(np.flatnonzero((d*d).sum(1)<=40.0001**2))
                ptr.append(len(nei))
                starts.append(j)
                sizes.append(len(v))
        offsets = np.r_[0,np.bincount(nei,minlength=nc).cumsum()]
        binning = Bin(len(starts),*[dev(z,'i') for z in (order,starts,sizes,ptr,nei)],rest.x,rest.m,
                      base.data.ptr,dev(cp.empty((len(nei),3),'f')),dev(offsets,'i'),dev(np.argsort(nei,kind='stable'),'i'))
        def local(baseline):
            binning.base = baseline.data.ptr
            out = cp.empty_like(base)
            call('local_readout',[Bin,View,P,I,P,P],binning,deformed,sensors,nc,out.data.ptr,stream.ptr)
            stream.synchronize()
            return out
        value = local(base)
        direct = local(cp.zeros_like(base))
    def dip(r,m):
        d = cp.sum(r*r,axis=1)
        h = 1/cp.sqrt(d)
        return (h*h*h)[:,None]*((3*cp.sum(r*m,axis=1)*h*h)[:,None]*r-m),d
    full,cut = [],[]
    for c in cp.asarray(p.chips,'f'):
        a,d = dip(c-x,m)
        delta = dip(c-y,w)[0]-a
        full.append(delta.sum(0))
        cut.append(cp.where((d<=1600)[:,None],delta,0).sum(0))
    orient = lambda z:p.orient(z.get().astype(float))
    return (orient(cp.stack(full)),orient(cp.stack(cut)),None if p.fr else orient(direct)*1e6,
            orient(value-base)*1e6,orient(base)*1e6)


def refine(q):
    a,b,c,d = np.eye(4)
    e,f,g,h,j,k = (a+b)/2,(a+c)/2,(a+d)/2,(b+c)/2,(b+d)/2,(c+d)/2
    children = np.array([[a,e,f,g],[e,b,h,j],[f,h,c,k],[g,j,k,d],
                         [e,k,f,g],[e,k,g,j],[e,k,j,h],[e,k,h,f]])
    np.testing.assert_allclose(abs(np.linalg.det(children)),1/8)
    bary = (q[:,:4]@children).reshape(-1,4)
    return np.c_[bary,np.tile(q[:,4]/8,8)]


def local_study(p,i,full):
    top = np.argsort(-N(full,axis=1))[:8]
    distance = N(p.v.mean(1)[:,None]-p.chips[top],axis=2)
    strain = N(p.s[i]-1,axis=1)
    ids = np.unique(np.concatenate([np.argsort(-np.where(d<14,strain,-np.inf))[:16] for d in distance.T]))
    assert np.all(distance[ids].min(1)<14)
    vals,segments = [],[]
    q = RULE
    for level in range(3):
        src = p.sources(i,ids=ids,rule=q)
        vals.append(read(p,src,chips=top)[0][0])
        x,y,m,w = src
        from cutoff_audit import field,sq
        parts = []
        for c in p.chips[top]:
            z = field(c-y,w,sq(c-y))-field(c-x,m,sq(c-x))
            parts.append(z.reshape(len(ids),-1,3).sum(1))
        segments.append(np.array(parts))
        q = refine(q)
    worst = N(segments[1]-segments[0],axis=(0,2)).argmax()
    j = ids[worst:worst+1]
    val3 = read(p,p.sources(i,ids=j,rule=q),chips=top)[0][0]
    val2 = np.einsum('ijk,ik->ij',p.axes[top],segments[2][:,worst])
    return dict(chips=top,parent_ids=p.ids[ids],strain=strain[ids],levels_uT=vals,
                delta10=score(vals[1],vals[0]),delta21=score(vals[2],vals[1]),
                corrected10=score(full[top]+vals[1]-vals[0],full[top]),
                worst_id=p.ids[j[0]],worst_level2=val2,worst_level3=val3,delta32=score(val3,val2))


def budget(folder):
    _,g,f = next(cases())
    p = Pad(g).states(f)
    src = p.sources(1,ids=slice(128))
    start = perf_counter()
    for _ in range(20):
        read(p,src,chips=np.arange(8))
    ns = (perf_counter()-start)*1e9/(20*128*14*8)
    data = dict(formula='states * film parents * 14 * chips * 8^level; per emitting/receiving side pair',
                cpu_ns_per_source_chip=ns,pilot_pairs=20*128*14*8,
                G1_one_side_pairs=len(p.T)*14*len(p.chips),G1_seconds=ns*len(p.T)*14*len(p.chips)*1e-9)
    save(folder/'quad_budget.json',data)
    return data


def main(folder):
    import json
    result = dict(budget=budget(folder),physical_accuracy='未定',rows={})
    frozen = json.loads((folder/'cutoff_audit.json').read_text())['rows']
    for name,g,f in cases():
        p = Pad(g).states(f)
        for i in range(len(p.u)):
            key = f'{name}/{i}'
            row = frozen[key]
            assert row['mesh_sha256']==sha(g)
            if f:
                assert row["sha256"] == sha(f)
            full,ref = (np.array(row[k]) for k in ('full','reference'))
            f32,c32,direct,production,base = gpu(p,i)
            target = full if p.fr else ref
            same = f32 if p.fr else direct
            final = production-same
            fp = same-target
            cut = target-full
            np.testing.assert_allclose(cut+fp+final,production-full,atol=1e-10)
            out = result['rows'][key] = dict(cutoff_definition=row['cutoff_definition'],polar_rotation=p.law,min_r_mm=row['min_r_mm'],
                full64=full,ref64=ref,full32=f32,ref32=c32,prod=production,baseline=base,local_direct32=direct,
                cutoff=score(ref,full),fp32_full=score(f32,full),fp32_ref=score(c32,ref),
                prod_cut=score(full+cut,full),prod_fp32=score(same,target),
                baseline_cancellation=score(production,same) if not p.fr else None,
                paired_absolute_subtraction_and_reduction=score(production,same) if p.fr else None,
                total=score(production,full),local=local_study(p,i,full))
            if name=='flat_A_954' and i==0:
                # Independent whole-domain check with the original FP64 SVD script.
                original = (independent(g,p.u[i])-independent(g,None))*1e6
                out['independent'] = score(full,original)
                np.testing.assert_allclose(full,original,atol=1e-6,rtol=0)
            if i==0 and name in ('flat_A_954','011_banana_499','iso30'):
                z = np.load(g)
                t = z['tet' if p.fr else 'cells']
                x = p.X[t]
                y = x+p.u[i,t]
                J = np.linalg.det(y[:,1:]-y[:,:1])/np.linalg.det(x[:,1:]-x[:,:1])
                assert J.min()>.1 and J.max()<2
                vals = []
                for j in range(len(p.u)):
                    s = p.sources(j,rule=refine(RULE))
                    if p.fr and j:
                        a,b = p.pose
                        Q = a[:9].reshape(3,3).T@b[:9].reshape(3,3)
                        s = tuple(v@Q.T+(a[9:]-Q@b[9:] if h<2 else 0) for h,v in enumerate(s))
                    if p.fr or j==i:
                        # Batch over parents for bounded memory.
                        vals.append(sum(read(p,tuple(v[k:k+65536] for v in s))[0][0] for k in range(0,len(s[0]),65536)))
                    if not p.fr:
                        break
                refined = sum(vals)
                out['all_parents'] = dict(min_J=J.min(),max_J=J.max(),level1=refined,change=score(refined,full),reverse=score(full,refined))
            print(key,out['prod_fp32']['rel_L2_pct'],out['total']['rel_L2_pct'],out.get('all_parents',{}).get('change',{}).get('strong_p95_pct'),flush=True)
            save(folder/'quad_reference.json',result)
if __name__=='__main__':
    main(Path(sys.argv[1]))
