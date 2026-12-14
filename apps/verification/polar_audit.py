"""Count the exact FP32 film-source iteration and cross-check the linked invalid bit."""
from pathlib import Path
import sys
import numpy as np
import cupy as cp
from scipy.spatial import cKDTree
from cutoff_audit import P1,W3,Pad,RULE,sha,save,json,cases
from quad_reference import Law,P,I,F,call

SOURCE = Path('cpp/unified/cpp/magnetics/field.cu')


def counter(sweep=False):
    src = SOURCE.read_text()
    # Use the original gradient, determinant, update and stopping expression.
    det = src[src.index('__device__ float det_cof'):src.index('// Per-tet')]
    body = src[src.index(' int e=blockDim'):src.index(' for(int k=0;k<14;k++)')]
    assert 'it<12' in body and 'delta<1e-6f' in body
    body = body.replace('source.polar_rotation','true').replace('if(delta<1e-6f)break;',
            'if(delta<1e-6f){steps[e]=it+1;return;}')
    body = body.replace('if(it==11){atomicExch(invalid,1);return;}','if(it==11){steps[e]=13;return;}')
    body = body.replace('atomicExch(invalid,1);','steps[e]=-1;')
    code = det+'''extern "C" __global__ void count_steps(int n,const float3* X,const int4* T,
        const float* G,const float3* U,int* steps){'''+body+'}'
    if sweep:
        code = det+'''extern "C" __global__ void sweep(int n,int base,int index,int* steps){
          int e=blockDim.x*blockIdx.x+threadIdx.x;if(e>=n)return;
          float F[9]={1,0,0,0,1,0,0,0,1},C[9];
          F[index]=__int_as_float(base+e);
        '''+body[body.index(' float J='):]+'}'
        return cp.RawKernel(code,'sweep',options=('-std=c++17',))
    return cp.RawKernel(code,'count_steps',options=('-std=c++17',))


def run(kernel,X,T,G,u,check=True):
    n = len(T)
    x,t,g,v = [cp.ascontiguousarray(cp.asarray(a,dtype=b)) for a,b in zip((X,T,G,u),'fiff')]
    steps = cp.zeros(n,'i')
    kernel(((n+127)//128,),(128,),(np.int32(n),x,t,g,v,steps))
    values = steps.get()
    assert np.all(values!=0)
    if check:
        bad = cp.zeros(1,'i')
        w = cp.ones(n,'f')
        rule = cp.asarray(RULE,'f')
        a,b = [cp.empty((14*n,3),'f') for _ in range(2)]
        law = Law((F*10)(10.,1.,0.,0.,1.,0.,0.,1.,0.,0.),1)
        call('emit_film_source',[I]+[P]*6+[Law]+[P]*4,n,*[z.data.ptr for z in (x,t,g,w,rule,v)],
             law,a.data.ptr,b.data.ptr,bad.data.ptr,cp.cuda.get_current_stream().ptr)
        assert bool(bad.get()[0])==bool(np.any((values<0)|(values>12)))
    return values


def synthetic(kernel,matrices,check=True):
    n = len(matrices)
    T = np.arange(4*n,dtype='i').reshape(-1,4)
    G = np.tile(np.vstack([-np.ones(3),np.eye(3)]),(n,1,1))
    U = np.zeros((n,4,3))
    U[:,1:] = (np.asarray(matrices)-np.eye(3)).transpose(0,2,1)
    return run(kernel,np.zeros((4*n,3)),T,G,U.reshape(-1,3),check)


def boundary(kernel,fun,index):
    # Exhaustive scan. Roundoff can create multiple disjoint failure intervals.
    sweep = counter(True)
    lo,hi = map(int,np.array([1,4096],'f').view('i'))
    edges = []
    old = False
    for start in range(lo,hi+1,2**22):
        n = min(hi+1-start,2**22)
        steps = cp.empty(n,'i')
        sweep(((n+127)//128,),(128,),tuple(map(np.int32,(n,start,index)))+(steps,))
        values = steps.get()
        assert values.min()>0
        mask = values==13
        edges.extend((np.flatnonzero(np.diff(mask,prepend=old))+start).tolist())
        old = mask[-1]
    assert old and len(edges)%2==1
    def val(bits):
        return float(np.int32(bits).view('f'))
    for j,bits in enumerate(edges):
        for k in (bits-1,bits):
            code = synthetic(kernel,[fun(val(k))])[0]
            assert (code==13)==((j%2==0)==(k==bits))
    return dict(range=[1,4096],samples=hi-lo+1,first_fail=val(edges[0]),last_pass=val(edges[-1]-1),
                transitions=[dict(before=val(k-1),after=val(k),enter_failure=j%2==0)
                             for j,k in enumerate(edges)])


def archives():
    pool = list(cases(True))
    grid = pool[0][1]
    fixed = pool[2][1]
    for s in json.loads((P1/'j_audit.json').read_text())['snapshots']:
        assert sha(s['path'])==s['sha256']
        yield grid,Path(s['path']),s['field']
    for pattern in ('flat_*_*/step_f*.npz','up_*/step_f*.npz','down_*/step_f*.npz'):
        for f in sorted(P1.glob(pattern)):
            arm = f.parent.name.split('_')[1]
            yield (fixed if arm in ('C','BC') else grid),f,'u'
    for f in sorted(Path('runs').rglob('smoke_*_f[0-9]*.npz')):
        if 'WAVE4_V2_P2_' in str(f):
            continue
        with np.load(f) as z:
            if 'u' not in z or 'pose' not in z:
                continue
        yield pool[3][1],f,'u'


def main(folder):
    kernel = counter()
    paths = dict(shear_xy=lambda g:np.array([[1.,g,0],[0,1.,0],[0,0,1.]]),
                 stretch_x=lambda g:np.diag([g,1.,1.]))
    data = dict(physical_accuracy='未定',source_sha256=sha(SOURCE),counter='13=cap, -1=nonpositive J',
                boundary={},stress={},rows=[],scope='film tet only; FR3 R is counterfactual, default F has no polar iterations')
    for name,fn in paths.items():
        data['boundary'][name] = boundary(kernel,fn,int(name=="shear_xy"))
        for g in [1,3,5,10,50,100,250,500,1000,4096]:
            value = synthetic(kernel,[fn(g)])[0]
            data['stress'][f'{name}/{g}'] = dict(kappa=np.linalg.cond(fn(g)),code=value,invalid=value==13)
    print(data['boundary'],flush=True)
    pads = {}
    for g,f,key in archives():
        if g not in pads:
            pads[g] = Pad(g)
        p = pads[g]
        with np.load(f) as z:
            u = z[key]
            if p.fr:
                p.pose = z['pose']
        assert u.shape==(2,len(p.X),3)
        for i,v in enumerate(u):
            values = run(kernel,p.X,p.T,p.grad,v)
            xyz = (RULE[:,:4]@(p.X+v)[p.T]).reshape(-1,3)
            if p.fr:
                a,b = p.pose[i],p.pose[1-i]
                rot = a[:9].reshape(3,3).T@b[:9].reshape(3,3)
                peer = (RULE[:,:4]@(p.X+u[1-i])[p.T]).reshape(-1,3)
                xyz = np.vstack([xyz,(peer-b[9:])@rot.T+a[9:]])
            near = cKDTree(p.chips).query(xyz)[0].min()
            it,num = np.unique(values,return_counts=True)
            row = dict(path=str(f),field=key,mesh=str(g),side=i,count=len(values),min_r_mm=near,
                polar_rotation=p.law,cutoff_definition='full' if p.fr else 'reference',
                rejected_snapshot='failed' in f.name and key=='u',R_histogram={str(j):n for j,n in zip(it,num)},cap=int(np.sum(values==13)),
                nonpositive=int(np.sum(values<0)),production_bit_checked_for_R=True)
            data['rows'].append(row)
        if len(data['rows'])%50==0:
            print(len(data['rows']),f,flush=True)
            save(folder/'polar_partial.json',data)
    for law in ['R','F']:
        rows = [r for r in data['rows'] if r['polar_rotation']==law]
        data[law+'_rejected'] = dict(states=sum(r['rejected_snapshot'] for r in rows),
                cap=sum(r['cap'] for r in rows if r['rejected_snapshot']))
        rows = [r for r in rows if not r['rejected_snapshot']]
        total = sum(r['count'] for r in rows)
        cap = sum(r['cap'] for r in rows)
        data[law] = dict(states=len(rows),elements=total,cap=cap,rate=cap/total,
                         nonpositive=sum(r['nonpositive'] for r in rows),
                         R_histogram={str(k):sum(r['R_histogram'].get(str(k),0) for r in rows) for k in range(1,13)})
        print(law,data[law])
    save(folder/'polar_audit.json',data)
if __name__=='__main__':
    main(Path(sys.argv[1]))
