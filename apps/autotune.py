"""GPU-specific tuning on real paired solves. No changes to the model or tolerance."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20
OPTIONS = {
    "reference": {"TACTILE_PAIRED_METRICS":"0", "TACTILE_STREAM_CHECKPOINT":"1"},
    "paired": {"TACTILE_PAIRED_METRICS":"1", "TACTILE_STREAM_CHECKPOINT":"1"},
    "serial": {"TACTILE_PAIRED_METRICS":"1", "TACTILE_STREAM_CHECKPOINT":"1",
               "TACTILE_SERIAL_PAD_SOLVES":"1"},
}

def atomic_json(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,mode='w') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
    os.replace(f.name,path)

def device(bench=False):
    import cupy as cp
    rt=cp.cuda.runtime
    p=rt.getDeviceProperties(rt.getDevice())
    free,total=rt.memGetInfo()
    d=dict(name=p['name'].decode(),uuid=bytes(p['uuid']).hex(),sm=10*p['major']+p['minor'],
           multiprocessors=p['multiProcessorCount'],driver=rt.driverGetVersion(),
           runtime=rt.runtimeGetVersion(),cupy=cp.__version__,total_mib=total//MIB,free_mib=free//MIB)
    if bench:
        if free < 512*MIB:raise RuntimeError('Less than 512 MiB free before GPU probe')
        a=cp.ones(16*MIB,dtype=cp.float32)
        b=cp.empty_like(a)
        def measure(f):
            f()
            x,y=cp.cuda.Event(),cp.cuda.Event()
            x.record()
            for _ in range(12):f()
            y.record();y.synchronize()
            return cp.cuda.get_elapsed_time(x,y)/12000.
        d['copy_GBs']=round(a.nbytes*2/measure(lambda:cp.copyto(b,a))/1e9,2)
        # FP64 GEMM is a compute probe, not a prediction of solver throughput.
        x=cp.ones((1024,1024),dtype='d')
        y=cp.empty_like(x)
        d['fp64_GFLOPs']=round(2*1024**3/measure(lambda:cp.matmul(x,x,out=y))/1e9,2)
        del a,b,x,y
        cp.get_default_memory_pool().free_all_blocks()
    return d

def identity(device_info,family):
    h=hashlib.sha256()
    h.update(json.dumps({k:v for k,v in device_info.items() if k not in
                         ('free_mib','copy_GBs','fp64_GFLOPs')},sort_keys=True).encode())
    if family=='fr3':
        for file in ('scenes/fr3/fr3_v12a_dynamic.xml','adapters/python/fr3_mount.py'):
            h.update((ROOT/file).read_bytes())
    for file in ('build/libtactile_mujoco.so','build/libtactile_sim.so','configs/default_runtime.json',
                 'apps/performance.py','adapters/python/unified.py','apps/grasp_path.py',
                 'configs/calibrated_shared_material.json','configs/'+('fr3_v11_sensor_cal.json' if family=='fr3' else 'g1_insole_sensor_cal.json'),'apps/autotune.py',
                 'apps/fr3_grasp.py' if family=='fr3' else 'apps/g1_walk.py'):
        h.update((ROOT/file).read_bytes())
    return ROOT/'cache'/'autotune'/(family+'-'+h.hexdigest()[:24]+'.json')

@contextlib.contextmanager
def exclusive(uuid):
    lock=ROOT/'cache'/'autotune'/(uuid+'.lock')
    lock.parent.mkdir(exist_ok=True,parents=True)
    with lock.open('a') as file:
        try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('GPU calibration already running')
        yield

def memory_plan(d,peak_mib=0):
    # Native solver allocations are outside CuPy. This is a reserve, not a CUDA hard cap.
    reserve=int(os.getenv('TACTILE_RESERVE_MIB',max(768,round(.12*d['total_mib']))))
    budget=min(d['free_mib']-reserve,int(os.getenv('TACTILE_BUDGET_MIB',d['total_mib'])))
    if reserve<0 or budget<max(512,peak_mib*1.10):
        raise RuntimeError(f'Insufficient VRAM: {budget} MiB available after reserve, measured {peak_mib} MiB')
    # cuDSS block pools allocate lazily. Do not reduce the validated lower bound.
    trim=budget<max(4096,peak_mib*2)
    pool=128 if trim else (512 if budget>=20000 else 256)
    return dict(budget_mib=budget,reserve_mib=reserve,trim=trim,factor_pool_mib=pool)

def fingerprint(rows,family):
    h=hashlib.sha256()
    keys=(['wrench','Hall_uT','payload_motion_mm','relative_mm','max_N','min_d_mm','min_J']
          if family=='fr3' else ['wrenches','Hall_224_T','joint_qpos','check'])
    for row in rows:
        for k in keys+['min_J_fp64','max_J','macro_ratio_max']:
            a=np.asarray(row[k],dtype='<f8')
            if not np.isfinite(a).all():raise ValueError('nonfinite '+k)
            h.update(a.tobytes())
    return h.hexdigest()

def trial(family,name,steps,folder,plan):
    env=os.environ.copy()
    for k in set().union(*OPTIONS.values()):env.pop(k,None)
    env.update(OPTIONS[name],TACTILE_TUNING='1',TACTILE_POOL_TRIM=str(int(plan['trim'])))
    env.setdefault("TACTILE_FACTOR_MIB",str(plan["factor_pool_mib"]))
    command=(['apps/fr3_grasp.py','smoke',str(steps),'--mesh-file','tests/assets/stl/cylinder256.stl',
              '--mesh-half-mm','5','5','31.25','--mass-kg','0.05']
             if family=='fr3' else ['apps/g1_walk.py','walk',str(steps)])
    folder.mkdir(parents=True)
    free=device()['free_mib']
    with (folder/'trial.log').open('w') as log:
        p=subprocess.run([sys.executable,*command,'--output',str(folder)],cwd=ROOT,env=env,
                         stdout=log,stderr=subprocess.STDOUT,timeout=max(160,steps))
    # A short contact probe cannot meet the >=1s lift score. Require all physical steps.
    path=next(folder.glob('smoke_*calibrated.json' if family=='fr3' else 'walk_*calibrated_*.json'))
    r=json.loads(path.read_text())
    if (not r['complete'] or r.get('failure') or len(r['rows'])!=steps or
            p.returncode not in ((0,2) if family=='fr3' else (0,))):
        raise RuntimeError(r.get('error','incomplete candidate'))
    perf=r['performance'];ms=perf['step_ms'][max(5,steps//5):]
    peak=max(0,free-perf['min_free_bytes']//MIB)
    if peak*1.10>plan['budget_mib']:raise RuntimeError('VRAM budget exceeded')
    return dict(candidate=name,median=float(np.median(ms)),p95=float(np.percentile(ms,95)),
                mean=float(np.mean(ms)),peak_mib=peak,hash=fingerprint(r['rows'],family))

def select(runs):
    first=runs[0]
    if 'hash' not in first:raise RuntimeError('Reference solve failed: '+str(first))
    valid={}
    for r in runs:
        if r.get('hash')!=first['hash']:
            r['rejected']=r.get('error','numerical mismatch')
        else:valid.setdefault(r['candidate'],[]).append(.65*r['mean']+.35*r['p95'])
    scores={k:float(np.median(v)) for k,v in valid.items()
            if len(v)==sum(x['candidate']==k for x in runs)}
    if 'reference' not in scores:raise RuntimeError('Unstable reference; tuning not applied')
    return min(scores,key=scores.get),scores

def tune(family,force=False,steps=64,repeat=2):
    if family not in ('fr3','g1') or not 32<=steps<=500 or not 1<=repeat<=5:raise ValueError('invalid trial')
    d=device();path=identity(d,family)
    with exclusive(d['uuid']):
        if path.exists() and not force:
            try:
                cached=json.loads(path.read_text())
                if cached['chosen'] in OPTIONS and cached['profile']==path.name and cached['family']==family:
                    memory_plan(d,cached['peak_mib'])
                    return cached
            except (KeyError,TypeError,ValueError):
                pass
        plan=memory_plan(d)
        d=device(True)
        names=['reference','paired']
        if family=='fr3':names.append('serial')
        dest=ROOT/'runs'/'autotune'/str(time.time_ns())
        runs=[]
        for i in range(repeat):
            for name in (names if i%2==0 else names[::-1]):
                print('Trial',i+1,name,flush=True)
                try:r=trial(family,name,steps,dest/f'{i}_{name}',plan)
                except Exception as e:r=dict(candidate=name,error=repr(e))
                runs.append(r)
                atomic_json(dest/'trials.json',runs)
                if len(runs)==1 and 'error' in r:raise RuntimeError(str(r))
        chosen,scores=select(runs)
        result=dict(family=family,device=d,memory=plan,chosen=chosen,scores_ms=scores,
                    peak_mib=max(r['peak_mib'] for r in runs if r['candidate']==chosen),steps=steps,trials=runs,
                    evidence=str(dest),profile=path.name)
        atomic_json(path,result)
        atomic_json(dest/'selected.json',result)
        return result

def apply_cached(family):
    if os.getenv('TACTILE_TUNING')=='1' or os.getenv('TACTILE_AUTOTUNE')=='0':return
    d=device();path=identity(d,family)
    if not path.exists():
        print(f'No matching {family} profile. Running GPU calibration once.',flush=True)
    profile=tune(family)
    opts=OPTIONS[profile['chosen']]
    plan=memory_plan(device(),profile['peak_mib'])
    for k,v in opts.items():os.environ.setdefault(k,v)
    os.environ.setdefault('TACTILE_POOL_TRIM',str(int(plan['trim'])))
    os.environ.setdefault('TACTILE_FACTOR_MIB',str(plan['factor_pool_mib']))
    os.environ['TACTILE_PROFILE']=path.name
    print('GPU profile',family,profile['chosen'],plan,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('family',choices=['fr3','g1','all','info'])
    p.add_argument('--force',action='store_true')
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--repeat',type=int,default=2)
    a=p.parse_args()
    if a.family=='info':print(json.dumps(device(True),indent=2))
    else:
        for f in (['fr3','g1'] if a.family=='all' else [a.family]):
            print(json.dumps(tune(f,a.force,a.steps,a.repeat),indent=2))
