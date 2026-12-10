"""Replay the frozen conditional graph; persist all measurements before advancing."""
import json, os, sys, time, signal
from pathlib import Path
import cupy as cp
import numpy as np
from wavesolve import build

outdir=Path(os.environ["root_out"])
def dump(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)
def probe(head):
    stream=cp.cuda.get_current_stream()
    v=build(head,"B")
    m=v["m"]
    pins=lambda n: np.frombuffer(cp.cuda.alloc_pinned_memory(8*n),dtype=np.float64,count=n)
    inp, out=pins(2),pins(v["pay"].size)
    events=[cp.cuda.Event() for _ in range(4)]
    def reset():
        q=np.load(Path(os.environ["WAVE"])/"fr_universal_sym"/f"ref_0_{head}_0.npz")["q"]
        v["q"][:]=cp.asarray(q)
        v["delta"][:]=v["q"]-m.prevseed
        m.center[2]=m.cz
        v["prevtravel"].fill(70e-6)
        stream.synchronize()
    def step(target):
        start=time.perf_counter_ns()
        inp[:]=[m.cz-target*1e-6,1]
        a,b,c,d=events
        a.record(stream)
        cp.cuda.runtime.memcpyAsync(v["wire"].data.ptr,inp.ctypes.data,inp.nbytes,1,stream.ptr)
        b.record(stream)
        v["gr"].launch(stream)
        c.record(stream)
        cp.cuda.runtime.memcpyAsync(out.ctypes.data,v["pay"].data.ptr,out.nbytes,2,stream.ptr)
        d.record(stream)
        d.synchronize()
        wall=(time.perf_counter_ns()-start)*1e-6
        J,gap,dt,r,n,good,bad,nf,k,bt=out[-10:]
        return dict(target_um=target,wall_ms=wall,gpu_ms=cp.cuda.get_elapsed_time(a,d),compute_ms=cp.cuda.get_elapsed_time(b,c),h2d_ms=cp.cuda.get_elapsed_time(a,b),d2h_ms=cp.cuda.get_elapsed_time(c,d),max_node_N=r,min_J=J,min_triangle_d_m=dt,min_gap_m=gap,newton=int(n),krylov=int(k),force_N=out[:3].tolist(),hall_T=out[3:-10].tolist(),ok=bool(good and not bad and np.isfinite(out).all() and J>0 and dt>0 and gap>0 and r<=3e-4))
    geometry=dict(head=head,geo=m.meta["geo"],preload_center_m=[*m.center[:2].get().tolist(),m.cz],first70_center_z_m=m.cz-70e-6)
    reset()
    for i in (0,1):
        row=step(70) if i else None
        np.savez(outdir/f"{head}_q{i}.npz",q=v["q"].get(),travel_m=i*70e-6)
        if row: geometry["first70"]=row
    dump(outdir/f"{head}_input.json",geometry)
    for delta in [2,5,10,20]:
        reset()
        rows=[]
        for i in range(1,51):
            signal.alarm(180)
            row=step(delta*i)
            signal.alarm(0)
            rows.append(row)
            dump(outdir/f"p0_{head}_{delta}.json",rows)
            if not row["ok"]: break
        print(head,delta,len(rows),sum(not r["ok"] for r in rows),flush=True)
if __name__=="__main__":
    with cp.cuda.Stream(non_blocking=True): probe(sys.argv[1])

