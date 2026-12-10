"""Historical mechanics reassembly, evaluated at the exported displacement in SI."""
import argparse, inspect, json, hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
import symmetric_mesh as hist
def verify(head, path):
    f=hist.model().mechanics
    base=hist.ref.geometry(head)
    f._set_quadrature(2,base)
    a=np.load(path)
    g=replace(base,depth=base.depth+float(a['travel_m']))
    E,r,F,pen,D,_=f._objective(a['q'],g)
    j=np.linalg.det(D)
    source=Path(inspect.getfile(f._objective))
    return dict(max_node_N=float(np.linalg.norm(r.reshape(-1,3),axis=1).max()),l2_N=float(np.linalg.norm(r)),force_N=F.tolist(),min_J=float(j.min()),energy_J=float(E),reassembly=str(source),reassembly_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('head');p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    row=verify(a.head,a.input)
    a.output.write_text(json.dumps(row,indent=2))
    print(row)
    assert row['max_node_N']<=3e-4 and row['min_J']>0

