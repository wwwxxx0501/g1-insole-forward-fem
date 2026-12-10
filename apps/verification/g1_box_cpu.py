"""Independent full G1 F-bar + same rounded-Box contact reference (no FR3 scale)."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'apps/verification'))
from fr3_cpu import assemble
p=argparse.ArgumentParser();p.add_argument('--input',required=True);a=p.parse_args();folder=Path(a.input)
record=json.loads((folder/'metrics.json').read_text());state=np.load(folder/'final.npz');grid=np.load(ROOT/'profiles/g1/compact_Z4B.npz')
X,T,mat,faces=[grid[k] for k in ('nodes','cells','material','top')];fixed=np.zeros(len(X),bool);fixed[grid['fixed']]=True
if record['kind']!='box':raise SystemExit('same rounded Box only')
half=np.asarray(record['actual_box_half_mm'],dtype=float)
if record['case']=='step' and abs(2*half[2]-record['height_mm'])>1e-9:raise ValueError('actual/requested step height mismatch')
cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text());rows=[]
for j in (0,1):
 mx,l2,J,F=assemble(X,T,fixed,mat,faces,state['rule'][j],state['u'][j],state['previous'][j],state['pose'][j],state['prior'][j],np.zeros_like(X),1.,cal,dt_s=.001,box_half=half,box_edge=.5)
 # This controlled Box fixture has zero terrain angle and a downward PCB z axis.
 A=np.diag([1.,-1.,-1.]);world=A@F;df=float(np.linalg.norm(world-state['wrench'][j,:3]))
 rows.append(dict(side=j,max_N=float(mx),L2_N=float(l2),min_J=float(J),force_world_N=world.tolist(),published_force_diff_N=df,passed=bool(mx<=.003 and df<1e-9 and J>0)))
report=dict(rows=rows,pass_all=all(r['passed'] for r in rows),scope='same actual G1 cells and rounded Box dimensions; generic independent material/contact assembler with scale=1, NOT FR3 equivalent modulus',box_half_mm=half.tolist(),radius_mm=.5,anchor_policy='per-session G1 offsets initialized zero; production commit updates offsets only for chips==9',sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'apps/verification/fr3_cpu.py',folder/'final.npz',folder/'metrics.json',ROOT/'profiles/g1/compact_Z4B.npz',ROOT/'configs/calibrated_shared_material.json']})
(folder/'independent_box_cpu.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
sys.exit(0 if report['pass_all'] else 2)

