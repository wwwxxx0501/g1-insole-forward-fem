"""Extend the existing CPU material/contact reassembly to saved sphere/cylinder quadrature."""
from pathlib import Path
import sys,json,itertools
import numpy as np
from fr3_cpu import assemble
ROOT=Path(__file__).resolve().parents[2];out=ROOT/'deliverables/final_release/waveE'
cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text());scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
with np.load(ROOT/'profiles/fr3/h1.4_z4f1.npz') as z:
 X=z['xyz_mm'];T=z['tet'];fixed=z['fixed'];mat=z['mat'];faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)])
 faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
result=[]
for task in ('sphere','cylinder'):
 base=out/f'{task}_1000_calibrated.json';record=json.loads(base.read_text())
 for p in sorted(out.glob(task+'_1000_calibrated_f*.npz')):
  frame=int(p.stem.rsplit('_f',1)[1]);raw=record['rows'][frame];wrench=np.array(raw['wrench'])
  with np.load(p) as z:
   for side in (0,1):
    try:
     mx,l2,J,F=assemble(X,T,fixed,mat,faces,z['rule'][side],z['u'][side],z['previous'][side],z['pose'][side],z['prior'][side],z['anchor'][side],scale,cal,geometry=(task,5.,10.))
     diff=float(np.linalg.norm(F-wrench[side,:3]))
     row=dict(task=task,frame=frame,side=side,max_N=float(mx),L2_N=float(l2),min_J=float(J),published_force_diff_N=diff,online_pass=bool(mx<=.001 and diff<1e-9 and J>0))
    except Exception as e:row=dict(task=task,frame=frame,side=side,error=repr(e),online_pass=False)
    result.append(row)
(out/'primitive_cpu.json').write_text(json.dumps(result,indent=2))
print(result)
