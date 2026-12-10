"""Reproduce selected, same-DOF diagonal changes without moving any coordinate."""
from pathlib import Path
import argparse,numpy as np,json
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('profiles/g1/compact_Z4B.npz'));p.add_argument('--flipped',type=Path,default=Path('profiles/g1/candidates/compact_Z4B_diagfix.npz'));p.add_argument('--patches',default='79,3367,3607');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError('Do not overwrite an archived candidate')
data=dict(np.load(a.base));candidate=dict(np.load(a.flipped));patches=[int(x) for x in a.patches.split(',')];count=len(data['cells'])//30
for layer in range(5):
 for patch in patches:data['cells'][(layer*count+patch)*6:(layer*count+patch+1)*6]=candidate['cells'][(layer*count+patch)*6:(layer*count+patch+1)*6]
for patch in patches:data['top'][2*patch:2*patch+2]=candidate['top'][2*patch:2*patch+2]
X=data['nodes'];T=data['cells'];v=np.linalg.det(X[T[:,1:]]-X[T[:,:1]])/6
assert (v>0).all()
faces=np.sort(np.concatenate([T[:,i] for i in [[0,1,2],[0,1,3],[0,2,3],[1,2,3]]]),axis=1);_,n=np.unique(faces,axis=0,return_counts=True);assert n.max()==2
a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**data)
print(json.dumps(dict(patches=patches,coordinates_unchanged=True,free_dof=3*(len(X)-len(data['fixed'])),tetrahedra_modified=len(patches)*30)))
