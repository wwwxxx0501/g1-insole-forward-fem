"""Check independent CPU AABB rejection against its retained exhaustive path."""
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'apps/verification')]
import mujoco as mj
from mesh_numpy_reference import MeshReference
def run(a):
 model=mj.MjModel.from_xml_path(a.scene);mid=0;va=model.mesh_vertadr[mid];fa=model.mesh_faceadr[mid]
 X=1000*np.asarray(model.mesh_vert[va:va+model.mesh_vertnum[mid]],float);T=model.mesh_face[fa:fa+model.mesh_facenum[mid]]
 rng=np.random.default_rng(20261210);fast=MeshReference(X,T);slow=MeshReference(X,T,candidate_filter=False)
 p=X[T];norm=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);norm/=np.linalg.norm(norm,axis=1)[:,None]
 indices=rng.integers(len(T),size=500);b=rng.dirichlet([1,1,1],size=500);points=(p[indices]*b[:,:,None]).sum(1)+norm[indices]*rng.uniform(.000001,.004999,(500,1))
 v,w=fast.pairs(points),slow.pairs(points);error=0.
 for first,second in zip(v,w):
  if [i[0] for i in first]!=[i[0] for i in second]:raise ValueError('candidate filter changed feature keys')
  for x,y in zip(first,second):error=max(error,abs(x[1][0]-y[1][0]),float(np.linalg.norm(x[1][1]-y[1][1])))
 if error!=0:raise ValueError('candidate filter changed physical query')
 z=dict(points=500,max_difference=error,passed=True,scope='independent CPU reference only; conservative AABB rejection vs retained exhaustive enumeration',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'apps/verification/mesh_numpy_reference.py']})
 Path(a.output).write_text(json.dumps(z,indent=2));print(json.dumps(z))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--output',required=True);run(p.parse_args())

