from pathlib import Path
import numpy as np,json
src=Path('profiles/g1/compact_Z4B.npz');z=np.load(src);data={k:z[k] for k in z.files};X=data['nodes'];T=data['cells'];n=len(X)//6
assert all(np.array_equal(X[:n,:2],X[k*n:(k+1)*n,:2]) for k in range(6))
patches=len(T)//6//5;xy=X[:n,:2]
def area(t):
 a=xy[t];return abs(np.cross(a[1]-a[0],a[2]-a[0]))/2
def quality(t):
 a=xy[t];e=[np.sum((a[i]-a[j])**2) for i,j in [(0,1),(1,2),(2,0)]]
 return 4*np.sqrt(3)*area(t)/sum(e)
triangles=[];changed=[]
for p in range(patches):
 pair=T[6*p:6*p+6]%n
 old=[np.unique(pair[:3]),np.unique(pair[3:])]
 assert all(len(t)==3 for t in old)
 nodes=np.unique(pair)
 assert len(nodes)==4
 c=xy[nodes].mean(0);nodes=nodes[np.argsort(np.arctan2(*(xy[nodes]-c).T[::-1]))]
 choices=[[nodes[[0,1,2]],nodes[[0,2,3]]],[nodes[[0,1,3]],nodes[[1,2,3]]]]
 oldarea=sum(area(t) for t in old);oldq=min(quality(t) for t in old)
 bottom=X[nodes]
 planar=abs(np.linalg.det(bottom[1:]-bottom[:1]))<1e-10
 best=old
 for pair_alt in choices:
  if planar and abs(sum(area(t) for t in pair_alt)-oldarea)<1e-9 and min(quality(t) for t in pair_alt)>min(quality(t) for t in best)+1e-9:
   best=pair_alt
 if min(quality(t) for t in best)>oldq+1e-9:changed.append(dict(patch=p,old_q=float(oldq),new_q=float(min(quality(t) for t in best))))
 triangles.extend([np.sort(t) for t in best])
base=np.array(triangles)
cells=[];materials=[]
for layer in range(5):
 for pair in base.reshape(-1,2,3):
  for a,b,c in pair:
   lo=np.array([a,b,c])+layer*n;hi=lo+n
   cells.extend([[lo[0],lo[1],lo[2],hi[2]],[lo[0],lo[1],hi[1],hi[2]],[lo[0],hi[0],hi[1],hi[2]]])
  materials.extend([int(layer==4)]*6)
cells=np.array(cells,'i');V=np.linalg.det(X[cells[:,1:]]-X[cells[:,:1]])/6
neg=V<0;cells[neg,1],cells[neg,2]=cells[neg,2].copy(),cells[neg,1].copy()
def volumes(T):return np.linalg.det(X[T[:,1:]]-X[T[:,:1]])/6
oldv=volumes(T);newv=volumes(cells)
assert (newv>0).all()
assert np.allclose([newv[np.array(materials)==i].sum() for i in [0,1]],[oldv[data['material']==i].sum() for i in [0,1]],atol=1e-7,rtol=0)
data['cells']=cells;data['top']=base+5*n;data['material']=np.array(materials,data['material'].dtype)
dest=Path('profiles/g1/candidates/compact_Z4B_diagfix.npz');dest.parent.mkdir(exist_ok=True)
np.savez_compressed(dest,**data)
def qt(c):
 v=volumes(c);l=np.max([np.linalg.norm(X[c[:,a]]-X[c[:,b]],axis=1) for a,b in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]],axis=0)
 return 6*np.sqrt(2)*v/l**3
qold=qt(T);qnew=qt(cells)
report=dict(nodes=len(X),free_dof=3*(len(X)-len(data['fixed'])),tet=len(cells),flipped_macrofaces=len(changed),q_old_min=float(qold.min()),q_new_min=float(qnew.min()),critical_patch79_old=float(qold[79*6:80*6].min()),critical_patch79_new=float(qnew[79*6:80*6].min()),film_volume_mm3=float(newv[np.array(materials)==1].sum()),basal_nodes_unchanged=True,all_coordinates_unchanged=True,changed=changed)
Path('deliverables/final_release/waveE_fix_20261209/diagnostics/mesh_diagfix.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='changed'})
