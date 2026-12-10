"""P3 actual MuJoCo hole passage and explicit environment decomposition audit."""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'apps/verification')]
import mujoco as mj
from mesh_numpy_reference import MeshReference
def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 cells={(x,y) for x in (-1,0,1) for y in (-1,0,1) if (x,y)!=(0,0)}
 xyz=[];tris=[];lookup={}
 def vi(p):
  p=tuple(p)
  if p not in lookup:lookup[p]=len(xyz);xyz.append(p)
  return lookup[p]
 # Grid coordinates -9,-3,3,9 mm; thickness 2 mm.
 for x,y in sorted(cells):
  lo=np.array([6*x-3,6*y-3,-1]);hi=lo+[6,6,2]
  for a in range(3):
   b,c=(a+1)%3,(a+2)%3
   for s in (-1,1):
    neighbor=[x,y]
    if a<2:
     neighbor[a]+=s
     if tuple(neighbor) in cells:continue
    ids=[]
    for u,v in ((0,0),(1,0),(1,1),(0,1)):
     p=lo.copy();p[a]=hi[a] if s>0 else lo[a];p[b]=hi[b] if u else lo[b];p[c]=hi[c] if v else lo[c]
     ids.append(vi(p))
    tris.extend([ids[:3],[ids[0],ids[2],ids[3]]] if s>0 else [[ids[0],ids[2],ids[1]],[ids[0],ids[3],ids[2]]])
 X=np.asarray(xyz,float);T=np.asarray(tris);ref=MeshReference(X,T)
 hole=np.array([[0,0,z] for z in np.linspace(-4,4,33)])
 no_pairs=all(not p for p in ref.pairs(hole))
 pts=X[T];volume=abs(np.einsum('ij,ij->i',pts[:,0],np.cross(pts[:,1],pts[:,2])).sum()/6)
 hull=ConvexHull(X);results=[]
 for policy in ('convex_hull_proxy','exact_convex_decomposition'):
  mesh='<mesh name="original" vertex="'+' '.join(map(str,(X*.001).ravel()))+'" face="'+' '.join(map(str,T.ravel()))+'"/>'
  geoms='<geom type="mesh" mesh="original" contype="1" conaffinity="1"/>' if policy=='convex_hull_proxy' else ''.join('<geom type="box" pos="%g %g 0" size=".003 .003 .001"/>'%(x*.006,y*.006) for x,y in sorted(cells))
  xml='<mujoco><option timestep=".0001"/><default><geom solref=".001 1" solimp=".99 .99 .001"/></default><asset>'+mesh+'</asset><worldbody><body>'+geoms+'</body><body pos="0 0 .01"><freejoint/><geom type="sphere" size=".001" mass=".01"/></body></worldbody></mujoco>'
  model=mj.MjModel.from_xml_string(xml);data=mj.MjData(model);contacts=0
  for k in range(1500):mj.mj_step(model,data);contacts+=data.ncon
  path=out/(policy+'.xml');path.write_text(xml)
  results.append(dict(policy=policy,env_collision_proxy=policy=='convex_hull_proxy',sphere_final_z_mm=float(data.qpos[2]*1000),contact_observations=contacts,hole_blocked=bool(data.qpos[2]>0),body_inertia_kgm2=model.body_inertia[-1].tolist(),scene_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 result=dict(scope='closed original ring triangles for tactile; exact nonoverlapping 8-box decomposition for environment (no approximate decomposition)',mesh_volume_mm3=volume,hull_volume_mm3=float(hull.volume),hull_volume_ratio=float(hull.volume/volume),decomposed_volume_mm3=8*6*6*2,bbox_difference_mm=0.,deepest_cavity_mm=3.,tactile_hole_zero_contact_pairs=no_pairs,rows=results,pass_all=bool(no_pairs and results[0]['hole_blocked'] and not results[1]['hole_blocked']),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/'environment.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 return 0 if result['pass_all'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);sys.exit(run(p.parse_args().output))

