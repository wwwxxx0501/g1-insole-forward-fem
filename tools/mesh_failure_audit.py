"""Offline geometry-only sampling-blindness witnesses on a saved failed state.
Does not claim the saved state is the first rejected trial or an equilibrium.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,trimesh
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--name',required=True);p.add_argument('--state');a=p.parse_args()
folder=Path(a.input);meta=json.loads((folder/(a.name+'.json')).read_text())
files=sorted(folder.glob(a.name+'_failed_f*.npz'))
state=Path(a.state) if a.state else files[-1]
z=np.load(state)
sys.path.insert(0,str(R/'apps/verification'))
from scene_assets import relocated_scene
import mujoco as mj
mj.mj_loadPluginLibrary(str(R/'build/libtactile_mujoco.so'))
m=mj.MjModel.from_xml_string(relocated_scene(folder/(a.name+'.xml')))
g=m.geom('object_visual').id;asset=m.geom_dataid[g];va=m.mesh_vertadr[asset];nv=m.mesh_vertnum[asset];fa=m.mesh_faceadr[asset];nf=m.mesh_facenum[asset]
target=trimesh.Trimesh(1000*np.asarray(m.mesh_vert[va:va+nv],float),m.mesh_face[fa:fa+nf],process=False)
fem=np.load(R/'profiles/fr3/h1.4_z4f1.npz');X=fem['xyz_mm'];T=fem['tet']
import itertools
faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)])
faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
reports=[]
for side in (0,1):
 pose=z['pose'][side];Q=pose[:9].reshape(3,3);skinX=(X+z['u'][side]-pose[9:])@Q.T
 skin=trimesh.Trimesh(skinX,faces,process=False)
 points=[];ds=[];ids=[]
 for start in range(0,len(target.vertices),256):
  near,d,idx=trimesh.proximity.closest_point(skin,target.vertices[start:start+256]);points.extend(near);ds.extend(d);ids.extend(idx)
 points=np.asarray(points);ds=np.asarray(ds);ids=np.asarray(ids)
 order=np.argsort(ds);witness=[]
 for vertex in order[:80]:
  f=int(ids[vertex]);w=z['rule'][side,f,::8];active=w[:,3]>0.
  sample=w[active,:3]@skinX[faces[f]]
  _,distance,_=trimesh.proximity.closest_point(target,sample)
  bary=trimesh.triangles.points_to_barycentric(skin.triangles[f:f+1],points[vertex:vertex+1])[0]
  item=dict(face=f,object_vertex=int(vertex),skin_witness_bary=bary.tolist(),vertex_to_face_mm=float(ds[vertex]),min_existing_quadrature_distance_mm=float(distance.min()),all_existing_samples_outside_barrier=bool(distance.min()>=.005),geometry_only_blind_witness=bool(ds[vertex]<.00125 and distance.min()>=.005))
  witness.append(item)
 reports.append(dict(side=side,nearest=witness[:8],blind_witnesses=[v for v in witness if v['geometry_only_blind_witness']],note='only mesh-vertex/skin-face witnesses searched; edge-edge minima may be smaller; absence is not proof of adequate sampling'))
out=dict(scope='offline same saved original geometry; failed state may follow recovery/rollback; unsigned geometric distances, not force-equilibrium verification or first-invalid event',rows=reports,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [state,folder/(a.name+'.json'),folder/(a.name+'.xml'),R/'profiles/fr3/h1.4_z4f1.npz']})
(folder/'geometry_failure_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

