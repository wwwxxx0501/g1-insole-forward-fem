"""Offline original mjModel mesh vs native hull/inertia audit. Never repairs by hull."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[1]
import mujoco as mj
def audit(model,geom,mass):
 g=model.geom(geom).id;mid=int(model.geom_dataid[g])
 if int(model.geom_type[g])!=7:raise ValueError('mesh geom required')
 va,nv,fa,nf=[int(a[mid]) for a in (model.mesh_vertadr,model.mesh_vertnum,model.mesh_faceadr,model.mesh_facenum)]
 X=np.array(model.mesh_vert[va:va+nv],float);T=np.array(model.mesh_face[fa:fa+nf],int)
 p=X[T];v=np.einsum('fi,fi->f',p[:,0],np.cross(p[:,1],p[:,2]))/6
 volume=v.sum();sign=1 if volume>0 else -1;v*=sign;volume*=sign
 if volume<=0:raise ValueError('zero mesh volume')
 c=np.einsum('f,fi->i',v,p.sum(1))/4/volume
 sums=p.sum(1)
 Q=np.einsum('f,fi,fj->ij',v,sums,sums)/20
 for k in range(3):Q+=np.einsum('f,fi,fj->ij',v,p[:,k],p[:,k])/20
 Q=Q*mass/volume-mass*np.outer(c,c)
 I=np.eye(3)*np.trace(Q)-Q
 hull=ConvexHull(X)
 body=int(model.geom_bodyid[g])
 return dict(original_vertices=nv,original_triangles=nf,geometry_source='compiled mjModel original triangles; scale applied exactly once',
  original_volume_mm3=float(volume*1e9),hull_volume_mm3=float(hull.volume*1e9),hull_volume_ratio=float(hull.volume/volume),
  original_com_compiled_local_mm=(c*1000).tolist(),original_inertia_tensor_kgm2=I.tolist(),
  original_principal_inertia_kgm2=np.linalg.eigvalsh(I).tolist(),mj_body_inertia_kgm2=model.body_inertia[body].tolist(),
  input_scale_metadata=model.mesh_scale[mid].tolist(),bbox_extent_mm=(np.ptp(X,axis=0)*1000).tolist(),
  note='For nonconvex geometry, explicit inertial and separately audited convex environment decomposition are required. No automatic decimation, hole filling or material change.',
  hole_closed_by_hull='UNKNOWN without explicit cavity probes; do not infer false from volume alone')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--geom',default='object_native');p.add_argument('--mass',type=float,required=True);p.add_argument('--output',required=True)
 a=p.parse_args();mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));m=mj.MjModel.from_xml_path(a.scene)
 z=audit(m,a.geom,a.mass);z['provenance']={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scene_sha256':hashlib.sha256(Path(a.scene).read_bytes()).hexdigest()}
 Path(a.output).write_text(json.dumps(z,indent=2));print(json.dumps(z),flush=True)

