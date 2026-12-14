"""50 Hz state capture only. Rendering is deliberately absent from simulation."""
import numpy as np,os
from pathlib import Path
class VideoTrace:
 def __init__(self,path,scene,family,dt_s=.001):self.stride=max(1,round(.02/dt_s));self.path=Path(path);self.scene=str(scene);self.family=family;self.samples=[];self.surface_pair=None;self.surface_samples=[]
 def bind_surface(self,pair):
  if os.getenv('TACTILE_CAPTURE_SKIN')=='1':self.surface_pair=pair
 def capture_surface(self,data,wrench):
  pair=self.surface_pair;vertices=[];forces=[];pressure=[];closure=[];valid=[]
  for side,p in enumerate(pair.pads):
   with p.stream:
    ids=p.surface_index_gpu
    local=p.X[p.surface_vertex_ids]+p.q[ids].get()
    primitive=getattr(p,'surface_primitive_force_buffer',None)
    if getattr(p,'mesh_pure_ipc',False):
     if primitive is None:raise RuntimeError('missing pure primitive recording buffer')
     f=primitive.sum(1)
    else:
     f=p.surface_force_buffer.reshape(len(p.faces),-1,3).sum(1)
     f=__import__('cupy').where((p.surface_gap_buffer<=.005+1e-9)[:,None],f,0.)
     if primitive is not None:f=f+primitive.sum(1)
    f=f.get()
   site=pair.model.site(('left','right')[side]+('_face' if self.family=='fr3' else '_insole_pcb')).id
   R=data.site_xmat[site].reshape(3,3).copy();origin=data.site_xpos[site]-(.0074*R[:,2] if self.family=='fr3' else 0.)
   world=.001*local@R.T+origin;world_f=f@R.T
   expected=np.asarray(wrench)[side,:3]
   error=float(np.linalg.norm(f.sum(0)-expected) if self.family=='fr3' else np.linalg.norm(world_f.sum(0)-expected))
   tri=p.surface_triangles;cross=np.cross(world[tri[:,1]]-world[tri[:,0]],world[tri[:,2]]-world[tri[:,0]])
   area=.5*np.linalg.norm(cross,axis=1);normal=cross/np.maximum(2*area[:,None],1e-30)
   normal*=np.where(normal@R[:,2]<0,-1.,1.)[:,None]
   load=np.maximum(0.,-np.einsum('ij,ij->i',world_f,normal))
   pressure.append((load/np.maximum(area,1e-30)/1000.).astype('f'))
   vertices.append(world.astype('f'));forces.append(world_f);closure.append(error);valid.append(bool(np.isfinite(world_f).all() and error<1e-7))
  self.surface_samples.append(dict(vertices=vertices,forces=forces,pressure=pressure,closure=closure,valid=valid))
 def add(self,step,data,wrench,hall_uT,**hud):
  if step%self.stride:return
  self.samples.append(dict(step=int(step),time_s=float(data.time),qpos=data.qpos.copy(),wrench=np.asarray(wrench).copy(),Hall_uT=np.asarray(hall_uT).reshape(-1,3).copy(),**hud))
  if self.surface_pair is not None:self.capture_surface(data,wrench)
 def save(self,complete=False):
  keys=('step','time_s','qpos','wrench','Hall_uT')
  values={k:np.array([r[k] for r in self.samples]) for k in keys}
  import json
  values.update(scene_xml=self.scene,family=self.family,complete=bool(complete),hud_json=json.dumps([{k:v for k,v in r.items() if k not in keys} for r in self.samples]))
  if self.surface_samples:
   values.update(skin_nodes_world_m=np.asarray([a['vertices'] for a in self.surface_samples]),
       skin_face_force_world_N=np.asarray([a['forces'] for a in self.surface_samples]),
       skin_pressure_kPa=np.asarray([a['pressure'] for a in self.surface_samples]),
       skin_force_closure_N=np.asarray([a['closure'] for a in self.surface_samples]),
       skin_valid=np.asarray([a['valid'] for a in self.surface_samples]),
       skin_triangles=self.surface_pair.pads[0].surface_triangles,
       skin_reference_xy_mm=self.surface_pair.pads[0].X[self.surface_pair.pads[0].surface_vertex_ids,:2],
       skin_coordinate_version=np.asarray(2),skin_definition='Face-averaged normal contact load including enabled conservative VF/FV/EE forces/current deformed area. Recorded outside timed stepping; not inferred from Hall.')
  self.path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(self.path,**values)
