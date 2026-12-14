"""Offline-score-only tracked material-pair tangent kinematics; never feeds control."""
import numpy as np
import trimesh

class SlipAudit:
 def __init__(self,pair,model,data,sites,target):
  self.pair,self.m,self.d,self.sites,self.target=pair,model,data,sites,target
  asset=model.geom_dataid[target];va=model.mesh_vertadr[asset];nv=model.mesh_vertnum[asset];fa=model.mesh_faceadr[asset];nt=model.mesh_facenum[asset]
  self.mesh=trimesh.Trimesh(1000*np.asarray(model.mesh_vert[va:va+nv],float),model.mesh_face[fa:fa+nt],process=False)
  self.probes=[None,None]
 def sample(self):
  output=[]
  for side,p in enumerate(self.pair.pads):
   probe=self.probes[side]
   if probe is None:
    if getattr(p,'mesh_pure_ipc',False):
     # Pure IPC never populates the sampled quadrature force/rule buffers.
     # Track a fixed loaded material point from primitive corner forces only.
     force=p.surface_primitive_force_buffer.get()
     corner=np.linalg.norm(force,axis=2);total=corner.sum(1);f=int(np.argmax(total));k=-1
     if not total[f]>1e-6:output.append(dict(valid=False,reason="no loaded primitive material point"));continue
     bary=corner[f]/total[f]
    else:
     force=p.surface_force_buffer.get().reshape(len(p.faces),-1,3)
     strength=np.linalg.norm(force,axis=2);f,k=np.unravel_index(np.argmax(strength),strength.shape)
     if not strength[f,k]>1e-6:output.append(dict(valid=False,reason="no loaded material sample"));continue
     bary=p.rule[f,k,:3].get()
    ids=p.faces[f];u=bary@p.q[ids].get();x=bary@p.X[ids]+u
    pose=p.pose.get();R=pose[:9].reshape(3,3);local=R@(x-pose[9:])
    point,gap,tid=trimesh.proximity.closest_point(self.mesh,local[None])
    delta=local-point[0];norm=np.linalg.norm(delta)
    if not norm>0:output.append(dict(valid=False,reason="nonpositive witness distance"));continue
    normal=R.T@(delta/norm);T=np.eye(3)-np.outer(normal,normal)
    probe=dict(face=int(f),sample=int(k),ids=ids.copy(),bary=bary.copy(),object_point=point[0].copy(),object_triangle=int(tid[0]),u0=u.copy(),xobj0=pose[9:]+R.T@point[0],skin0=x.copy(),T=T,initial_gap_mm=float(gap[0]))
    self.probes[side]=probe
   pose=p.pose.get();R=pose[:9].reshape(3,3)
   u=probe['bary']@p.q[probe['ids']].get()
   skin=probe['bary']@p.X[probe['ids']]+u
   obj=pose[9:]+R.T@probe['object_point']
   # Compute all three independently from positions, not by defining a residual.
   hand=probe['T']@(obj-probe['xobj0'])
   shear=probe['T']@(u-probe['u0'])
   interface=probe['T']@((obj-skin)-(probe['xobj0']-probe['skin0']))
   error=float(np.linalg.norm(hand-interface-shear))
   if not np.isfinite(error) or error>1e-9:raise RuntimeError("tracked tangent kinematic closure failed")
   output.append(dict(valid=True,face=probe['face'],sample=probe['sample'],object_triangle=probe['object_triangle'],bary=probe['bary'].tolist(),initial_gap_mm=probe['initial_gap_mm'],hand_object_vec_mm=hand.tolist(),slip_interface_vec_mm=interface.tolist(),skin_shear_vec_mm=shear.tolist(),closure_error_mm=error))
  return dict(primitive_only=bool(any(getattr(p,'mesh_pure_ipc',False) for p in self.pair.pads)),scope="fixed initial loaded skin material point and original-mesh material point; reference tangent plane; not Eulerian contact-patch migration; scoring only, never controller input",geometry_time_s=float(self.d.time-self.m.opt.timestep),pads=output)

