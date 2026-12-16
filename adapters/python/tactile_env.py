"""Lightweight MuJoCo/NativePair contract. Default scenes are contact fixtures, not task planners."""
from pathlib import Path
import ctypes as ct,copy,json,os,time
from xml.etree import ElementTree as E
import numpy as np
import mujoco as mj
import fr3_mount
from unified import NativePair,mesh_path,cp,StepRejected,checked_step
ROOT=Path(__file__).resolve().parents[2]
CONTRACT="tactile_env/1"

def cutoff_info(lib,data):
 """Status of the most recent sampled field on each pad (including held reads)."""
 fn=lib.cutoff_guard_status
 fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_double)]
 flags=[];peaks=[]
 for j in (0,1):
  peak=ct.c_double()
  rc=fn(data._address,j,ct.byref(peak))
  if rc<0:raise RuntimeError('unbound cutoff guard')
  flags.append(bool(rc))
  peaks.append(peak.value)
 return dict(cutoff_guard_triggered=any(flags),cutoff_guard_per_pad=flags,
             film_max_displacement_mm=peaks)

def _lib():
 path=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(path));return ct.CDLL(str(path))
def _plugins(root,nodes,family,site_names,target):
 ext=E.SubElement(E.SubElement(root,'extension'),'plugin',plugin='tactile.unified')
 sensors=root.find('sensor')
 if sensors is None:sensors=E.SubElement(root,'sensor')
 for side,site in zip(('left','right'),site_names):
  inst=E.SubElement(ext,'instance',name=side)
  for k,v in dict(face=site,target=target,nodes=str(nodes),profile=family).items():E.SubElement(inst,'config',key=k,value=v)
  E.SubElement(sensors,'plugin',name=side+'_env_tactile',instance=side)
def _fr3(mesh_file,scale,subdiv):
 root=E.parse(ROOT/'scenes/fr3'/fr3_mount.DYNAMIC_SCENE).getroot();root.find('compiler').set('meshdir',str(ROOT/'scenes/fr3/assets'));root.find('option').set('timestep','.001')
 body=E.SubElement(root.find('worldbody'),'body',name='env_target',mocap='true')
 target='object_native'
 if mesh_file:
  E.SubElement(root.find('asset'),'mesh',name='env_mesh',file=str(Path(mesh_file).resolve()),scale=' '.join([str(scale)]*3))
  E.SubElement(body,'geom',name=target,type='mesh',mesh='env_mesh',contype='0',conaffinity='0')
 else:E.SubElement(body,'geom',name=target,type='box',size='.006 .0025 .010',contype='0',conaffinity='0')
 with np.load(mesh_path('fr3','online')) as z:nodes=len(z['xyz_mm'])
 names=['left_face','right_face'];_plugins(root,nodes,'fr3',names,target)
 lib=_lib();m=mj.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));d=mj.MjData(m)
 d.qpos[:7]=[0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4]
 mj.mj_kinematics(m,d);g=m.geom(target).id
 if mesh_file:
  asset=m.geom_dataid[g];v=np.asarray(m.mesh_vert[m.mesh_vertadr[asset]:m.mesh_vertadr[asset]+m.mesh_vertnum[asset]])
  world=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];half=.5*np.ptp(world,axis=0);center=(world.max(0)+world.min(0))/2
 else:half=np.array([.006,.0025,.010]);center=d.geom_xpos[g].copy()
 jaw=fr3_mount.JAW_ZERO_M+half[1]+.00015
 if not 0<jaw<=.04:raise ValueError('STL width at default fixture exceeds gripper capacity; supply a suitable grasp scene/pose')
 d.qpos[7:9]=jaw;d.ctrl[:9]=d.qpos[:9];mj.mj_kinematics(m,d)
 sites=[m.site(n).id for n in names];mid=d.site_xpos[sites].mean(0)
 d.mocap_pos[m.body_mocapid[m.body('env_target').id]]+=mid-center;mj.mj_kinematics(m,d)
 def pose(i):
  r=d.site_xmat[i].reshape(3,3);b=d.geom_xmat[g].reshape(3,3)
  return np.r_[(b.T@r).ravel(),1000*r.T@(d.geom_xpos[g]-d.site_xpos[i]+.0074*r[:,2])]
 opts=dict(json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3'])
 if mesh_file:opts.update(fp32=0,cached_lu=0,compact_features=0)
 args=dict(family='fr3',mode='online',kind='auto' if mesh_file else 'box',seeds=[(pose(i),None) for i in sites],compensate=True,object_geom_name=target,subdiv=subdiv)
 if mesh_file:args['mesh_environment']='disabled'
 else:args['box_search']=(2,1,1)
 pair=NativePair(lib,m,d,solver_options=opts,**args)
 return m,d,pair,sites,opts
def _g1(hall_stride):
 import yaml
 robot=ROOT/'scenes/g1/robot';root=E.parse(robot/'g1.xml').getroot();root.find('compiler').set('meshdir',str(robot/'assets'));root.find('option').set('timestep','.001')
 mounts=E.parse(robot/'walk_held_braking.xml')
 E.SubElement(root.find('worldbody'),'geom',name='ground',type='plane',size='2 2 .05')
 with np.load(mesh_path('g1','Z4B')) as z:X=z['nodes'];top=z['top'];surf=X[np.unique(top)]
 names=['left_insole_pcb','right_insole_pcb']
 for side,name in zip(('left','right'),names):
  body=root.find(".//body[@name='"+side+"_ankle_roll_link']")
  for geom in body.findall("geom[@class='foot']"):geom.set('contype','0');geom.set('conaffinity','0')
  body.append(mounts.find(".//site[@name='"+name+"']"))
 _plugins(root,len(X),'g1',names,'ground');lib=_lib();m=mj.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));d=mj.MjData(m)
 cfg=yaml.safe_load((ROOT/'scenes/g1/policy/deploy.yaml').read_text());order=np.asarray(cfg['joint_ids_map'])
 m.actuator_gainprm[:,0]=cfg['stiffness'];m.actuator_biasprm[:,1]=-np.asarray(cfg['stiffness']);m.actuator_biasprm[:,2]=-np.asarray(cfg['damping'])
 joints=m.actuator_trnid[:,0][order];d.qpos[m.jnt_qposadr[joints]]=cfg['default_joint_pos'];d.ctrl[order]=cfg['default_joint_pos'];mj.mj_kinematics(m,d)
 sites=[m.site(n).id for n in names];zmin=min(np.min(.001*(surf@d.site_xmat[i].reshape(3,3)[2])+d.site_xpos[i,2]) for i in sites)
 d.qpos[2]+=.00025-zmin;mj.mj_kinematics(m,d)
 def pose(i):
  r=d.site_xmat[i].reshape(3,3);return np.r_[r.ravel(),-1000*r.T@d.site_xpos[i]]
 opts=dict(json.loads((ROOT/'configs/default_runtime.json').read_text())['g1'])
 pair=NativePair(lib,m,d,solver_options=opts,family='g1',mode='Z4B',kind='plane',seeds=[(pose(i),None) for i in sites],linear_solver='g1_mg4')
 lib.configure_g1_delivery.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int];lib.set_plane_search_merit.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]
 for side in (0,1):
  if lib.configure_g1_delivery(d._address,side,hall_stride,0) or lib.set_plane_search_merit(d._address,side,2):raise RuntimeError('G1 delivery setup')
 return m,d,pair,sites,opts
class _TactileEnv:
 CONTRACT=CONTRACT
 def __init__(self,*,mesh_file=None,mesh_scale=.001,subdiv=7,hall_stride=20,max_steps=None,native_pair=None,site_names=None,take_ownership=False,on_failure='structured_stop',audit_magnetics=False):
  self.audit_magnetics=audit_magnetics
  if on_failure not in ('raise','structured_stop'):raise ValueError('on_failure must be raise or structured_stop')
  self.on_failure=on_failure
  if mesh_file is not None and self.family!='fr3':raise ValueError('G1 STL terrain is not supported; default G1 uses analytic Plane')
  if mesh_file is not None and os.getenv('TACTILE_EXPERIMENTAL_MESH')!='1':raise ValueError('Original STL backend requires explicit TACTILE_EXPERIMENTAL_MESH=1')
  if mesh_file is not None and not Path(mesh_file).is_file():raise FileNotFoundError(mesh_file)
  if not 1<=subdiv<=32 or hall_stride<1:raise ValueError('positive supported quadrature/stride required')
  self.mesh_file=Path(mesh_file) if mesh_file else None;self.scale=mesh_scale;self.subdiv=subdiv;self.hall_stride=hall_stride;self.max_steps=max_steps;self._closed=False;self._snapshot=None;self._invalid=False;self._step=0
  self.pair=native_pair;self._owned=native_pair is None or take_ownership;self._site_names=site_names
  if native_pair is not None:
   self.model=native_pair.model;self.data=native_pair.data;self.opts=dict(json.loads((ROOT/'configs/default_runtime.json').read_text())[self.family]);self.sites=[self.model.site(n).id for n in (site_names or (['left_face','right_face'] if self.family=='fr3' else ['left_insole_pcb','right_insole_pcb']))]
 def reset(self,*,seed=None,options=None):
  if self._closed:raise RuntimeError('environment is closed')
  if options:raise ValueError('reset options are unsupported; configure the constructor or bound NativePair explicitly')
  start=time.perf_counter()
  if self.pair is None:
   self.model,self.data,self.pair,self.sites,self.opts=_fr3(self.mesh_file,self.scale,self.subdiv) if self.family=='fr3' else _g1(self.hall_stride)
  self.lib=self.pair.lib;self.lib.pilot_trace.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
  self.lib.mj_getPluginConfig.argtypes=[ct.c_void_p,ct.c_int,ct.c_char_p];self.lib.mj_getPluginConfig.restype=ct.c_char_p
  self.targets=[self.model.geom(self.lib.mj_getPluginConfig(self.model._address,i,b'target').decode()).id for i in (0,1)]
  joints=self.model.actuator_trnid[:,0];self.qids=self.model.jnt_qposadr[joints];self.vids=self.model.jnt_dofadr[joints]
  if self._snapshot is not None:self.pair.set_state(copy.deepcopy(self._snapshot))
  mj.mj_forward(self.model,self.data)
  if self._snapshot is None:self._snapshot=copy.deepcopy(self.pair.get_state())
  self._step=0;self._invalid=False
  obs,info=self._collect();info['reset_wall_ms']=1000*(time.perf_counter()-start)
  if info['invalid']:raise RuntimeError('initial state did not pass physical checks: '+str(info))
  self._last_obs=copy.deepcopy(obs);self._last_info=dict(info)
  return obs,info
 def _magnetic_contract(self):
  # Query effective bindings. Distances are optional and read sampled sources,
  # including the peer for FR3, without advancing the asynchronous Hall clock.
  fn=self.lib.magnetic_contract
  fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int)]
  modes=[];laws=[];dist=[]
  for side in (0,1):
   local,polar=ct.c_int(),ct.c_int()
   if fn(self.data._address,side,ct.byref(local),ct.byref(polar)):raise RuntimeError('unbound Hall')
   modes.append('reference' if local.value else 'full')
   laws.append('R' if polar.value else 'F')
  guard=cutoff_info(self.lib,self.data)
  for j,fallback in enumerate(guard['cutoff_guard_per_pad']):
   if fallback:modes[j]='full'
  if self.audit_magnetics:
   from scipy.spatial import cKDTree
   xyz=[p.hall_locations.get(stream=p.stream).astype(float) for p in self.pair.pads]
   for i,p in enumerate(self.pair.pads):
    points=xyz[i]
    if self.family=='fr3':
     a,b=self.sites[i],self.sites[1-i]
     A,B=[self.data.site_xmat[j].reshape(3,3) for j in (a,b)]
     offset=1000*(self.data.site_xpos[b]-self.data.site_xpos[a])-7.4*(B[:,2]-A[:,2])
     points=np.vstack([points,(xyz[1-i]@B.T+offset)@A])
    dist.append(float(cKDTree(p.hall_chips.get(stream=p.stream)).query(points)[0].min()))
  return dict(**guard,cutoff_definition=modes[0] if modes[0]==modes[1] else modes,
              polar_rotation=laws[0] if laws[0]==laws[1] else laws,
              min_r_mm=min(dist) if dist else None,min_r_mm_per_pad=dist)
 def _collect(self):
  m,d=self.model,self.data;wrench=[];hall=[];pressures=[];metrics=np.zeros((2,12));overflow=0;pairs=None
  for i,p in enumerate(self.pair.pads):
   sid=np.flatnonzero(m.sensor_plugin==i)[0];raw=d.sensordata[m.sensor_adr[sid]:m.sensor_adr[sid]+m.sensor_dim[sid]].copy();wrench.append(raw[:6]);hall.append(raw[6:].reshape(-1,3)*1e6)
   self.lib.pilot_trace(d._address,i,metrics[i].ctypes.data)
   with p.stream:
    u=p.q[p.surface_index_gpu].get();local=p.X[p.surface_vertex_ids]+u
    primitive=getattr(p,'surface_primitive_force_buffer',None)
    if getattr(p,'mesh_pure_ipc',False):
     force=primitive.sum(1).get()
    else:
     force=p.surface_force_buffer.reshape(len(p.faces),-1,3).sum(1).get();gap=p.surface_gap_buffer.get()
     force=np.where((gap<=.005+1e-9)[:,None],force,0.)
     if primitive is not None:force+=primitive.sum(1).get()
    if p.mesh_diagnostic is not None:
     self.lib.mesh_face_stats.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p];b=cp.empty((len(p.faces),7),'d')
     if self.lib.mesh_face_stats(d._address,i,b.data.ptr):raise RuntimeError('mesh diagnostics unavailable')
     b=b.get();overflow+=int(b[:,6].sum());pairs=(pairs or 0)+int(b[:,4].sum())
   tri=local[p.surface_triangles];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=.5*np.linalg.norm(cross,axis=1);normal=cross/np.maximum(2*area[:,None],1e-30);normal*=np.where(normal[:,2:3]<0,-1.,1.)
   pressures.append(np.maximum(0.,-np.sum(force*normal,axis=1))/np.maximum(area,1e-30)*1000)
  native=0.;bodies=set(int(m.site_bodyid[s]) for s in self.sites)
  for ci,c in enumerate(d.contact):
   if not any(t in c.geom for t in self.targets):continue
   for g in c.geom:
    body=int(m.geom_bodyid[g])
    while body and body not in bodies:body=int(m.body_parentid[body])
    if body in bodies:
     force=np.zeros(6);mj.mj_contactForce(m,d,ci,force);native+=float(np.linalg.norm(force[:3]));break
  obs=dict(joint_qpos=d.qpos[self.qids].copy(),joint_qvel=d.qvel[self.vids].copy(),wrench_N_Nm=np.asarray(wrench),pressure_kPa=np.asarray(pressures),Hall_uT=np.asarray(hall))
  finite=all(np.isfinite(v).all() for v in obs.values())
  info=dict(contract=CONTRACT,family=self.family,native_N=native,min_J=float(metrics[:,10].min()),min_d_mm=float(metrics[:,11].min()),max_N=float(metrics[:,9].max()),overflow=overflow,pairs=pairs,wall_ms=0.,step=self._step,simulation_time_s=float(d.time),wrench_frame='pad_local',pressure_definition='normal FEM face force / current deformed area',Hall_stride_steps=self.hall_stride if self.family=='g1' else 1,mesh_file=str(self.mesh_file) if self.mesh_file else None)
  jac = self.pair.jacobian_extrema()
  info.update(self._magnetic_contract())
  info.update(jacobian_per_pad=jac,max_J=max(jac['max_J']),macro_ratio_max=max(jac['macro_ratio_max']))
  info['invalid']=bool(not finite or native!=0 or overflow or not(info['min_J']>0) or not(info['min_d_mm']>0) or not(0.<=info['max_N']<=self.opts['max_N']))
  return obs,info
 def step(self,action=None):
  if self._closed or self._snapshot is None:raise RuntimeError('reset must precede step')
  if self._invalid:raise RuntimeError('reset required after invalid step')
  if action is not None:
   ctrl=np.asarray(action.get('ctrl') if isinstance(action,dict) else action,dtype=float)
   if ctrl.shape!=self.data.ctrl.shape or not np.isfinite(ctrl).all():raise ValueError('action must be finite absolute actuator ctrl vector')
   if np.any(self.model.actuator_ctrllimited & ((ctrl<self.model.actuator_ctrlrange[:,0])|(ctrl>self.model.actuator_ctrlrange[:,1]))):raise ValueError('ctrl outside actuator limits')
   self.data.ctrl[:]=ctrl
  start=time.perf_counter()
  try:
   checked_step(self.lib,self.model,self.data)
   self._step+=1;obs,info=self._collect()
  except Exception as e:
   obs=copy.deepcopy(self._last_obs);info=dict(self._last_info,invalid=True,error=repr(e),step=self._step,diagnostic_state='last_accepted_before_exception')
   if isinstance(e,StepRejected):
    info['failure']=dict(kind=e.kind,status=e.status,side=e.side,detail=str(e))
    if self.on_failure=='raise':
     self._invalid=True
     raise
  info['wall_ms']=1000*(time.perf_counter()-start);self._invalid=info['invalid'];self._last_obs,self._last_info=copy.deepcopy(obs),dict(info)
  truncated=bool(self.max_steps is not None and self._step>=self.max_steps)
  return obs,0.,bool(info['invalid']),truncated,info
 def close(self):
  if not self._closed and self.pair is not None and self._owned:self.pair.close()
  self._closed=True
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
class FR3TactileEnv(_TactileEnv):
 """Absolute actuator control. Default target is fixed; this is not an automatic grasp planner."""
 family='fr3'
class G1TactileEnv(_TactileEnv):
 """Mode3 full G1, default Z4B, nominal joint hold unless caller supplies controls; not an ONNX policy wrapper."""
 family='g1'

