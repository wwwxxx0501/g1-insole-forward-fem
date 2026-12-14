"""G1 XML + mounted pads + real recurrent ONNX input history, from a fresh starting pose."""
from collections import deque
import argparse,ctypes as ct,json,os,sys,time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from recording import VideoTrace
import signal
def _timeout(signum,frame):raise TimeoutError("single step exceeded its configured wall deadline")
signal.signal(signal.SIGALRM,_timeout)
E=Path(__file__).resolve().parent;ROOT=E.parent
sys.path.insert(0,str(ROOT/'adapters/python'))
from unified import NativePair,mesh_path,cp,checked_step
import mujoco as mj,onnxruntime as ort,yaml
from tactile_env import cutoff_info

def support_height(model, data, terrain):
 # StaticTerrain's visual_floor top is the common support plane of both
 # sliding slabs. Their compiled mesh frames have different principal axes.
 if terrain is None:
  return 0.
 g = model.geom('visual_floor').id
 normal = data.geom_xmat[g].reshape(3, 3)[:, 2]
 top = data.geom_xpos[g] + model.geom_size[g, 2] * normal
 return float(top[2] - normal[:2] @ (data.qpos[:2] - top[:2]) / normal[2])


def run(o,*,step_driver=None):
 if getattr(o,'terrain_mesh',None):
  settings={'TACTILE_EXPERIMENTAL_MESH':'1',
            'TACTILE_MESH_PURE_IPC':'0' if getattr(o,'legacy_sampled',False) else os.getenv('TACTILE_MESH_PURE_IPC','1'),
            'TACTILE_PURE_RIGID_SEED':os.getenv('TACTILE_PURE_RIGID_SEED','1')}
  previous={key:os.environ.get(key) for key in settings}
  os.environ.update(settings)
  try:return _run(o,step_driver)
  finally:
   for key,value in previous.items():
    if value is None:os.environ.pop(key,None)
    else:os.environ[key]=value
 return _run(o,step_driver)

def _run(o,step_driver=None):
 dest=Path(o.output or ROOT/'runs/g1');dest.mkdir(exist_ok=True,parents=True)
 tag=f'{o.task}_mode{o.mode}_{o.grid}_{o.material}_{o.steps}';out=dest/(tag+'.json')
 if out.exists():raise FileExistsError(out)
 robot=ROOT/'scenes/g1/robot'
 # Start from the official XML; copy only the surveyed PCB site transforms.
 root=ET.parse(robot/'g1.xml').getroot();root.find('compiler').set('meshdir',str(robot/'assets'))
 mounts=ET.parse(robot/'walk_held_braking.xml')
 terrain=None
 analytic=getattr(o,'analytic_slope',False)
 if analytic and (getattr(o,'terrain_mesh',None) or o.threshold or o.terrain_upright_start or not -3.<=o.slope_deg<=3.):
  raise ValueError('analytic slope requires a single plane and angle in [-3,3]')
 inclined=analytic and o.slope_deg!=0.
 if getattr(o,'terrain_mesh',None):
  from g1_static_mesh import StaticTerrain
  if o.mode!=3 or o.material!='calibrated' or o.mesh_override:
   raise ValueError('static mesh terrain requires the calibrated G1 mode 3 profile')
  if os.environ.get('TACTILE_MESH_EXACT_IPC')=='1':
   raise ValueError('additive exact IPC is outside the static terrain verification contract')
  if not -3.<=o.slope_deg<=3.:raise ValueError('static terrain slope must be within [-3,3] degrees')
  terrain=StaticTerrain(root,o.terrain_mesh,o.slope_deg,o.threshold)
 else:
  ground=ET.SubElement(root.find('worldbody'),'geom',type='plane',name='ground',size='2 2 .05')
  if inclined:
   phi=np.radians(o.slope_deg)
   tilt=np.array([np.cos(phi/2),0.,-np.sin(phi/2),0.])
   ground.set('quat',' '.join(map(str,tilt)))
 ext=ET.SubElement(ET.SubElement(root,'extension'),'plugin',plugin='tactile.unified');sensors=root.find('sensor')
 if sensors is None:sensors=ET.SubElement(root,'sensor')
 path=Path(o.mesh_override) if o.mesh_override else mesh_path('g1',o.grid)
 candidate=getattr(o,'experimental_mesh',None)
 if candidate:
  if o.mesh_override:raise ValueError('select only one mesh override')
  path=Path(candidate)
 with np.load(path) as z:
  X=z['nodes'];tri=z['top']
  if candidate:free_dof=3*(len(X)-len(z['fixed']))
 surf=X[np.unique(tri)]
 for side in ('left','right'):
  body=root.find(".//body[@name='"+side+"_ankle_roll_link']")
  for g in body.findall("geom[@class='foot']"):
   if o.mode==3:g.set('contype','0');g.set('conaffinity','0')
  body.append(mounts.find(".//site[@name='"+side+"_insole_pcb']"))
  inst=ET.SubElement(ext,'instance',name=side)
  for key,val in dict(face=side+'_insole_pcb',target=('terrain_'+side if terrain else 'ground'),nodes=str(len(X)),profile='g1').items():ET.SubElement(inst,'config',key=key,value=val)
  ET.SubElement(sensors,'plugin',name=side+'_force_hall',instance=side)
 xml=ET.tostring(root,encoding='unicode');(dest/(tag+'.xml')).write_text(xml)
 plugin=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));P=ct.c_void_p
 m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);m.opt.timestep=.001
 cfg=yaml.safe_load((ROOT/'scenes/g1/policy/deploy.yaml').read_text());order=np.array(cfg['joint_ids_map']);nom=np.array(cfg['default_joint_pos']);scale=np.array(cfg['actions']['JointPositionAction']['scale'])
 m.actuator_gainprm[:,0]=cfg['stiffness'];m.actuator_biasprm[:,1]=-np.asarray(cfg['stiffness']);m.actuator_biasprm[:,2]=-np.asarray(cfg['damping'])
 joints=m.actuator_trnid[:,0][order];qa=m.jnt_qposadr[joints];va=m.jnt_dofadr[joints];d.qpos[qa]=nom;d.ctrl[order]=nom
 sites=[m.site(s+'_insole_pcb').id for s in ('left','right')];feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
 grounds=set(m.geom(name).id for name in terrain.names+['visual_floor']+(['visible_threshold'] if o.threshold else [])) if terrain else {m.geom('ground').id}
 if terrain:
  terrain.initialize(m,d,sites,surf,upright=o.terrain_upright_start)
  seeds=[(terrain.pose(d,sites,j),None) for j in (0,1)]
 elif inclined:
  mj.mju_mulQuat(d.qpos[3:7],tilt,d.qpos[3:7].copy())
  mj.mj_kinematics(m,d)
  gid=m.geom('ground').id
  basis=d.geom_xmat[gid].reshape(3,3).copy()
  normal=basis[:,2]
  height=min(((.001*surf@d.site_xmat[i].reshape(3,3).T+d.site_xpos[i])@normal).min() for i in sites)
  d.qpos[2]+=(.00025-height)/normal[2]
  mj.mj_forward(m,d)
  def plane_pose(i):
   r=d.site_xmat[i].reshape(3,3)
   return np.r_[(basis.T@r).ravel(),1000*r.T@(d.geom_xpos[gid]-d.site_xpos[i])]
  seeds=[(plane_pose(i),None) for i in sites]
 else:
  mj.mj_kinematics(m,d)
  zmin=min(np.min(.001*(surf@d.site_xmat[i].reshape(3,3)[2])+d.site_xpos[i,2]) for i in sites)
  d.qpos[2]+=.00025-zmin;mj.mj_forward(m,d)
  def pose(i):
   r=d.site_xmat[i].reshape(3,3);return np.r_[r.ravel(),-1000.*r.T@d.site_xpos[i]]
  seeds=[(pose(i),None) for i in sites]
 online=json.loads((ROOT/"configs/default_runtime.json").read_text())["g1"]
 if getattr(o,'solver_tolerance',None) is not None:online['max_N']=o.solver_tolerance
 if o.baseline_transport:os.environ['TACTILE_PLANE_LOCAL_SEED']='0'
 opts={}
 if candidate:
  opts["experimental_mesh"]=path
  online.update(mesh=str(path),expected_dof=free_dof)
 if terrain:
  online.update(graph=0,cached_lu=0,fp32=0)
  opts.update(target_geoms=terrain.names,mesh_environment='disabled',graph_pool=False)
  free_before=cp.cuda.runtime.memGetInfo()[0]
 pair=NativePair(lib,m,d,solver_options=online,family='g1',mode='offline_reference' if o.mesh_override else o.grid,reference_mesh=path if o.mesh_override else None,kind='mesh' if terrain else 'plane',seeds=seeds,**opts,linear_solver='g1_mg4',nominal_material=o.material=='nominal')
 lib.configure_g1_delivery.argtypes=[P,ct.c_int,ct.c_int,ct.c_int];lib.set_plane_search_merit.argtypes=[P,ct.c_int,ct.c_int]
 lib.pilot_trace.argtypes=[P,ct.c_int,P];lib.read_g1_delivery.argtypes=[P,ct.c_int,P]
 for j in range(2):
  if lib.configure_g1_delivery(d._address,j,20,int(o.mode==1)) or (not terrain and lib.set_plane_search_merit(d._address,j,2)):raise RuntimeError('mode setup')
 params=ort.SessionOptions();params.intra_op_num_threads=params.inter_op_num_threads=1
 policy=ort.InferenceSession(str(getattr(o,'policy_override',None) or ROOT/'scenes/g1/policy/policy.onnx'),params,providers=['CPUExecutionProvider'])
 mj.mj_saveLastXML(str(dest/(tag+'.xml')),m)
 video=VideoTrace(dest/(tag+'_video_traj.npz'),dest/(tag+'.xml'),'g1');video.bind_surface(pair)
 from runtime_guard import StepWatchdog
 # Native fallback has a 170 s deadline per pad. A mesh step may run
 # both pads serially before it can publish or report a typed rejection.
 watchdog=StepWatchdog(out.with_suffix('.timeout.json'),seconds=360 if terrain else 180)
 hist=[deque(maxlen=5) for _ in range(6)];last=np.zeros(29);rows=[];fields=[];phase=[];last_force=np.zeros(2)
 meta=dict(mesh_file=str(path.resolve()),mesh_sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest(),online=online,complete=False,rows=rows,physics=o.material,mode=o.mode,task=o.task,steps_requested=o.steps,source=str(robot/'g1.xml'),policy=str(ROOT/'scenes/g1/policy/policy.onnx'),actual_policy_calls=0)
 if analytic:meta.update(analytic_slope=True,slope_deg=o.slope_deg)
 meta['step_watchdog_s']=watchdog.seconds
 meta['mesh_identity']='explicit mesh override' if o.mesh_override else 'default compact_Z4B'
 if candidate:meta['mesh_identity']='experimental_mesh'
 meta['git_commit']=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip()
 meta['visualization_capture_only']=bool(video.surface_pair is not None)
 meta["backend_environment_effective"]={k:os.environ.get(k) for k in online.get("backend_environment",{})}
 if terrain:
  free_after,total_mem=cp.cuda.runtime.memGetInfo()
  meta['terrain_device_memory']=dict(total_bytes=total_mem,free_before_bind_bytes=free_before,
                                     free_after_setup_bytes=free_after,faces_per_foot=len(tri))
  pure=pair.pads[0].mesh_pure_ipc
  coeff=[float(os.environ.get(key,default)) for key,default in [('TACTILE_PURE_C_FV',.5),('TACTILE_PURE_C_VF',.5),('TACTILE_PURE_C_EE',.35)]]
  meta.update(terrain_upright_start=o.terrain_upright_start,saved_frames=[],relocations=terrain.events,slope_deg=o.slope_deg,threshold=o.threshold,
              provenance=dict(mesh_contact=dict(mode='pure' if pure else 'sampled',mesh_pure_ipc=pure,projected_face_gap=pure,rigid_seed=pure and os.getenv('TACTILE_PURE_RIGID_SEED')!='0',dh_mm=online['dh_mm'],
                               coefficients=coeff,target_geoms=terrain.names)),overflow=0)
 from performance import Telemetry
 perf=Telemetry(out,meta,cp)
 aa=cp.cuda.Event();bb=cp.cuda.Event()
 def save():
  q=out.with_suffix('.tmp');q.write_text(json.dumps(meta,allow_nan=False));q.replace(out)
 def command(i):
  if o.task=='stand':return [0.,.06*np.sin(2*np.pi*i/2000),0.]
  if o.task=='brake':return [0. if i>=2050 else .8*np.clip((i-200)/600,0.,1.),0.,0.]
  if o.task=='speed':return [np.interp(i,[0,200,650,1500,2500,5000],[0,0,.3,.3,.8,.8]),0.,0.]
  if o.task=='turn':return [.30*np.clip((i-200)/450,0,1),.20 if 2500<=i<4200 else 0.,np.pi/3 if 1700<=i<2700 else 0.]
  return [.45*np.clip((i-200)/450,0.,1.),0.,0.]
 try:
  for i in range(o.steps):
   perf.begin();tick=time.perf_counter();aa.record();cmd=command(i)
   if i%20==0:
    R=np.empty(9);mj.mju_quat2Mat(R,d.qpos[3:7])
    for h,v in zip(hist,[.2*d.qvel[3:6],-R.reshape(3,3)[2],np.array(cmd),d.qpos[qa]-nom,.05*d.qvel[va],last]):
     if not h:h.extend([v.copy() for _ in range(4)])
     h.append(v.copy())
    last=policy.run(None,{'obs':np.concatenate([np.concatenate(h) for h in hist]).astype('f')[None]})[0].ravel();d.ctrl[order]=nom+scale*last;meta['actual_policy_calls']+=1
   if o.force_limit is not None:
    # A controller option, not a cap on reported FEM force: unload knee/ankle targets gradually.
    for side,force in enumerate(last_force):
     excess=max(0.,force-o.force_limit)
     for name,gain in [(('left','right')[side]+'_knee_joint',.00003),(('left','right')[side]+'_ankle_pitch_joint',-.000015)]:
      jj=m.joint(name).id;act=np.flatnonzero(m.actuator_trnid[:,0]==jj)
      if len(act):d.ctrl[act[0]]+=np.clip(gain*excess,-.003,.003)
   capture=step_driver is None and (i in (0,499,999,o.steps-1) or (o.capture_window and 900<=i<=1000))
   audit=step_driver is None and i in (0,499,999,o.steps-1)
   moved=terrain.relocate(m,d,sites,lib,i,cmd[0]) if terrain else []
   if capture:
    old=[p.q.get() for p in pair.pads];prior=[p.pose.get() for p in pair.pads]
    for j in moved:prior[j]=terrain.pose(d,sites,j)
    tick=time.perf_counter();aa.record();aa.synchronize()
   watchdog.arm();signal.alarm(watchdog.seconds)
   if step_driver is None:checked_step(lib,m,d)
   else:step_driver(pair,online,i)
   watchdog.disarm();signal.alarm(0);bb.record();bb.synchronize();wall=1000*(time.perf_counter()-tick)
   nat=np.zeros(2);native_norm=np.zeros(2)
   for ci,c in enumerate(d.contact):
    gnd=next((gid for gid in c.geom if gid in grounds),None)
    if gnd is None:continue
    body=m.geom_bodyid[c.geom[0] if c.geom[1]==gnd else c.geom[1]]
    while body and body not in feet:body=m.body_parentid[body]
    if body in feet:
     w=np.zeros(6);mj.mj_contactForce(m,d,ci,w)
     side=feet.index(body);native_norm[side]+=np.linalg.norm(w[:3])
     nat[side]+=(1 if c.geom[0]==gnd else -1)*(c.frame.reshape(3,3).T@w[:3])[2]
   if perf.paired:metric,_counts,exits,extrema=pair.paired_metrics()
   else:metric=np.zeros((2,12));extrema=pair.jacobian_extrema()
   delivery=np.zeros((2,2),'i');wrenches=[];hall=[]
   for j,site in enumerate(sites):
    start=int(m.sensor(('left','right')[j]+'_force_hall').adr[0]);raw=d.sensordata[start:start+342];R=d.site_xmat[site].reshape(3,3);wrenches.append(np.r_[R@raw[:3],R@raw[3:6]].tolist());hall.append(raw[6:].reshape(112,3).copy())
    if not perf.paired:lib.pilot_trace(d._address,j,metric[j].ctypes.data)
    lib.read_g1_delivery(d._address,j,delivery[j].ctypes.data)
   if (delivery[:,0]==i).all():fields.append(np.vstack(hall));phase.append(i)
   rows.append(dict(**extrema,polar_rotation=pair.pads[0].polar_rotation,i=i,wall_ms=wall,event_ms=cp.cuda.get_elapsed_time(aa,bb),command=cmd,position=d.qpos[:3].tolist(),quat=d.qpos[3:7].tolist(),velocity=d.qvel[:6].tolist(),native_Fz_N=nat.tolist(),native_force_norm_N=native_norm.tolist(),wrenches=wrenches,check=metric[:,9:12].tolist(),delivery=delivery.tolist()))
   rows[-1].update(cutoff_info(lib,d))
   if step_driver is None:video.add(i,d,wrenches,1e6*np.vstack(hall),speed_m_s=float(np.linalg.norm(d.qvel[:2])),native_N=float(native_norm.max()))
   last_force=np.abs(np.array(wrenches)[:,2])
   if not perf.paired:
    exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
    for j in (0,1):lib.primary_exit_info(d._address,j,exits[j].ctypes.data)
   rows[-1]['primary_exit_info']=exits.tolist();rows[-1]['Hall_224_T']=np.vstack(hall).tolist()
   rows[-1]['joint_qpos']=d.qpos.tolist();rows[-1]['ctrl']=d.ctrl.tolist()
   if terrain:terrain.update_load(last_force)
   if audit and not terrain:
    from independent import check
    cpu=[]
    for j,p in enumerate(pair.pads):
     ss=dict(u_mm=p.q.get(),previous_u_mm=old[j],pose=p.pose.get(),previous_pose=prior[j])
     with np.load(path) as mesh:z=check(ss,mesh,.001,material=dict(bulk_E_MPa=.1601,film_E_MPa=.330,bulk_nu=.49,film_nu=.49) if o.material=='nominal' else None)
     if inclined:
      # The independent Plane reference integrates in the target frame.
      for key in ('force_world_N','moment_pad_origin_world_Nm'):
       z[key]=(basis@z[key]).tolist()
     z['published_force_diff_N']=float(np.linalg.norm(np.array(z['force_world_N'])-np.array(wrenches[j][:3])))
     z['online_pass']=bool(z['max_N']<=online['max_N'] and z['published_force_diff_N']<1e-9 and z['min_J']>0 and z['minimum_surface_d_mm']>0)
     cpu.append(z)
    rows[-1]['independent_cpu']=cpu
    if not all(c['online_pass'] for c in cpu):raise RuntimeError('independent G1 CPU check')
   if capture:
    extra={}
    if terrain:
     extra=dict(rule=[p.rule.get() for p in pair.pads],anchor=[np.zeros_like(x) for x in old],
                site_rotation=d.site_xmat[sites].reshape(2,3,3),wrench=wrenches,step_dt_s=m.opt.timestep,
                target_position_m=d.geom_xpos[terrain.ids],target_rotation=d.geom_xmat[terrain.ids])
     meta['saved_frames'].append(i)
    np.savez_compressed(dest/(tag+f'_f{i}.npz'),**extra,u=[p.q.get() for p in pair.pads],previous=old,prior=prior,pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)
   if step_driver is None and i%100==0:video.save(False)
   perf.end(i,rows,save if step_driver is None else None)
   if (o.mode==3 and not (native_norm==0.).all()) or not np.isfinite(hall).all() or not (metric[:,9]<=online["max_N"]).all() or not (metric[:,10:12]>0).all():raise RuntimeError('physical gate')
   h=support_height(m,d,terrain)
   if inclined:h=float(-normal[:2]@d.qpos[:2]/normal[2])
   if terrain or analytic:rows[-1]['support_height_m']=h
   if d.qpos[2]<h+.48:
    if terrain:
     meta['termination']=dict(kind='physical_fall',frame=i,pelvis_z_m=float(d.qpos[2]),support_height_m=h)
     break
    raise RuntimeError('pelvis fell')
  else:meta['complete']=True
 except Exception as exc:
  if step_driver is not None:raise
  if hasattr(exc,'status'):
   meta['failure']=dict(kind=exc.kind,status=exc.status,side=exc.side,frame=i,detail=str(exc),committed=False)
   meta.update(failure_status=exc.status,failed_side=exc.side)
  if terrain:
   meta['failure_status']=getattr(exc,'status',None)
   meta['failed_side']=getattr(exc,'side',None)
   if getattr(exc,'status',None)==11:meta['overflow']=1
   from plane_probe import Log
   lib.failure_trace.argtypes=[P,ct.c_int,ct.POINTER(Log),P]
   meta['failed_feet']=[]
   for side in (0,1):
    trace=Log();counts=np.zeros(3,'i')
    rc=lib.failure_trace(d._address,side,ct.byref(trace),counts.ctypes.data)
    meta['failed_feet'].append(dict(side=side,trace_rc=rc,status=trace.status,counts=counts.tolist(),
        iterations=[{k:getattr(row,k) if np.isfinite(getattr(row,k)) else None for k,_ in row._fields_}
                    for row in trace.rows[:trace.nit]]))
  meta.update(error=repr(exc),failed_frame=i,failed_wall_ms=1000*(time.perf_counter()-tick))
  np.savez_compressed(dest/(tag+f'_failed_f{i}.npz'),u=[p.q.get() for p in pair.pads],previous=[p.previous.get() for p in pair.pads],prior=[p.prior.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)
 finally:
  watchdog.disarm();signal.alarm(0);video.save(meta['complete'])
  meta['force_limit_N']=o.force_limit
  meta['max_force_N']=float(max((max(abs(np.array(r['wrenches'])[:,2])) for r in rows),default=0.))
  try:
   meta['delivered_frames']=phase;perf.finish();save();np.savez_compressed(out.with_suffix('.npz'),field_T=np.array(fields),steps=phase)
  finally:pair.close()
 return meta['complete']
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--analytic-slope',action='store_true',help='Use slope-deg on the infinite ground plane')
 p.add_argument('--experimental-mesh',type=Path)
 grid=Path(json.loads((ROOT/'configs/default_runtime.json').read_text())['g1']['mesh']).stem.split('_')[-1]
 p.add_argument('task',choices=['walk','stand','brake','speed','turn']);p.add_argument('steps',type=int,nargs='?',default=5000);p.add_argument('--mode',type=int,choices=[1,3],default=3);p.add_argument('--grid',choices=[grid],default=grid);p.add_argument('--material',choices=['nominal','calibrated'],default='calibrated');p.add_argument('--output');p.add_argument('--solver-tolerance',choices=[.001,.003],type=float);p.add_argument('--force-limit',type=float);p.add_argument('--mesh-override',type=Path);p.add_argument('--capture-window',action='store_true');p.add_argument('--policy-override',type=Path);p.add_argument('--baseline-transport',action='store_true');p.add_argument('--terrain-mesh',type=Path);p.add_argument('--legacy-sampled',action='store_true');p.add_argument('--slope-deg',type=float,default=0.);p.add_argument('--threshold',action='store_true');p.add_argument('--terrain-upright-start',action='store_true')
 args=p.parse_args()
 from autotune import apply_cached
 apply_cached('g1')
 sys.exit(0 if run(args) else 2)
