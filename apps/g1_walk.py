"""G1 XML + mounted pads + real recurrent ONNX input history, from a fresh starting pose."""
from collections import deque
import argparse,ctypes as ct,json,os,sys,time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from recording import VideoTrace
import signal
def _timeout(signum,frame):raise TimeoutError("single step exceeded 180 s")
signal.signal(signal.SIGALRM,_timeout)
E=Path(__file__).resolve().parent;ROOT=E.parent
sys.path.insert(0,str(ROOT/'adapters/python'))
from unified import NativePair,mesh_path,cp
import mujoco as mj,onnxruntime as ort,yaml
def run(o):
 dest=Path(o.output or ROOT/'runs/g1');dest.mkdir(exist_ok=True,parents=True)
 tag=f'{o.task}_mode{o.mode}_{o.grid}_{o.material}_{o.steps}';out=dest/(tag+'.json')
 if out.exists():raise FileExistsError(out)
 robot=ROOT/'scenes/g1/robot'
 # Start from the official XML; copy only the surveyed PCB site transforms.
 root=ET.parse(robot/'g1.xml').getroot();root.find('compiler').set('meshdir',str(robot/'assets'))
 mounts=ET.parse(robot/'walk_held_braking.xml')
 ground=ET.SubElement(root.find('worldbody'),'geom',type='plane',name='ground',size='2 2 .05')
 ext=ET.SubElement(ET.SubElement(root,'extension'),'plugin',plugin='tactile.unified');sensors=root.find('sensor')
 if sensors is None:sensors=ET.SubElement(root,'sensor')
 path=Path(o.mesh_override) if o.mesh_override else mesh_path('g1',o.grid)
 with np.load(path) as z:X=z['nodes'];tri=z['top']
 surf=X[np.unique(tri)]
 for side in ('left','right'):
  body=root.find(".//body[@name='"+side+"_ankle_roll_link']")
  for g in body.findall("geom[@class='foot']"):
   if o.mode==3:g.set('contype','0');g.set('conaffinity','0')
  body.append(mounts.find(".//site[@name='"+side+"_insole_pcb']"))
  inst=ET.SubElement(ext,'instance',name=side)
  for key,val in dict(face=side+'_insole_pcb',target='ground',nodes=str(len(X)),profile='g1').items():ET.SubElement(inst,'config',key=key,value=val)
  ET.SubElement(sensors,'plugin',name=side+'_force_hall',instance=side)
 xml=ET.tostring(root,encoding='unicode');(dest/(tag+'.xml')).write_text(xml)
 plugin=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));P=ct.c_void_p
 m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);m.opt.timestep=.001
 cfg=yaml.safe_load((ROOT/'scenes/g1/policy/deploy.yaml').read_text());order=np.array(cfg['joint_ids_map']);nom=np.array(cfg['default_joint_pos']);scale=np.array(cfg['actions']['JointPositionAction']['scale'])
 m.actuator_gainprm[:,0]=cfg['stiffness'];m.actuator_biasprm[:,1]=-np.asarray(cfg['stiffness']);m.actuator_biasprm[:,2]=-np.asarray(cfg['damping'])
 joints=m.actuator_trnid[:,0][order];qa=m.jnt_qposadr[joints];va=m.jnt_dofadr[joints];d.qpos[qa]=nom;d.ctrl[order]=nom
 sites=[m.site(s+'_insole_pcb').id for s in ('left','right')];feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')];gnd=m.geom('ground').id
 mj.mj_kinematics(m,d)
 zmin=min(np.min(.001*(surf@d.site_xmat[i].reshape(3,3)[2])+d.site_xpos[i,2]) for i in sites)
 d.qpos[2]+=.00025-zmin;mj.mj_forward(m,d)
 def pose(i):
  r=d.site_xmat[i].reshape(3,3);return np.r_[r.ravel(),-1000.*r.T@d.site_xpos[i]]
 online=json.loads((ROOT/"configs/default_runtime.json").read_text())["g1"]
 if o.baseline_transport:os.environ['TACTILE_PLANE_LOCAL_SEED']='0'
 pair=NativePair(lib,m,d,solver_options=online,family='g1',mode='offline_reference' if o.mesh_override else o.grid,reference_mesh=path if o.mesh_override else None,kind='plane',seeds=[(pose(i),None) for i in sites],linear_solver='g1_mg4',nominal_material=o.material=='nominal')
 lib.configure_g1_delivery.argtypes=[P,ct.c_int,ct.c_int,ct.c_int];lib.set_plane_search_merit.argtypes=[P,ct.c_int,ct.c_int]
 lib.pilot_trace.argtypes=[P,ct.c_int,P];lib.read_g1_delivery.argtypes=[P,ct.c_int,P]
 for j in range(2):
  if lib.configure_g1_delivery(d._address,j,20,int(o.mode==1)) or lib.set_plane_search_merit(d._address,j,2):raise RuntimeError('mode setup')
 params=ort.SessionOptions();params.intra_op_num_threads=params.inter_op_num_threads=1
 policy=ort.InferenceSession(str(getattr(o,'policy_override',None) or ROOT/'scenes/g1/policy/policy.onnx'),params,providers=['CPUExecutionProvider'])
 mj.mj_saveLastXML(str(dest/(tag+'.xml')),m)
 video=VideoTrace(dest/(tag+'_video_traj.npz'),dest/(tag+'.xml'),'g1');video.bind_surface(pair)
 from runtime_guard import StepWatchdog
 watchdog=StepWatchdog(out.with_suffix('.timeout.json'))
 hist=[deque(maxlen=5) for _ in range(6)];last=np.zeros(29);rows=[];fields=[];phase=[];last_force=np.zeros(2)
 meta=dict(mesh_file=str(path.resolve()),mesh_sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest(),online=online,complete=False,rows=rows,physics=o.material,mode=o.mode,task=o.task,steps_requested=o.steps,source=str(robot/'g1.xml'),policy=str(ROOT/'scenes/g1/policy/policy.onnx'),actual_policy_calls=0)
 meta['mesh_identity']='diagfix candidate (not default)' if o.mesh_override and Path(o.mesh_override).name=='compact_Z4B_diagfix.npz' else 'explicit candidate' if o.mesh_override else 'default compact_Z4B'
 meta['git_commit']=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip()
 meta['visualization_capture_only']=bool(video.surface_pair is not None)
 meta["backend_environment_effective"]={k:os.environ.get(k) for k in online.get("backend_environment",{})}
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
   tick=time.perf_counter();aa=cp.cuda.Event();bb=cp.cuda.Event();aa.record();aa.synchronize();cmd=command(i)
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
   capture=i in (0,499,999,o.steps-1) or (o.capture_window and 900<=i<=1000)
   audit=i in (0,499,999,o.steps-1)
   if capture:
    old=[p.q.get() for p in pair.pads];prior=[p.pose.get() for p in pair.pads]
    tick=time.perf_counter();aa.record();aa.synchronize()
   watchdog.arm();signal.alarm(180);mj.mj_step(m,d);watchdog.disarm();signal.alarm(0);bb.record();bb.synchronize();wall=1000*(time.perf_counter()-tick)
   nat=np.zeros(2)
   for ci,c in enumerate(d.contact):
    if gnd not in c.geom:continue
    body=m.geom_bodyid[c.geom[0] if c.geom[1]==gnd else c.geom[1]]
    while body and body not in feet:body=m.body_parentid[body]
    if body in feet:
     w=np.zeros(6);mj.mj_contactForce(m,d,ci,w);nat[feet.index(body)]+=(1 if c.geom[0]==gnd else -1)*(c.frame.reshape(3,3).T@w[:3])[2]
   metric=np.zeros((2,12));delivery=np.zeros((2,2),'i');wrenches=[];hall=[]
   for j,site in enumerate(sites):
    start=int(m.sensor(('left','right')[j]+'_force_hall').adr[0]);raw=d.sensordata[start:start+342];R=d.site_xmat[site].reshape(3,3);wrenches.append(np.r_[R@raw[:3],R@raw[3:6]].tolist());hall.append(raw[6:].reshape(112,3).copy());lib.pilot_trace(d._address,j,metric[j].ctypes.data);lib.read_g1_delivery(d._address,j,delivery[j].ctypes.data)
   if (delivery[:,0]==i).all():fields.append(np.vstack(hall));phase.append(i)
   rows.append(dict(i=i,wall_ms=wall,event_ms=cp.cuda.get_elapsed_time(aa,bb),command=cmd,position=d.qpos[:3].tolist(),quat=d.qpos[3:7].tolist(),velocity=d.qvel[:6].tolist(),native_Fz_N=nat.tolist(),wrenches=wrenches,check=metric[:,9:12].tolist(),delivery=delivery.tolist()))
   video.add(i,d,wrenches,1e6*np.vstack(hall),speed_m_s=float(np.linalg.norm(d.qvel[:2])),native_N=float(np.max(np.abs(nat))))
   last_force=np.abs(np.array(wrenches)[:,2])
   exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
   for j in (0,1):lib.primary_exit_info(d._address,j,exits[j].ctypes.data)
   rows[-1]['primary_exit_info']=exits.tolist();rows[-1]['Hall_224_T']=np.vstack(hall).tolist()
   rows[-1]['joint_qpos']=d.qpos.tolist();rows[-1]['ctrl']=d.ctrl.tolist()
   if audit:
    from independent import check
    cpu=[]
    for j,p in enumerate(pair.pads):
     ss=dict(u_mm=p.q.get(),previous_u_mm=old[j],pose=p.pose.get(),previous_pose=prior[j])
     with np.load(path) as mesh:z=check(ss,mesh,.001,material=dict(bulk_E_MPa=.1601,film_E_MPa=.330,bulk_nu=.49,film_nu=.49) if o.material=='nominal' else None)
     z['published_force_diff_N']=float(np.linalg.norm(np.array(z['force_world_N'])-np.array(wrenches[j][:3])))
     z['online_pass']=bool(z['max_N']<=online['max_N'] and z['published_force_diff_N']<1e-9 and z['min_J']>0 and z['minimum_surface_d_mm']>0)
     cpu.append(z)
    rows[-1]['independent_cpu']=cpu
   if capture:
    np.savez_compressed(dest/(tag+f'_f{i}.npz'),u=[p.q.get() for p in pair.pads],previous=old,prior=prior,pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)
   if i%100==0:video.save(False)
   if i%20==0:save()
   if (o.mode==3 and max(abs(nat))>0.) or not np.isfinite(hall).all() or not (metric[:,9]<=online["max_N"]).all() or not (metric[:,10:12]>0).all():raise RuntimeError('physical gate')
   if d.qpos[2]<.48:raise RuntimeError('pelvis fell')
  meta['complete']=True
 except Exception as exc:
  meta.update(error=repr(exc),failed_frame=i,failed_wall_ms=1000*(time.perf_counter()-tick))
  np.savez_compressed(dest/(tag+f'_failed_f{i}.npz'),u=[p.q.get() for p in pair.pads],previous=[p.previous.get() for p in pair.pads],prior=[p.prior.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)
 finally:
  watchdog.disarm();signal.alarm(0);video.save(meta['complete'])
  meta['force_limit_N']=o.force_limit
  meta['max_force_N']=float(max((max(abs(np.array(r['wrenches'])[:,2])) for r in rows),default=0.))
  meta['delivered_frames']=phase;save();np.savez_compressed(out.with_suffix('.npz'),field_T=np.array(fields),steps=phase);pair.close()
 return meta['complete']
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('task',choices=['walk','stand','brake','speed','turn']);p.add_argument('steps',type=int);p.add_argument('--mode',type=int,choices=[1,3],default=3);p.add_argument('--grid',choices=['Z4B'],default='Z4B');p.add_argument('--material',choices=['nominal','calibrated'],default='calibrated');p.add_argument('--output');p.add_argument('--force-limit',type=float);p.add_argument('--mesh-override',type=Path);p.add_argument('--capture-window',action='store_true');p.add_argument('--policy-override',type=Path);p.add_argument('--baseline-transport',action='store_true');sys.exit(0 if run(p.parse_args()) else 2)
