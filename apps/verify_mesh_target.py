"""Prescribed dual-pad full-3D FEM validation, not a free grasp benchmark."""
import argparse,ctypes as ct,json,os,sys,time,hashlib,subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'adapters/python'),str(ROOT/'apps/verification')]
import mujoco as mj
import fr3_mount
from unified import NativePair,mesh_path,cp
def run(args):
 if args.production_flags:
  profile=json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3']
  for key in profile.get('disabled_backend',[]):os.environ.pop(key,None)
  os.environ.update(profile['backend_environment'])
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 name=args.backend+'_static' if args.case=='flat' else args.backend+'_concave'
 provenance={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip(),
             'command':sys.argv,'backend_environment':{k:v for k,v in os.environ.items() if k.startswith(('TACTILE_','FR3_'))},'source_sha256':{},'binary_sha256':{},'inputs_sha256':{}}
 for file in [Path(__file__),ROOT/'adapters/python/unified.py']:
  provenance['source_sha256'][str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
 for file in [ROOT/'build/libtactile_sim.so',ROOT/'build/libtactile_mujoco.so']:
  provenance['binary_sha256'][file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
 for file in [ROOT/'configs/default_runtime.json',ROOT/'configs/calibrated_shared_material.json',
              ROOT/'configs/fr3_v11_sensor_cal.json',ROOT/'scenes/fr3'/fr3_mount.DYNAMIC_SCENE,mesh_path('fr3','online')]+([Path(args.stl)] if args.stl else []):
  provenance['inputs_sha256'][str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
 provenance['pure_ipc']=dict(enabled=os.getenv('TACTILE_MESH_PURE_IPC')=='1',c_fv=float(os.getenv('TACTILE_PURE_C_FV','.5')),c_vf=float(os.getenv('TACTILE_PURE_C_VF','.5')),c_ee=float(os.getenv('TACTILE_PURE_C_EE','.35')))
 result={'provenance':provenance,'stage':'P2 prescribed full-3D FEM','backend':args.backend,'complete':False,'rows':[],
         'scope':'prescribed pad positions and fixed rigid target; NOT a successful free grasp or P4 speed acceptance'}
 target_half=np.array([.03125,.00390625,.03125]) if args.fixture=='box' else np.array([.005,.005,.03125])
 if args.target_half_mm is not None:target_half=np.array(args.target_half_mm)*.001
 if args.fixture!='box' and args.case!='flat':raise ValueError('curved fixture requires flat case')
 result['fixture']=args.fixture
 root=ET.parse(ROOT/'scenes/fr3'/fr3_mount.DYNAMIC_SCENE).getroot()
 root.find('compiler').set('meshdir',str(ROOT/'scenes/fr3/assets'))
 root.find('option').set('timestep','.001')
 if args.backend=='mesh':
  asset=root.find('asset')
  from itertools import product
  xyz=np.array(list(product((-1.,1.),repeat=3)))*target_half
  # Six consistently connected quads; builder verifies/reorients winding.
  faces=[]
  for axis in range(3):
   others=[a for a in range(3) if a!=axis]
   for side in (-1,1):
    corners=[]
    for b,c in ((-1,-1),(1,-1),(1,1),(-1,1)):
     vertex=np.zeros(3);vertex[axis]=side;vertex[others[0]]=b;vertex[others[1]]=c
     corners.append(int(np.flatnonzero((np.sign(xyz)==vertex).all(1))[0]))
    faces.extend([corners[:3],[corners[0],corners[2],corners[3]]])
  if args.case=='concave':
   cells={(x,y,z) for x in (-1,0) for y in (-1,0) for z in (-1,0) if not(x==-1 and z==-1)}
   vertices=[];triangles=[];lookup={}
   def vi(p):
    p=tuple(p)
    if p not in lookup:lookup[p]=len(vertices);vertices.append(np.array(p)*.020)
    return lookup[p]
   for c in sorted(cells):
    for a in range(3):
     b,h=(a+1)%3,(a+2)%3
     for sign in (-1,1):
      other=list(c);other[a]+=sign
      if tuple(other) in cells:continue
      corners=[]
      for u,v in ((0,0),(1,0),(1,1),(0,1)):
       p=list(c);p[a]+=int(sign>0);p[b]+=u;p[h]+=v;corners.append(vi(p))
      if sign>0:triangles.extend([corners[:3],[corners[0],corners[2],corners[3]]])
      else:triangles.extend([[corners[0],corners[2],corners[1]],[corners[0],corners[3],corners[2]]])
   xyz=np.asarray(vertices);faces=triangles
  if args.stl:
   ET.SubElement(asset,'mesh',name='touch_target',file=str(Path(args.stl).resolve()),
                 scale=' '.join([str(args.stl_scale)]*3))
  else:
   ET.SubElement(asset,'mesh',name='touch_target',vertex=' '.join(map(str,xyz.ravel())),face=' '.join(map(str,np.array(faces).ravel())))
 body=ET.SubElement(root.find('worldbody'),'body',name='prescribed_target',mocap='true',pos='0 0 0')
 common=dict(name='object_native',contype='0',conaffinity='0',mass='.15')
 if args.backend=='mesh':ET.SubElement(body,'geom',type='mesh',mesh='touch_target',**common)
 elif args.backend=='sphere':ET.SubElement(body,'geom',type='sphere',size=str(target_half[0]),**common)
 elif args.backend=='cylinder':ET.SubElement(body,'geom',type='cylinder',size='.005 .03125',**common)
 else:ET.SubElement(body,'geom',type='box',size=' '.join(map(str,target_half)),**common)
 if args.case=='concave':
  if args.backend!='mesh':raise ValueError('concave case requires mesh')
  remote=ET.SubElement(root.find('worldbody'),'body',name='remote_target',mocap='true',pos='0 0 10')
  ET.SubElement(remote,'geom',name='object_far',type='mesh',mesh='touch_target',contype='0',conaffinity='0')
 ext=ET.SubElement(ET.SubElement(root,'extension'),'plugin',plugin='tactile.unified')
 sensors=ET.SubElement(root,'sensor')
 nodes=len(np.load(mesh_path('fr3','online'))['xyz_mm'])
 for side in ('left','right'):
  instance=ET.SubElement(ext,'instance',name=side)
  for k,v in dict(face=side+'_face',target='object_far' if args.case=='concave' and side=='right' else 'object_native',nodes=str(nodes),profile='fr3').items():
   ET.SubElement(instance,'config',key=k,value=v)
  ET.SubElement(sensors,'plugin',instance=side)
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));lib=ct.CDLL(str(ROOT/'build/libtactile_mujoco.so'));ptr=ct.c_void_p
 lib.pilot_trace.argtypes=[ptr,ct.c_int,ptr]
 model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mj.MjData(model)
 home=np.array([0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4])
 gap=fr3_mount.JAW_ZERO_M+target_half[1]+.00015
 data.qpos[:7]=home;data.qpos[7:9]=gap;data.ctrl[:9]=data.qpos[:9]
 mj.mj_kinematics(model,data);sites=[model.site(side+'_face').id for side in ('left','right')]
 data.mocap_pos[0]=data.site_xpos[sites].mean(0)-np.asarray(getattr(args,"grasp_offset_mm",[0.,0.,0.]))*.001
 if args.case=='concave':
  from scipy.spatial.transform import Rotation
  R=data.site_xmat[sites[0]].reshape(3,3)
  origin=data.site_xpos[sites[0]]-.0074*R[:,2]
  corner=origin+R@np.array([.010003,0,.0075])
  data.mocap_pos[0]=corner
  data.mocap_quat[0]=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
 mj.mj_kinematics(model,data)
 target=model.geom('object_native').id
 def pose(site):
  g=model.geom('object_far').id if args.case=='concave' and site==sites[1] else target
  R=data.site_xmat[site].reshape(3,3);B=data.geom_xmat[g].reshape(3,3)
  return np.r_[(B.T@R).ravel(),1000*R.T@(data.geom_xpos[g]-data.site_xpos[site]+.0074*R[:,2])]
 opts=dict(json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3'])
 opts.update(graph=int(args.graph),max_N=args.tolerance,fp32=0 if args.precision=='clean64' else 1,cached_lu=0,compact_features=0,lean_output=False)
 # An explicitly strict reference must not inherit production-only solver defaults.
 if args.precision=='clean64' and not args.production_flags:
  opts['backend_environment']={}
  # The online polish floor (1e-4 N) is invalid for this strict 1e-6 N
  # reference. Disable optional polishing, retaining the exact stopping gate.
  os.environ.pop('TACTILE_WITNESS_POLISH',None)
  os.environ.pop('TACTILE_WITNESS_POLISH_MIN_N',None)
 result['solver_options']=opts
 os.environ['TACTILE_EXPERIMENTAL_MESH']='1'
 kwargs=dict(family='fr3',mode='online',kind='auto' if args.backend=='mesh' else args.backend,seeds=[(pose(i),None) for i in sites],
             object_geom_name='object_native',subdiv=args.subdiv,compensate=True)
 if args.backend=='mesh':kwargs['mesh_environment']=args.environment
 if args.backend=='sphere':kwargs['sphere_radius_mm']=target_half[0]*1000
 if args.backend=='box' and args.sharp_box:kwargs['box_edge_mm']=0.
 pair=None;run_started=time.perf_counter()
 try:
  pair=NativePair(lib,model,data,solver_options=opts,**kwargs)
  provenance["backend_environment_after_bind"]={k:os.environ.get(k) for k in opts.get("backend_environment",{})}
  result['geometry']=[p.mesh_diagnostic for p in pair.pads]
  scene=out/(name+'.xml');mj.mj_saveLastXML(str(scene),model)
  provenance['scene_sha256']=hashlib.sha256(scene.read_bytes()).hexdigest()
  depths=[]
  if args.depths_mm:
   last=-.15
   for goal in args.depths_mm:
    if goal<last:raise ValueError('depth schedule must increase')
    segment=np.linspace(last,goal,max(1,int(np.ceil((goal-last)/.02)))+1)[1:]
    depths.extend(segment.tolist());last=goal
  else:depths=[-.15+.02*(i+1) for i in range(args.steps)]
  for frame,depth_mm in enumerate(depths):
   # 20 um per step, no large penetration seed jump.
   data.qpos[:7]=home
   closure=min(frame+1,10) if args.slide_mm else frame+1
   data.qpos[7:9]=gap if args.case=='concave' else gap-(depth_mm+.15)*.001
   if args.slide_mm and args.case=='flat':
    amount=np.clip((frame-9)/max(args.steps-10,1),0,1)*args.slide_mm*.001
    data.mocap_pos[0]=data.site_xpos[sites].mean(0)+amount*data.site_xmat[sites[0]].reshape(3,3)[:,0]
   if args.case=='concave':data.mocap_pos[0]=corner-R@np.array([0,0,(frame+1)*20.e-6])
   data.qvel[:9]=0;data.ctrl[:9]=data.qpos[:9];mj.mj_kinematics(model,data)
   from surface_witness import previous
   history=previous(pair,model,data)
   start,end=cp.cuda.Event(),cp.cuda.Event()
   start.record();tick=time.perf_counter()
   mj.mj_step(model,data)
   end.record();end.synchronize();wall=(time.perf_counter()-tick)*1000
   field=data.sensordata.reshape(2,33).copy()
   trace=np.zeros((2,12))
   for side in (0,1):lib.pilot_trace(data._address,side,trace[side].ctypes.data)
   native=0.
   fingers={model.body('fr3_leftfinger').id,model.body('fr3_rightfinger').id}
   for contact in data.contact:
    a,b=contact.geom
    if target in (a,b) and (model.geom_bodyid[a] in fingers or model.geom_bodyid[b] in fingers):
     native+=1
   row=dict(frame=frame,depth_mm=depth_mm,wall_ms=wall,gpu_event_span_ms=float(cp.cuda.get_elapsed_time(start,end)),
            wrench=field[:,:6].tolist(),Hall_uT=(field[:,6:]*1e6).tolist(),trace=trace.tolist(),
            native_finger_contacts=int(native))
   if args.backend=='mesh':
    lib.mesh_contact_diagnostics.argtypes=[ptr,ct.c_int,ptr]
    checks=[];owners=[]
    for side in (0,1):
     info=np.zeros(3)
     if lib.mesh_contact_diagnostics(data._address,side,info.ctypes.data):raise RuntimeError('mesh cache diagnostics')
     checks.append(dict(invalid_faces=int(info[0]),geometry_owners=int(info[1])));owners.append(info[2])
    row['mesh_cache_diagnostics']=checks
    lib.mesh_face_stats.argtypes=[ptr,ct.c_int,ptr]
    detail=[]
    for side,pad in enumerate(pair.pads):
     with pad.stream:
      buf=cp.empty((len(pad.faces),7),'d')
      if lib.mesh_face_stats(data._address,side,buf.data.ptr):raise RuntimeError('face diagnostics')
      detail.append(buf.get())
    row['pair_count_total']=int(sum(x[:,4].sum() for x in detail))
    row['pair_count_max_per_sample']=int(max(x[:,5].max() for x in detail))
    row['overflow']=int(sum(x[:,6].sum() for x in detail))
    row['candidate_count_max']=int(max(x[:,3].max() for x in detail))
    row['failure_faces']=[dict(side=j,face=int(x[0]),reason=int(x[1]),min_d_mm=float(x[2])) for j,b in enumerate(detail) for x in b if x[1]!=0]
    if row['overflow']:raise RuntimeError('explicit contact overflow')
    row['shared_geometry']=bool(owners[0]==owners[1])
    if any(v['invalid_faces'] for v in checks):raise RuntimeError('mesh cache/pair capacity or certification failure')
   exits=np.zeros((2,2),dtype='i')
   lib.primary_exit_info.argtypes=[ptr,ct.c_int,ptr]
   for side in (0,1):lib.primary_exit_info(data._address,side,exits[side].ctypes.data)
   row['primary_exit_info']=exits.tolist()
   if os.getenv('TACTILE_PROFILE_STAGES')=='1':
    lib.native_stage_times.argtypes=[ptr,ct.c_int,ptr];stages=np.zeros((2,19))
    for side in (0,1):lib.native_stage_times(data._address,side,stages[side].ctypes.data)
    row['PhaseSpan']=stages.tolist()
   result['rows'].append(row)
   if args.save_all or frame in (0,len(depths)-1) or (args.depths_mm and any(abs(depth_mm-x)<1e-10 for x in args.depths_mm)):
    extra={}
    if all(getattr(p,'surface_primitive_force_buffer',None) is not None for p in pair.pads):extra['primitive_face_force_N']=[p.surface_primitive_force_buffer.get() for p in pair.pads]
    np.savez_compressed(out/(name+f'_f{frame}.npz'),u=[p.q.get() for p in pair.pads],
        previous=[s[0] for s in history],prior=[s[1] for s in history],anchor=[s[2] for s in history],
        contact_force=[np.zeros(p.surface_force_buffer.shape) if getattr(p,'mesh_pure_ipc',False) else p.surface_force_buffer.get() for p in pair.pads],
        pose=[p.pose.get() for p in pair.pads],rule=[p.rule.get() for p in pair.pads],
        wrench=field[:,:6],Hall_T=field[:,6:],target_half_m=target_half,step_dt_s=model.opt.timestep,**extra)
   if not np.isfinite(field).all() or not (trace[:,9]<=opts['max_N']).all() or not (trace[:,10:12]>0).all() or native:
    raise RuntimeError('physical gate failed')
  if args.graph:
   lib.audit_newton_graph.argtypes=[ptr,ct.c_int,ptr]
   audit=[]
   for side in (0,1):
    counts=np.zeros(5,dtype='i')
    if lib.audit_newton_graph(data._address,side,counts.ctypes.data):raise RuntimeError('graph audit unavailable')
    audit.append(dict(zip(['nodes','host','memcpy','conditional','child'],map(int,counts))))
   result['graph_audit']=audit
   if any(a['host'] for a in audit):raise RuntimeError('HOST node in mesh Newton graph')
  result['complete']=True
 except Exception as exc:
  result['failed_wall_ms']=1000*(time.perf_counter()-tick) if 'tick' in locals() else None
  result['error']=repr(exc);result['failed_frame']=locals().get('frame');result['failed_depth_mm']=locals().get('depth_mm')
  if pair:
   if args.backend=='mesh':
    lib.mesh_face_stats.argtypes=[ptr,ct.c_int,ptr];post=[]
    for side,pad in enumerate(pair.pads):
     with pad.stream:
      buf=cp.empty((len(pad.faces),7),'d')
      if lib.mesh_face_stats(data._address,side,buf.data.ptr):raise RuntimeError('failed-state face diagnostics')
      post.append(buf.get())
    np.savez_compressed(out/(name+'_failed_face_diagnostics.npz'),faces=post)
    result['failure_faces_after_exception']=[dict(side=j,face=int(x[0]),reason=int(x[1]),min_d_mm=float(x[2])) for j,b in enumerate(post) for x in b if x[1]!=0 or not (x[2]>0)]
    result['failure_face_scope']='post-exception cache; rollback may have recertified other trials; not a preserved first-error event'
   class Iteration(ct.Structure):
    _fields_=[(k,ct.c_double) for k in 'max_N l2_N min_J gap_mm defect du alpha'.split()]+[('backtracks',ct.c_int)]
   class Log(ct.Structure):
    _fields_=[(k,ct.c_int) for k in 'status nit factors syncs'.split()]+[('iterations',Iteration*96)]
   result['failed_traces']=[]
   for side in (0,1):
    ll=Log();counts=(ct.c_int*8)();lib.failure_trace.argtypes=[ptr,ct.c_int,ct.POINTER(Log),ct.POINTER(ct.c_int)]
    lib.failure_trace(data._address,side,ct.byref(ll),counts)
    result['failed_traces'].append(dict(status=ll.status,iterations=[{k:(getattr(v,k) if np.isfinite(getattr(v,k)) else None) for k,_ in Iteration._fields_} for v in ll.iterations[:ll.nit]]))
   np.savez_compressed(out/(name+'_failed_state.npz'),u=[p.q.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],qpos=data.qpos,qvel=data.qvel)
 finally:
  result['run_wall_ms_including_setup_and_recording']=1000*(time.perf_counter()-run_started)
  if pair:pair.close()
  if result['rows']:
   for metric in ('wall_ms','gpu_event_span_ms'):
    a=np.array([r[metric] for r in result['rows']])
    result[metric]={'avg':float(a.mean()),'p50':float(np.quantile(a,.5)),'p99':float(np.quantile(a,.99))}
  if result.get('failed_wall_ms') is not None and result.get('rows'):
   x=np.array([r['wall_ms'] for r in result['rows']]+[result['failed_wall_ms']]);result['wall_ms_including_failed_attempt']={'avg':float(x.mean()),'p50':float(np.median(x)),'p99':float(np.quantile(x,.99))}
  (out/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
 print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
 return 0 if result['complete'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('backend',choices=['box','mesh','sphere','cylinder']);p.add_argument('--steps',type=int,default=10)
 p.add_argument('--grasp-offset-mm',nargs=3,type=float,default=[0,0,0]);p.add_argument('--depths-mm',nargs='+',type=float);p.add_argument('--target-half-mm',nargs=3,type=float);p.add_argument('--fixture',choices=['box','sphere','cylinder'],default='box');p.add_argument('--production-flags',action='store_true');p.add_argument('--tolerance',type=float,default=.001);p.add_argument('--sharp-box',action='store_true');p.add_argument('--save-all',action='store_true');p.add_argument('--slide-mm',type=float,default=0.);p.add_argument('--stl');p.add_argument('--stl-scale',type=float,default=.001);p.add_argument('--environment',choices=['disabled','exact_convex','convex_hull_proxy'],default='disabled');p.add_argument('--case',choices=['flat','concave'],default='flat');p.add_argument('--subdiv',type=int,default=3);p.add_argument('--graph',type=int,default=0)
 p.add_argument('--precision',choices=['clean64','production'],default='clean64');p.add_argument('--output',required=True)
 sys.exit(run(p.parse_args()))

