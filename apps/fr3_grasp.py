"""Full FR3, closed-loop joint actuators, a free object and native environmental contacts."""
import argparse,ctypes as ct,json,os,sys,time,hashlib,subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from recording import VideoTrace
from task_scoring import grip,insertion,VERSION
from scipy.spatial.transform import Rotation
import signal
def _timeout(signum,frame):raise TimeoutError("single step exceeded 180 s")
signal.signal(signal.SIGALRM,_timeout)
E=Path(__file__).resolve().parent;ROOT=E.parent;A=ROOT/'scenes/fr3'
sys.path.insert(0,str(ROOT/'adapters/python'))
from unified import NativePair,mesh_path,cp
import mujoco as mj
def run(args):
 manifest_path=getattr(args,'object_manifest',None)
 manifest=json.loads(Path(manifest_path).read_text()) if manifest_path else None
 if manifest:
  base=Path(manifest_path).resolve().parent
  args.mesh_file=str(base/manifest['mesh_file']);args.mesh_scale=manifest['mesh_scale'];args.mesh_half_mm=manifest['grip_half_mm'];args.mesh_environment='disabled'
  manifest['coacd_parts']=[str(base/x) for x in manifest['coacd_parts']]
  if not manifest.get('width_within_62mm',True):raise ValueError('manifest grip width exceeds 62mm')
  if args.initial_clamp_N is None:args.initial_clamp_N=manifest['initial_clamp_N']
 target_name='object_visual' if manifest else 'object_native'
 mesh_file=getattr(args,'mesh_file',None)
 mesh_backend=bool(mesh_file)
 if mesh_backend and args.task not in ('hold150','hold500','smoke'):raise ValueError('mesh task requires explicit supported scoring/geometry contract')
 step_ratio=args.dt_ms
 if args.duration_s is not None:args.steps=round(args.duration_s*1000/args.dt_ms)
 if not 0<args.dt_ms<=1:raise ValueError('dt-ms must be in (0,1]')
 kind={'cylinder':'cylinder','sphere':'sphere'}.get(args.task,'box')
 shape={'box':[.006,.0025,.010],'sphere':[.005],'cylinder':[.005,.010]}[kind]
 if mesh_backend or getattr(args,'payload_half_mm',None) is not None:
  shape=list(np.asarray(args.mesh_half_mm if mesh_backend else args.payload_half_mm,dtype=float)*.001)
  if min(shape)<=0:raise ValueError('positive mesh half extents required')
 half_height=.005 if kind=='sphere' else shape[2]
 payload_offset=np.array([0.,0.,-.008 if args.task.startswith('usb') else 0.])
 mass=(manifest['mass_kg'] if manifest else (.5 if args.task=='hold500' else .15 if args.task=='hold150' else .05))
 if manifest:payload_offset=-np.asarray(manifest['grasp_center_mm'])*.001
 start_force=8. if args.task.startswith('usb') else 14. if mass==.5 else (4. if kind=='box' else 3.)
 if getattr(args,'initial_clamp_N',None) is not None:
  if not 0<args.initial_clamp_N<=70:raise ValueError('initial clamp must be in (0,70] N')
  start_force=args.initial_clamp_N
 home=np.array([0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4])
 root=ET.parse(A/'fr3_v11_dynamic.xml').getroot();root.find('option').set('timestep',str(args.dt_ms*.001));root.find('compiler').set('meshdir',str(A/'assets'))
 default=ET.SubElement(root.find('worldbody'),'body',name='free_payload')
 ET.SubElement(default,'freejoint',name='payload_joint')
 fmt=lambda a:' '.join(format(float(x),'.12g') for x in a)
 if mesh_backend:
  ET.SubElement(root.find('asset'),'mesh',name='payload_original_mesh',file=str(Path(mesh_file).resolve()),scale=fmt([args.mesh_scale]*3))
  ET.SubElement(default,'geom',name=target_name,type='mesh',mesh='payload_original_mesh',mass='0' if manifest else str(mass),contype='0' if manifest else '4',conaffinity='0' if manifest else '8',friction='.6 .001 .001')
  if manifest:
   ET.SubElement(default,'inertial',pos=fmt(manifest['inertial_pos_m']),mass=str(mass),fullinertia=fmt(manifest['fullinertia_kg_m2']))
   for number,part in enumerate(manifest['coacd_parts']):
    label=f'object_coll_{number}'
    ET.SubElement(root.find('asset'),'mesh',name=label,file=part,scale=fmt([args.mesh_scale]*3))
    ET.SubElement(default,'geom',name=label,type='mesh',mesh=label,mass='0',contype='4',conaffinity='8',rgba='.3 .3 .3 0',friction='.6 .001 .001')
 else:
  ET.SubElement(default,'geom',name='object_native',type=kind,size=fmt(shape),mass=str(mass),contype='4',conaffinity='8',friction='.6 .001 .001')
 ext=ET.SubElement(ET.SubElement(root,'extension'),'plugin',plugin='tactile.unified')
 sensors=ET.SubElement(root,'sensor');nodes=len(np.load(mesh_path('fr3','online'))['xyz_mm'])
 for side in ('left','right'):
    inst=ET.SubElement(ext,'instance',name=side)
    for key,val in dict(face=side+'_face',target=target_name,nodes=str(nodes),profile='fr3').items():ET.SubElement(inst,'config',key=key,value=val)
    ET.SubElement(sensors,'plugin',instance=side)
 plugin=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));ptr=ct.c_void_p
 lib.pilot_trace.argtypes=[ptr,ct.c_int,ptr];lib.native_search_counts.argtypes=[ptr,ct.c_int,ptr]
 for act in root.findall('.//actuator/position'):
    if act.get('name','').startswith('jaw'):act.set('forcerange','-70 70')
 if args.task=='switch':
    second=ET.SubElement(root.find('worldbody'),'body',name='second_payload')
    ET.SubElement(second,'freejoint',name='second_joint')
    ET.SubElement(second,'geom',name='second_object',type='box',size=fmt(shape),mass=str(mass),contype='4',conaffinity='8',friction='.6 .001 .001')
 def make():
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mj.MjData(m);sites=[m.site(s+'_face').id for s in ('left','right')]
    d.qpos[:7]=home;d.qpos[7:9]=.0056+(shape[1] if kind=='box' else shape[0])+.00015
    d.ctrl[:9]=d.qpos[:9];mj.mj_kinematics(m,d)
    return m,d,sites
 m,d,sites=make();mid=d.site_xpos[sites].mean(0)
 ring=ET.SubElement(root.find('worldbody'),'geom',name='test_table',type='box',size='.12 .10 .010',pos=fmt(mid+payload_offset-[0,0,half_height+.010]),contype='8',conaffinity='4',friction='.7 .001 .001')
 if args.task in ('insert','usb_align','usb_insert'):
    # .2 mm total clearance in x and y; four native environmental walls.
    center=mid+np.array([.025,0,.015]);half=np.array([.0061,.0026])
    for axis in range(2):
     for sign in (-1,1):
      size=np.array([.012,.012,.010]);size[axis]=.002
      pos=center.copy();pos[axis]+=sign*(half[axis]+.002)
      size[1-axis]=half[1-axis]+.004
      ET.SubElement(root.find('worldbody'),'geom',name=f'hole_{axis}_{sign}',type='box',size=fmt(size),pos=fmt(pos),contype='8',conaffinity='4')
 m,d,sites=make();obj=m.geom(target_name).id;bid=m.geom_bodyid[obj];table=m.geom('test_table').id
 adr=m.joint('payload_joint').qposadr[0];d.qpos[adr:adr+3]=mid+payload_offset;d.qpos[adr+3:adr+7]=[1,0,0,0];mj.mj_kinematics(m,d)
 if args.task=='switch':
    aa=m.joint('second_joint').qposadr[0];d.qpos[aa:aa+3]=mid+[.045,0,0];d.qpos[aa+3:aa+7]=[1,0,0,0];mj.mj_kinematics(m,d)
 fingers=[m.body('fr3_'+s+'finger').id for s in ('left','right')]
 fm=[float(m.body_subtreemass[i])*1000 for i in fingers]
 if not all(43<=w<=45 for w in fm):raise ValueError(('finger mass',fm))
 def pose(i):
    r=d.site_xmat[i].reshape(3,3);b=d.geom_xmat[obj].reshape(3,3)
    return np.r_[(b.T@r).ravel(),1000*r.T@(d.geom_xpos[obj]-d.site_xpos[i]+.0074*r[:,2])]
 opts=dict(family='fr3',mode='online',kind=kind,seeds=[(pose(i),None) for i in sites],compensate=True,object_geom_name=target_name)
 if kind=='box':opts['box_search']=(2,1,1)
 opts['subdiv']=json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3']['surface_subdiv_by_kind'].get(kind,7)
 online=json.loads((ROOT/"configs/default_runtime.json").read_text())["fr3"]
 if args.task.startswith('pull_'):os.environ['TACTILE_FR3_NEAR_WITNESS']='1'
 online=dict(online)
 if getattr(args,'solver_tolerance',None) is not None:online['max_N']=args.solver_tolerance
 if getattr(args,'clean64',False):online.update(fp32=0,cached_lu=0,compact_features=0);opts['subdiv']=args.mesh_subdiv
 if kind=='box' and getattr(args,'sharp_box',False):opts['box_edge_mm']=0.
 if mesh_backend:
  os.environ['TACTILE_EXPERIMENTAL_MESH']='1'
  opts.pop('box_search',None);opts.update(kind='auto',mesh_environment=args.mesh_environment,subdiv=args.mesh_subdiv)
  online=dict(online,fp32=int(getattr(args,"mesh_production_flags",False) and not(getattr(args,"clean64",False) or getattr(args,"mesh_cached64",False))),cached_lu=int(not getattr(args,"clean64",False) and (getattr(args,"mesh_production_flags",False) or getattr(args,"mesh_cached64",False))),compact_features=0)
 pair=NativePair(lib,m,d,solver_options=online,**opts)
 # The controller uses only the set point, encoders and measured pad wrenches.
 # Payload and jaw relative motion is scored after stepping.
 jaw=d.ctrl[7:9].copy();setforce=start_force;alarms=[];action_failures=[];previous_snapshot=None;switched=False;prev=np.zeros((2,6));rows=[]
 object_offset=np.zeros(3);integral_cart=np.zeros(3);admit=np.zeros(3);turn=np.zeros(3);previous_shear=np.zeros(2);alarm_latched=False
 quat0=d.site_xmat[sites[0]].reshape(3,3).copy();goals=home.copy()
 tag=args.task+'_'+str(round(args.steps*step_ratio))+'_'+args.tag
 dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
 dst=dest/(tag+'.json');scene=dest/(tag+'.xml')
 if dst.exists() or scene.exists():raise FileExistsError(tag)
 scene.write_bytes(ET.tostring(root,encoding='utf-8'));mj.mj_saveLastXML(str(scene),m)
 video=VideoTrace(dest/(tag+'_video_traj.npz'),scene,'fr3',dt_s=m.opt.timestep);video.bind_surface(pair)
 from runtime_guard import StepWatchdog
 watchdog=StepWatchdog(dst.with_suffix('.timeout.json'))
 diag=dict(scoring_version=VERSION,object_mass_kg=mass,payload_initial_offset_mm=(1000*payload_offset).tolist(),complete=False,task=args.task,steps_requested=args.steps,pad_masses_g=fm,dt=m.opt.timestep,controller='tactile wrench and joint encoders',external_pull_ramp_ms=args.pull_ramp_ms,rows=rows)
 if mesh_backend:
  diag['mesh_geometry']=[p.mesh_diagnostic for p in pair.pads]
  diag['provenance']=dict(git_commit=(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip()),source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'adapters/python/unified.py']},mesh_sha256=hashlib.sha256(Path(mesh_file).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(plugin.read_bytes()).hexdigest())
 diag['object_manifest']=manifest
 diag['solver_options']=online
 diag.setdefault('provenance',dict(git_commit=(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip()),source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'adapters/python/unified.py']},binary_sha256=hashlib.sha256(plugin.read_bytes()).hexdigest()))
 diag['adaptive_profile']=args.adaptive_profile
 diag['preload_N']=args.preload_N
 diag['visualization_capture_only']=bool(video.surface_pair is not None)
 def save():
    part=dst.with_suffix('.tmp');part.write_text(json.dumps(diag,allow_nan=False));part.replace(dst)
 def ramp(i,t,dur):
  x=np.clip((i-t)/dur,0.,1.)
  return x*x*x*(10-15*x+6*x*x) if args.task.startswith('usb') else x
 try:
    for step in range(args.steps):
       i=step*step_ratio
       tick=time.perf_counter();ev0=cp.cuda.Event();ev1=cp.cuda.Event();ev0.record();ev0.synchronize()
       fast=args.task in ('sphere','cylinder','smoke','usb_align','usb_insert')
       lift0=170 if fast else 450;lift_steps=220 if fast else 400
       target=mid+[.055*ramp(i,400,250) if args.task=='cylinder' else 0.,0.,.035*ramp(i,lift0,lift_steps)]
       if args.task in ('insert','usb_align','usb_insert'):
          target=mid+([.025*ramp(i,550,550),0.,.050*ramp(i,100,400)-(.014*ramp(i,1400,900) if args.task=='usb_insert' else 0.)] if args.task.startswith('usb') else [.025*ramp(i,1200,700),0.,.035*ramp(i,450,400)-.017*ramp(i,2400,700)])
          if 1100<=i<1400 and min(abs(prev[:,2]))>1.:
             # Observe a held-box center from force/moment centers of pressure.
             # The contact height comes from jaw encoders and known box size.
             # No free-payload pose or simulated slip enters this observer.
             hand=d.site_xpos[sites].mean(0);centers=[]
             for jj,site in enumerate(sites):
                rotpad=d.site_xmat[site].reshape(3,3);origin=d.site_xpos[site]-.0074*rotpad[:,2]
                rz=np.dot(rotpad[:,2],hand-origin)-np.dot(abs(rotpad[:,2]),shape)
                force=prev[jj,:3];torque=prev[jj,3:6]
                cop=np.array([(rz*force[0]-torque[1])/force[2],(torque[0]+rz*force[1])/force[2],rz])
                centers.append(origin+rotpad@cop)
             observed=np.mean(centers,axis=0)-hand
             object_offset=.9*object_offset+.1*np.clip(observed,-.002,.002)
          if i>=1400:target[:2]-=object_offset[:2]
          if i>=1400:
             # A tactile wrench estimates the fixture reaction. No payload truth enters control.
             rotations=d.site_xmat[sites].reshape(2,3,3)
             reaction=np.einsum('sij,sj->i',rotations,prev[:,:3])+np.array([0,0,mass*9.81])
             admit[:2]+=np.clip(reaction[:2]*.0000001,-.000001,.000001)
             admit[:2]=np.clip(admit[:2],-.002,.002)
             moments=np.zeros(3);hand=d.site_xpos[sites].mean(0)
             for jj,site in enumerate(sites):
                origin=d.site_xpos[site]-.0074*rotations[jj,:,2]
                force=rotations[jj]@prev[jj,:3]
                moments+=rotations[jj]@prev[jj,3:6]+np.cross(origin-hand,force)
             if np.linalg.norm(reaction)>1.:turn=np.clip(turn+.001*moments,-np.deg2rad(.1),np.deg2rad(.1))
             admit[2]=np.clip(admit[2]+.0000008*(reaction[2]-.4),0.,.004)
             target+=admit

       if args.task=='switch':
          target=mid+[.045*ramp(i,2100,650),0.,.035*(ramp(i,450,400)-ramp(i,1500,400)+ramp(i,3300,400))]
          if 1900<=i<3000:jaw[:]=np.minimum(.04,jaw+.000035);setforce=0.
          elif i>=3000:setforce=start_force
          if i==2700:
             if max(abs(prev[:,2]))>.05:raise RuntimeError('object switch requested before physical release')
             target_id=m.geom('second_object').id
             lib.select_released_target.argtypes=[ptr,ptr,ct.c_int,ct.c_int]
             for j in (0,1):
                if lib.select_released_target(m._address,d._address,j,target_id):raise RuntimeError('safe target switch')
             obj=target_id;bid=m.geom_bodyid[obj];adr=m.joint('second_joint').qposadr[0];switched=True
       midpoint=d.site_xpos[sites].mean(0)
       jac=np.zeros((3,m.nv));rotj=np.zeros_like(jac);mj.mj_jacSite(m,d,jac,rotj,sites[0])
       if args.task.startswith('usb'):
          jac2=np.zeros_like(jac);rotj2=np.zeros_like(jac)
          mj.mj_jacSite(m,d,jac2,rotj2,sites[1]);jac=(jac+jac2)*.5;rotj=(rotj+rotj2)*.5
          integral_cart=np.clip(integral_cart+.002*(target-midpoint),-.0003,.0003)
       rot=d.site_xmat[sites[0]].reshape(3,3);orient=.5*sum(np.cross(rot[:,j],(Rotation.from_rotvec(turn).as_matrix()@quat0 if args.task.startswith('usb') else quat0)[:,j]) for j in range(3))
       J=np.concatenate([jac[:,:7],rotj[:,:7]],axis=0)
       delta=J.T@np.linalg.solve(J@J.T+np.eye(6)*1.e-5,np.r_[target-midpoint+(integral_cart-.02*(jac[:,:7]@d.qvel[:7]) if args.task.startswith('usb') else 0),orient-(.02*(rotj[:,:7]@d.qvel[:7]) if args.task.startswith('usb') else 0)])
       goals=d.qpos[:7]+np.clip(delta,-.07,.07)
       d.ctrl[:7]=goals;d.qfrc_applied[:7]=d.qfrc_bias[:7]
       if args.task.startswith('usb') and i>100:d.qfrc_applied[:7]+=jac[:,:7].T@np.array([0.,0.,mass*9.81])
       normal=abs(prev[:,2]);shear=np.linalg.norm(prev[:,:2],axis=1)
       gain=.000005 if args.task.startswith('usb') else .0000025
       limit=.000040 if args.task.startswith('usb') else .000018
       if args.task=='pull_adaptive' and i>250:
          utilization=np.max(shear/(.3*np.maximum(normal,.1)))
          if utilization>(.18 if args.adaptive_profile=='anticipatory' else .40):
             if not alarms or i>alarms[-1]+20:alarms.append(i)
             alarm_latched=True
          if alarm_latched:
             predicted=shear+10*np.maximum(shear-previous_shear,0.)/step_ratio
             if args.adaptive_profile=='anticipatory':
                # One causal wrench-only law for both 10 and 20 N trials.
                # Preload is triggered by shear utilization, never by imposed force or truth slip.
                desired_force=min(65.,max(args.preload_N,1.35*max(predicted)/.3))
                setforce+=np.clip(desired_force-setforce,-.10*step_ratio,.25*step_ratio)
                gain=.000005;limit=.000025
             else:
                desired_force=min(39.,max(25.,2.0*max(predicted)/.3,setforce+(.15 if utilization>.65 else 0.)))
                setforce+=np.clip(desired_force-setforce,0.,step_ratio)
                gain=.000010;limit=.000050
       previous_shear=shear.copy()
       jaw+=step_ratio*np.clip((normal-setforce)*gain,-limit,limit);jaw=np.clip(jaw,0.,.04);d.ctrl[7:9]=jaw
       applied=np.zeros(3)
       if args.task.startswith('pull_'):applied[2]=-args.pull_N*ramp(i,950,args.pull_ramp_ms)
       if args.task=='sphere' and 600<=i<610:applied[0]=1.
       d.xfrc_applied[bid,:3]=applied
       audit=step in (0,round(500/step_ratio)-1,round(1000/step_ratio)-1,args.steps-1)
       if audit:
          from surface_witness import previous
          previous_snapshot=previous(pair,m,d)
          tick=time.perf_counter();ev0.record();ev0.synchronize()
       if getattr(args,'save_pre_window',None) and args.save_pre_window[0]<=step<args.save_pre_window[1]:
          snap,samples=pair.get_state()
          np.savez_compressed(dest/(tag+f'_pre{step}.npz'),state=snap,info=np.stack([v[0] for v in samples]),field=np.stack([v[1] for v in samples]))
          tick=time.perf_counter();ev0.record();ev0.synchronize()
       watchdog.arm();signal.alarm(180);mj.mj_step(m,d);watchdog.disarm();signal.alarm(0);ev1.record();ev1.synchronize();wall=1000*(time.perf_counter()-tick)
       raw=d.sensordata.reshape(2,33);prev=raw[:,:6].copy()
       v=np.zeros((2,12));rounds=np.zeros((2,4),'i')
       for j in range(2):lib.pilot_trace(d._address,j,v[j].ctypes.data);lib.native_search_counts(d._address,j,rounds[j].ctypes.data)
       foot=0.;tableN=0.
       for ci,c in enumerate(d.contact):
          if not any(m.geom_bodyid[g]==bid for g in c.geom):continue
          cf=np.zeros(6);mj.mj_contactForce(m,d,ci,cf)
          if table in c.geom:tableN+=np.linalg.norm(cf[:3]);continue
          body=m.geom_bodyid[c.geom[0] if m.geom_bodyid[c.geom[1]]==bid else c.geom[1]]
          while body and body not in fingers:body=m.body_parentid[body]
          if body in fingers:foot+=np.linalg.norm(cf[:3])
       midnow=d.site_xpos[sites].mean(0);position=d.qpos[adr:adr+3].copy()
       rows.append(dict(frame=step,time_s=float(d.time),dt_s=float(m.opt.timestep),wall_ms=wall,event_span_ms=cp.cuda.get_elapsed_time(ev0,ev1),setpoint_N=setforce,wrench=prev.tolist(),Hall_uT=(raw[:,6:]*1e6).tolist(),native_finger_N=foot,native_table_N=tableN,relative_mm=((position-midnow)*1000).tolist(),payload_motion_mm=((position-mid-payload_offset)*1000).tolist(),applied_N=applied.tolist(),max_N=v[:,9].tolist(),min_J=v[:,10].tolist(),min_d_mm=v[:,11].tolist(),rounds=rounds.tolist()))
       if args.task in ('usb_align','usb_insert','insert'):
          rotation=d.geom_xmat[obj].reshape(3,3)
          bottom=np.array([[x,y,-shape[2]] for x in (-shape[0],shape[0]) for y in (-shape[1],shape[1])])
          points=position+bottom@rotation.T
          tilt=np.degrees(np.arccos(np.clip(rotation[2,2],-1,1)))
          rows[-1]['insertion_score']=insertion(points,mid+np.array([.025,0,.025]),[.0061,.0026],mid[2]+.025,tilt,prev)
          if args.task.startswith('usb'):
             clearance=min(mj.mj_geomDistance(m,d,m.geom(f'{side}_{name}').id,m.geom(f'hole_{axis}_{sign}').id,.1,None)
                for side in ('left','right') for name in ('pcb','silicone','film') for axis in range(2) for sign in (-1,1))
             rows[-1]['insertion_score']['finger_fixture_clearance_mm']=1000*float(clearance)
             rows[-1]['insertion_score']['passed'] &= clearance>=-1.e-7

       video.add(step,d,prev,raw[:,6:]*1e6,slip_mm=float(np.linalg.norm((position-midnow)*1000)),native_N=float(foot))
       exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[ptr,ct.c_int,ptr]
       for j in (0,1):lib.primary_exit_info(d._address,j,exits[j].ctypes.data)
       rows[-1]['primary_exit_info']=exits.tolist()
       if audit:
          if mesh_backend:
             lib.mesh_face_stats.argtypes=[ptr,ct.c_int,ptr];mesh_audit=[]
             for j,pad in enumerate(pair.pads):
                with pad.stream:
                   stats=cp.empty((len(pad.faces),7),'d')
                   if lib.mesh_face_stats(d._address,j,stats.data.ptr):raise RuntimeError('mesh diagnostics unavailable')
                   data_stats=stats.get()
                mesh_audit.append(dict(overflow=int(data_stats[:,6].sum()),pair_count_total=int(data_stats[:,4].sum()),pair_count_max=int(data_stats[:,5].max())))
             rows[-1]['mesh_audit']=mesh_audit
             if any(x['overflow'] for x in mesh_audit):raise RuntimeError('mesh candidate overflow')
          from surface_witness import score
          rows[-1]['independent_cpu']=score(pair,previous_snapshot,raw,'mesh' if mesh_backend else kind)
          state,fields=pair.get_state()
          np.savez_compressed(dest/(tag+f'_f{step}.npz'),state=state,u=[p.q.get() for p in pair.pads],previous=[a[0] for a in previous_snapshot],prior=[a[1] for a in previous_snapshot],anchor=[a[2] for a in previous_snapshot],rule=[p.rule.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)
       if step%100==0:video.save(False)
       if step%20==0:save()
       if not np.isfinite(raw).all() or not (v[:,9]<=online["max_N"]).all() or not (v[:,10:12]>0).all() or foot>0:raise RuntimeError('physical gate')
       if max(abs(prev[:,2]))>70.:raise RuntimeError('force cap exceeded')
       if i>lift0+lift_steps and position[2]<midnow[2]-.025:
          if not action_failures or action_failures[-1]['reason']!='payload dropped':action_failures.append(dict(frame=i,reason='payload dropped'))
          # Keep physical integration running; score the failed action transparently.

    diag['complete']=True
 except Exception as exc:
  diag.update(error=repr(exc),failed_frame=step,failed_wall_ms=1000*(time.perf_counter()-tick))
  class FailureRow(ct.Structure):
   _fields_=[(name,ct.c_double) for name in 'max_N l2_N min_J gap_mm defect du alpha'.split()]+[('backtracks',ct.c_int)]
  class FailureLog(ct.Structure):
   _fields_=[(name,ct.c_int) for name in 'status nit factors syncs'.split()]+[('iterations',FailureRow*96)]
  diag['failed_traces']=[]
  for side in (0,1):
   ll=FailureLog();counts=(ct.c_int*8)();lib.failure_trace.argtypes=[ptr,ct.c_int,ct.POINTER(FailureLog),ct.POINTER(ct.c_int)]
   lib.failure_trace(d._address,side,ct.byref(ll),counts)
   diag['failed_traces'].append(dict(status=ll.status,trace=[{name:(getattr(v,name) if np.isfinite(getattr(v,name)) else None) for name,_ in FailureRow._fields_} for v in ll.iterations[:ll.nit]]))
  np.savez_compressed(dest/(tag+f'_failed_f{step}.npz'),u=[p.q.get() for p in pair.pads],previous=[p.previous.get() for p in pair.pads],prior=[p.prior.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],anchor=[a[2] for a in previous_snapshot] if previous_snapshot else [],rule=[p.rule.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)

 finally:
    watchdog.disarm();signal.alarm(0);video.save(diag['complete'])
    diag['alarm_frames']=alarms;diag['action_failures']=action_failures;diag['switched_object']=switched
    tail=[r for r in rows if r.get('time_s',(r['frame']+1)*.001)>.850]
    diag['max_relative_vertical_slip_mm']=max((abs(r['relative_mm'][2]-tail[0]['relative_mm'][2]) for r in tail),default=None)
    diag['max_actual_clamp_N']=max((max(abs(np.array(r['wrench'])[:,2])) for r in rows),default=0.)
    if args.task in ('usb_insert','insert'):
       result=rows[-1].get('insertion_score',dict(passed=False)) if rows else dict(passed=False)
       result['passed']=bool(result['passed'] and diag['complete'])
    elif args.task=='usb_align':
       result=rows[-1].get('insertion_score',dict(passed=False)) if rows else dict(passed=False)
       result=dict(passed=bool(diag['complete'] and result.get('held') and result.get('tilt_deg',99)<1 and max(abs(np.array(result.get('tip_xy_error_mm',[99,99]))))<.08),alignment=result)
    elif mesh_backend and args.task=='smoke':
       tail=[r for r in rows if r['time_s']>=.650]
       hold_s=len(tail)*m.opt.timestep
       lifted=bool(tail and all(r['payload_motion_mm'][2]>=30. for r in tail))
       held=bool(tail and all(r['native_table_N']==0 and min(abs(np.asarray(r['wrench'])[:,2]))>.1 for r in tail))
       slip=max((abs(r['relative_mm'][2]-tail[0]['relative_mm'][2]) for r in tail),default=None)
       result=dict(passed=bool(diag['complete'] and hold_s>=1.-1e-9 and lifted and held and slip is not None and slip<1.),
        task='original STL free lift >=30 mm and airborne stable hold >=1 s',holding_window_s=hold_s,
        lifted=lifted,held=held,relative_slip_mm=slip)
    else:result=grip(rows,diag['complete'],args.task)
    diag['task_score']=result;diag['action_pass']=bool(result['passed'])
    save();pair.close()
 return bool(diag['complete'] and diag['action_pass'])
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('task',choices=['hold150','hold500','pull_fixed','pull_adaptive','sphere','cylinder','smoke','insert','switch','usb_align','usb_insert','harness']);parser.add_argument('steps',type=int);parser.add_argument('--dt-ms',type=float,default=1.);parser.add_argument('--duration-s',type=float);parser.add_argument('--preload-N',type=float,default=50.);parser.add_argument('--adaptive-profile',choices=['legacy','anticipatory'],default='legacy');parser.add_argument('--pull-N',type=float,default=20.);parser.add_argument('--pull-ramp-ms',type=int,default=500);parser.add_argument('--tag',default='calibrated');parser.add_argument('--output',default=str(ROOT/'runs/fr3'))
 parser.add_argument('--initial-clamp-N',type=float);parser.add_argument('--save-pre-window',nargs=2,type=int);parser.add_argument('--solver-tolerance',type=float);parser.add_argument('--payload-half-mm',nargs=3,type=float);parser.add_argument('--sharp-box',action='store_true');parser.add_argument('--clean64',action='store_true');parser.add_argument('--mesh-cached64',action='store_true');parser.add_argument('--mesh-production-flags',action='store_true',help='Explicit experimental FP32/cached-LU comparison; default mesh uses validated clean path');parser.add_argument('--object-manifest');parser.add_argument('--mesh-file');parser.add_argument('--mesh-scale',type=float,default=.001);parser.add_argument('--mesh-half-mm',nargs=3,type=float,default=[6,2.5,10]);parser.add_argument('--mesh-subdiv',type=int,default=3);parser.add_argument('--mesh-environment',choices=['exact_convex','convex_hull_proxy','disabled'],default='exact_convex')
 sys.exit(0 if run(parser.parse_args()) else 2)
