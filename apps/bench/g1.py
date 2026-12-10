"""Production tactile.unified callback on the free G1 robot with live motor feedback."""
from pathlib import Path
import ctypes as ct,hashlib,json,sys,time,os
import numpy as np
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[2];R=Path(os.environ['TACTILE_OUTPUT'])
sys.path.insert(0,str(ROOT/'apps/controllers'))
grid='Z4B';length=81
sys.path.insert(0,str(ROOT/'adapters/python'))
from unified import NativePair,mesh_path,cp
import mujoco as mj,yaml
from live_policy import Policy
case=os.environ.get('CASE','braking');assert case in ('slow','braking');k=900 if case=='slow' else 600;tag=f'{case}_{k:04}'

src=ROOT/f'scenes/g1/robot/walk_held_{case}.xml';track=ROOT/'scenes/g1/bench'/case
tree=ET.parse(src).getroot()
for child in list(tree):
 if child.tag in ('extension','include'):tree.remove(child)
for node in tree.findall('sensor/plugin'):tree.find('sensor').remove(node)
tree.find('compiler').set('meshdir',str(src.parent/'assets'))
ext=ET.SubElement(ET.SubElement(tree,'extension'),'plugin',plugin='tactile.unified')
sn=tree.find('sensor')
if sn is None:sn=ET.SubElement(tree,'sensor')
mesh=Path(os.environ['G1_MESH_OVERRIDE']) if os.getenv('G1_MESH_OVERRIDE') else mesh_path('g1','Z4B')
out=R/case;out.mkdir(parents=True,exist_ok=True);dst=out/(tag+'.json')
N=len(np.load(mesh)['nodes'])
for side in ('left','right'):
 inst=ET.SubElement(ext,'instance',name=side)
 for key,val in dict(face=side+'_insole_pcb',target='ground',nodes=str(N),profile='g1').items():ET.SubElement(inst,'config',key=key,value=val)
 ET.SubElement(sn,'plugin',name=side+'_force_hall',instance=side)
plugin=Path(os.getenv('TACTILE_LIBRARY_DIR',ROOT/'build'))/'libtactile_mujoco.so';core=plugin.with_name('libtactile_sim.so')
mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));lib.pilot_trace.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
m=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'));d=mj.MjData(m);m.opt.timestep=.001
cfg=yaml.safe_load((ROOT/'scenes/g1/policy/deploy.yaml').read_text());kp=np.array(cfg['stiffness']);m.actuator_gainprm[:,0]=kp;m.actuator_biasprm[:,1]=-kp;m.actuator_biasprm[:,2]=-np.array(cfg['damping'])
ck=np.load(track/f'checkpoint_{k:04}.npz');d.qpos[:]=np.load(track/'qpos.npy',mmap_mode='r')[k+1];d.qvel[:]=np.load(track/'qvel.npy',mmap_mode='r')[k+1];d.ctrl[:]=ck['ctrl'];d.qacc_warmstart[:]=ck['qacc_warmstart'];d.time=(k+1)*.001
ctrl=track/'ctrl.npy';policy=Policy(ROOT/'scenes/g1',case,k,m,cfg,np.load(ctrl))
seeds=[]
for side in ('left','right'):
 with np.load(track/('initial_'+side+'.npz')) as ck:
  seeds.append((ck['pose'],ck['u']) if case=='slow' else (ck['prior'],ck['previous']))
rows=[];dest=dict(scope='free live ONNX, one common calibrated IPC plugin, both feet',grid=grid,rows=rows,complete=False)
def save():
 tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(dest,allow_nan=False));tmp.replace(dst)
pair=NativePair(lib,m,d,family='g1',mode='offline_reference' if os.getenv('G1_MESH_OVERRIDE') else grid,reference_mesh=mesh if os.getenv('G1_MESH_OVERRIDE') else None,kind='plane',seeds=seeds,linear_solver='g1_mg4',resident=True)
P=ct.c_void_p
lib.configure_online_physics.argtypes=[P,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_int]
lib.configure_newton_graph.argtypes=[P,ct.c_int,ct.c_int]
lib.graph_execution_counts.argtypes=[P,ct.c_int,P]
lib.paired_graph_counts.argtypes=[P,ct.c_int,P]
settings=(float(os.getenv('DH','.005')),float(os.getenv('TOL','.003')),int(os.getenv('SAFE_SEED','0')),int(os.getenv('CCD','1')),int(os.getenv('FAST_FP32','1')))
for side in (0,1):
 assert not lib.configure_online_physics(d._address,side,*settings)
 assert not lib.configure_newton_graph(d._address,side,1)
lib.configure_lean_output.argtypes=[P,ct.c_int,ct.c_int]
lean=int(os.getenv('LEAN_OUTPUT','0'))
for j in (0,1):lib.configure_lean_output(d._address,j,lean)
dest['lean_output']=lean
dest['settings']=settings
dest['core_build']=dict(path=str(core),size=core.stat().st_size,mtime_ns=core.stat().st_mtime_ns)
dest['plugin_build']=dict(path=str(plugin),size=plugin.stat().st_size,mtime_ns=plugin.stat().st_mtime_ns)
dest['mesh_file']=str(mesh)
dest['capture_diagnostics_excluded_from_timer']=True
dest['flags']={k:os.getenv(k) for k in ('TACTILE_PLANE_DUAL','TACTILE_MG_FUSED','TACTILE_MG_HALF','TACTILE_MG_EW','TACTILE_MG_REUSE','TACTILE_MG_ITER_REUSE','TACTILE_HALL_40MM','TACTILE_GRAPH_MERIT','TACTILE_PLANE_TRIAL_K','TACTILE_MG_GCR','TACTILE_BSR_CHECK','TACTILE_PATCH_DAMPING','TACTILE_HOST_PLANE_TRIAL_K','TACTILE_MG_HALFSTEP','TACTILE_PLANE_TANGENT_COUPLING')}
for fn in ('primary_exit_info','native_search_counts','lagged_cholesky_counts','graph_phase_times'):
 getattr(lib,fn).argtypes=[P,ct.c_int,P]
dest['numerical_switches']={k:v for k,v in sorted(os.environ.items()) if k.startswith('TACTILE_') and k!='TACTILE_LIBRARY_DIR'}
observer=None
if os.getenv('STEP_CUPTI'):
 from step_observer import Observer
 observer=Observer()

lib.set_plane_search_merit.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]
merit=int(os.getenv('WEIGHTED',str(json.loads((ROOT/'configs/default_runtime.json').read_text())['g1']['merit'])))
dest['plane_merit_mode']=merit
for side in (0,1):
 if lib.set_plane_search_merit(d._address,side,merit):raise RuntimeError('plane solver binding')
lib.configure_g1_delivery.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]
lib.read_g1_delivery.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
stride=int(os.environ.get('HALL_STRIDE','20'))
for side in (0,1):
 if lib.configure_g1_delivery(d._address,side,stride,0):raise RuntimeError('Hall delivery setup')
dest['hall_stride']=stride
ground=m.geom('ground').id;sites=[m.site(s+'_insole_pcb').id for s in ('left','right')]
prefix=0
try:
 samples=[]
 for i in range(prefix,length):

  capture=os.getenv("SAVE_ALL_STATES")=="1" or i in (0,15,16,17,20,22,23,24,25,26,28,29,40,47,48,60,80)
  if capture:
   previous=[p.q.get() for p in pair.pads]
   oldpose=[p.pose.get() for p in pair.pads]
  t=time.perf_counter();a=cp.cuda.Event();b=cp.cuda.Event();a.record();a.synchronize()
  policy.drive(k+1+i,d);d.qfrc_applied[:]=0.
  if observer:observer.begin()
  audit_strict=os.getenv("PAIR_STRICT") and i in (0,20,25,80)
  if audit_strict:before=pair.get_state();t=time.perf_counter();a.record();a.synchronize()
  mj.mj_step(m,d)
  counter=observer.end() if observer else None
  b.record();b.synchronize();wall=(time.perf_counter()-t)*1000
  w=[];checks=[];native=0;hall=[];torques=[];poses=[]
  for side,site in enumerate(sites):
   entry=m.sensor(('left','right')[side]+'_force_hall');raw=d.sensordata[int(entry.adr[0]):int(entry.adr[0])+342];hall.append(raw[6:].reshape(112,3).copy()*1e6);w.append((d.site_xmat[site].reshape(3,3)@raw[:3]).tolist());torques.append((d.site_xmat[site].reshape(3,3)@raw[3:6]).tolist());s=pair.pads[side].pose.get();poses.append(np.r_[s[:9],-s[:9].reshape(3,3)@s[9:]].tolist());v=np.zeros(12);lib.pilot_trace(d._address,side,v.ctypes.data);checks.append(v.tolist())
  for ci,c in enumerate(d.contact):
   if ground in c.geom:
    wrench=np.zeros(6);mj.mj_contactForce(m,d,ci,wrench);native+=np.linalg.norm(wrench[:3])
  rows.append(dict(frame=i,cupti=counter,wall_ms=wall,event_span_ms=cp.cuda.get_elapsed_time(a,b),force_world_N=w,wrenches_world_N_Nm=[f+t for f,t in zip(w,torques)],poses=poses,Hall_224_uT=[h.tolist() for h in hall],submitted=True,diagnostics=checks,native_ground_N=native,root_z_m=float(d.qpos[2])))
  if audit_strict:samples.append((i,before,d.sensordata.copy().reshape(2,-1)))
  for fn,count,dtype in [('primary_exit_info',2,'i'),('native_search_counts',4,'i'),('lagged_cholesky_counts',2,'i'),('graph_phase_times',8,'d')]:
   stats=np.zeros((2,count),dtype)
   for j in (0,1):getattr(lib,fn)(d._address,j,stats[j].ctypes.data)
   rows[-1][fn]=stats.tolist()
  if os.getenv('TACTILE_MG_ROUND_PROBE')=='1':
   from plane_probe import Log,Row
   lib.native_last_trace.argtypes=[P,ct.c_int,ct.POINTER(Log)]
   diagnostics=[]
   for j,p in enumerate(pair.pads):
    trace=Log();lib.native_last_trace(d._address,j,ct.byref(trace))
    probe=p.probe.get(); counters=probe[1:1+65*5].reshape(-1,5)
    iters=[];ridge=p.ridge_trace.get()
    for at,row in enumerate(trace.rows[:min(trace.nit,65)]):
     step={key:getattr(row,key) for key,_ in Row._fields_}
     step.update(dict(zip(['cumulative_V','active','friction_95pct','active_changed','sat_changed'],map(int,counters[at]))))
     step['V_cycles']=int(counters[at+1,0]-counters[at,0]) if at+1<trace.nit and at+1<65 else 0
     step['ridge']=float(ridge[at]);iters.append(step)
    diagnostics.append(dict(total_V_cycles=int(probe[0]),newton=iters))
    if i in (10,20) and j==0 and os.getenv('SAVE_LINEAR_SYSTEM')=='1':
     np.savez_compressed(out/f'{tag}_K{i}.npz',K=p.block_matrix.get(),ip=p.z['ip'],col=p.z['cols'],b=p.lu.vec[0][0].get().ravel())
   rows[-1]['round_diagnostics']=diagnostics
  rows[-1]["mg_counts"]=[p.mg_cache[5].get().tolist() for p in pair.pads]
  delivery=np.zeros((2,2),'i')
  for j in (0,1):lib.read_g1_delivery(d._address,j,delivery[j].ctypes.data)
  rows[-1]['hall_sample_step_count']=delivery.tolist()
  if capture:
   snapshots=[dict(u_mm=p.q.get(),previous_u_mm=previous[j],pose=p.pose.get(),previous_pose=oldpose[j]) for j,p in enumerate(pair.pads)]
   from independent import check
   cpu=[]
   for j,ss in enumerate(snapshots):
    with np.load(mesh) as zz:result=check(ss,zz,.001)
    result['published_force_diff_N']=float(np.linalg.norm(np.array(result['force_world_N'])-np.array(w[j])))
    result['online_pass']=bool(result['max_N']<=settings[1] and result['min_J']>0 and result['minimum_surface_d_mm']>0 and result['published_force_diff_N']<1e-9)
    cpu.append(result)
   rows[-1]['independent_cpu']=cpu
   np.savez_compressed(out/f'{tag}_{i}.npz',u=[ss['u_mm'] for ss in snapshots],previous=previous,previous_pose=oldpose,pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl,hall_uT=hall)
  if not (np.isfinite(w).all() and all(v[9]<=settings[1] and v[10]>0 and v[11]>0 for v in checks) and native==0):
   raise RuntimeError('physical online witness')
  counts=np.zeros((2,3),'i')
  for j in (0,1):lib.graph_execution_counts(d._address,j,counts[j].ctypes.data)
  rows[-1]['graph_stats']=counts.tolist()
  joined=np.zeros((2,2),'i')
  for j in (0,1):lib.paired_graph_counts(d._address,j,joined[j].ctypes.data)
  rows[-1]['joined_steps_retries']=joined.tolist();save()
 lib.audit_newton_graph.argtypes=[P,ct.c_int,P]
 nodes=np.zeros((2,5),'i')
 for j in (0,1):assert not lib.audit_newton_graph(d._address,j,nodes[j].ctypes.data)
 dest['graph_nodes_host_memcpy_conditional_child']=nodes.tolist()
 dest['complete']=True
 if os.getenv('PAIR_STRICT'):
  from shadow import compare
  compare(pair,dict(family='g1',mode='Z4B',kind='plane',seeds=seeds,linear_solver='g1_mg4',resident=True),samples,dst.with_suffix('.strict.json'),True)
 track_poses=out/(tag+'_poses.npz')
 np.savez_compressed(track_poses,poses=np.array([r['poses'] for r in rows]))
 dest['pose_file']=str(track_poses)
except BaseException as e:
 dest['error']=str(e);dest['failed_frame']=i;dest['failed_wall_ms']=1000*(time.perf_counter()-t)
 from plane_probe import Log
 lib.native_last_trace.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(Log)]
 for j,pad in enumerate(pair.pads):
  log=Log();lib.native_last_trace(d._address,j,ct.byref(log))
  dest.setdefault('failure_endpoint',[]).append(dict(side=j,status=log.status,stages=[dict(max_N=r.max_N,l2_N=r.l2_N,J=r.J,d=r.d,defect=r.defect,alpha=r.alpha,backtracks=r.bt) for r in log.rows[:log.nit]]))
  np.savez(out/f'failure_{i}_{j}.npz',u=pad.q.get(),previous=pad.previous.get(),pose=pad.pose.get(),prior=pad.prior.get())

finally:
 dest['policy_calls']=policy.live_calls;save();pair.close()

