"""Direct plugin timing for steady grip and the first contact of an offset free box."""
import argparse, ctypes as ct, hashlib, json, os, sys, time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
root=Path(__file__).resolve().parents[2];A=root/'scenes/fr3'
sys.path.insert(0,str(root/'adapters/python'))
import fr3_mount
from unified import NativePair,mesh_path,cp
import mujoco as mj
ap=argparse.ArgumentParser();ap.add_argument('scene',choices=('hold','eccentric'));ap.add_argument('--steps',type=int,default=40);a=ap.parse_args()
build=Path(os.environ['TACTILE_LIBRARY_DIR']);core=build/'libtactile_sim.so';plugin=build/'libtactile_mujoco.so'
# The archived hold state contains v11 positions, actuator state and preload.
xml=A/('control_150g_v11.xml' if a.scene=='hold' else 'control_150g.xml')
eccentric_start=fr3_mount.JAW_ZERO_M+.0025+.0001
mesh=mesh_path('fr3','online');dual=int(os.environ['DUAL_PAD']);profile=int(os.environ.get('TACTILE_PROFILE_STAGES',0))
out=Path(os.environ['TACTILE_OUTPUT'])/(os.getenv('TIMING_TAG','box')+f'_{a.scene}_dual{dual}_profile{profile}.json')
inputs=[core,plugin,mesh,xml,Path(__file__),root/'adapters/python/unified.py']
scene=ET.parse(xml).getroot();scene.find('compiler').set('meshdir',str(xml.parent/'assets'))
ext=ET.SubElement(ET.SubElement(scene,'extension'),'plugin',plugin='tactile.unified');sn=ET.SubElement(scene,'sensor')
with np.load(mesh) as z:n=len(z['xyz_mm'])
for name in ('left','right'):
 inst=ET.SubElement(ext,'instance',name=name)
 for k,v in dict(face=name+'_face',target='object_native',nodes=str(n),profile='fr3').items():ET.SubElement(inst,'config',key=k,value=v)
 ET.SubElement(sn,'plugin',instance=name)
ct.CDLL(str(core),mode=ct.RTLD_GLOBAL);mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));P=ct.c_void_p
for fn in ('pilot_trace','native_stage_times'):getattr(lib,fn).argtypes=[P,ct.c_int,P]
m=mj.MjModel.from_xml_string(ET.tostring(scene,encoding='unicode'));d=mj.MjData(m)
jaw=[m.joint(f'fr3_finger_joint{i}').qposadr[0] for i in (1,2)];sites=[m.site(s+'_face').id for s in ('left','right')];obj=m.geom('object_native').id;adr=m.joint('free_object').qposadr[0]
if a.scene=='hold':
 ck=A/'hold_checkpoint.npz';inputs.append(ck)
 with np.load(ck) as z:state=z['mj_state'];d.qpos[:]=z['qpos']
else:
 d.qpos[jaw]=eccentric_start;d.ctrl[:]=eccentric_start;mj.mj_kinematics(m,d);d.qpos[adr:adr+3]=d.site_xpos[sites].mean(0)+np.array([.004,0,0])
mj.mj_kinematics(m,d)
def pose(i):
 R=d.site_xmat[i].reshape(3,3);B=d.geom_xmat[obj].reshape(3,3);o=d.site_xpos[i]-.0074*R[:,2];return np.r_[(B.T@R).ravel(),1000*R.T@(d.geom_xpos[obj]-o)]
options=json.loads((root/'configs/default_runtime.json').read_text())['fr3']
options['max_N']=float(os.getenv('FR3_TOL',str(options['max_N'])))
options['seed']=int(os.getenv('FR3_SEED',str(options['seed'])))
subdivision=int(str(options['surface_subdiv_by_kind']['chain' if 'chain' in __file__ else 'box']))
options['cached_lu']=int(os.getenv('FR3_CACHE_LU',str(options['cached_lu'])))
binding_start=time.perf_counter()
pair=NativePair(lib,m,d,solver_options=options,family='fr3',mode='online',kind='box',seeds=[(pose(i),None) for i in sites],subdiv=subdivision,compensate=True,box_search=(2,1,1))
binding_wall_ms=(time.perf_counter()-binding_start)*1000

if a.scene=='hold':
 # Historical checkpoint predates magnetic sample caching. Import physical
 # state explicitly and force a fresh readout for the first measured step.
 _,blank=pair.get_state()
 pair.set_state((state,blank))
stages='geometry residual tangent analysis factor backsolve witness hall_sources hall_read transfer host_coupled host_lagged coupled_rounds lagged_rounds coupled_linear lagged_linear coupled_passes lagged_passes callback_wall'.split()
samples=[];rows=[];record=dict(scene=a.scene,steps=a.steps,dual=dual,profile=profile,dt=m.opt.timestep,offset_m=.004 if a.scene=='eccentric' else 0.,hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},rows=rows,stages=stages,complete=False)
start,end=cp.cuda.Event(),cp.cuda.Event()
try:
 for k in range(a.steps):
  if a.scene=='eccentric':d.ctrl[:]=eccentric_start-min(k+1,30)*.000020
  audit=os.getenv('SURFACE_WITNESS') and k+1 in (1,11,21,40)
  if audit:
   from surface_witness import previous,score
   predecessor=previous(pair,m,d)
   before=pair.get_state()
  start.record();start.synchronize();t=time.perf_counter();mj.mj_step(m,d);mid=time.perf_counter();end.record();end.synchronize();wall=(time.perf_counter()-t)*1000
  v=np.empty((2,12));times=np.zeros((2,len(stages)))
  for j in (0,1):
   lib.pilot_trace(d._address,j,v[j].ctypes.data)
   if profile:assert lib.native_stage_times(d._address,j,times[j].ctypes.data)==0
  w=d.sensordata.reshape(2,33);native=0.
  for i,c in enumerate(d.contact):
   if obj in c.geom:
    force=np.zeros(6);mj.mj_contactForce(m,d,i,force);native+=np.linalg.norm(force[:3])
  rows.append(dict(frame=k+1,wall_ms=wall,mj_step_wall_ms=1000*(mid-t),event_span_ms=cp.cuda.get_elapsed_time(start,end),stages_per_pad=times.tolist() if profile else None,native_N=native,wrench=w[:,:6].tolist(),Hall_18_uT=(w[:,6:]*1e6).reshape(18,3).tolist(),newton=v[:,6].tolist(),max_N=float(v[:,9].max()),min_J=float(v[:,10].min()),min_d_mm=float(v[:,11].min())))
  exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
  for side in (0,1):lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
  rows[-1]['primary_exit_info']=exits.tolist()
  if audit:samples.append((k+1,before,w.copy(),d.qpos.copy()))
  if audit:rows[-1]['independent_cpu']=score(pair,predecessor,w,'box')
  if audit and os.getenv('CCD_COUNTS'):
   lib.ccd_interval_counts.argtypes=[P,ct.c_int,P]
   counts=np.zeros((2,5),'i')
   for j in (0,1):
    if lib.ccd_interval_counts(d._address,j,counts[j].ctypes.data):raise RuntimeError('CCD counters')
   rows[-1]['last_trial_full_safe_prefix_safe_face_tail_tet_safe_tet_tail']=counts.tolist()
  if os.getenv('TRACE_WORK')=='1':
   rows[-1]['binding_wall_ms']=binding_wall_ms
   if os.getenv('TACTILE_PAIRED_GCR'):
    lib.paired_linear_calls.argtypes=[P];rows[-1]['pair_linear_calls']=lib.paired_linear_calls(d._address)
   for method,size,dtype in [('initial_seed_diagnostic',4,'d'),('native_lu_stats',4,'i'),('native_search_counts',4,'i'),('graph_phase_times',8,'d'),('lagged_cholesky_counts',2,'i')]:
    stats=np.zeros((2,size),dtype);fn=getattr(lib,method);fn.argtypes=[P,ct.c_int,P]
    for j in (0,1):fn(d._address,j,stats[j].ctypes.data)
    rows[-1][method]=stats.tolist()
  if os.getenv('FR3_CAPTURE_PREFIX'):
   record.update(subdiv=subdivision,solver_options=options)
   tmp=out.with_suffix('.part');tmp.write_text(json.dumps(record,allow_nan=False));tmp.replace(out)
  if not (np.isfinite(w).all() and (v[:,9]<=options['max_N']).all() and (v[:,10:12]>0).all() and native==0):raise ValueError('physical witness')
 record['complete']=True
 if os.getenv('PAIR_STRICT'):
  from shadow import compare
  compare(pair,dict(solver_options=dict(options,max_N=.0001),family='fr3',mode='online',kind='box',seeds=[(pose(i),None) for i in sites],subdiv=subdivision,compensate=True,box_search=(2,1,1)),samples,out.with_suffix('.strict.json'))
except Exception as exc:record['error']=repr(exc)
finally:
 record.update(subdiv=subdivision,solver_options=options)
 pair.close();tmp=out.with_suffix('.part');tmp.write_text(json.dumps(record,allow_nan=False));tmp.replace(out)
print(out.name,len(rows),record.get('error','OK'),flush=True)
if not record['complete']:raise SystemExit(2)
