"""Run identical prestressed jaws with the production tactile.unified module."""
import argparse,ctypes as ct,hashlib,json,os,signal,sys,time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'scenes/fr3'
sys.path.insert(0,str(ROOT/'adapters/python'))
revision=ROOT/'build'
sys.path.insert(0,str(revision))
import unified
unified.ROOT=ROOT
import fr3_mount
from unified import NativePair,mesh_path,cp
import mujoco as mj
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
pa=argparse.ArgumentParser();pa.add_argument('mass',type=int);pa.add_argument('pull',type=int);pa.add_argument('mode',choices=['nominal','fitted']);pa.add_argument('steps',type=int);args=pa.parse_args()
out=Path(os.environ['TACTILE_OUTPUT'])/'grip';out.mkdir(exist_ok=True)
dst=out/f'grip_{args.mass}g_{args.pull}N_{args.mode}_{args.steps}.json'
# An individual trajectory has a single writer even if two bounded
# queues reach its checkpoint concurrently.
import fcntl
run_lock=dst.with_suffix('.lock').open('a')
fcntl.flock(run_lock.fileno(),fcntl.LOCK_EX)
plugin=revision/'libtactile_mujoco.so';core=revision/'libtactile_sim.so'
ct.CDLL(str(core),mode=ct.RTLD_GLOBAL)
xml=D/f'control_{args.mass}g.xml'; mesh=mesh_path('fr3','online')
xmlroot=ET.parse(xml).getroot();xmlroot.find('compiler').set('meshdir',str(xml.parent/'assets'))
ext=ET.SubElement(ET.SubElement(xmlroot,'extension'),'plugin',plugin='tactile.unified')
sn=xmlroot.find('sensor')
if sn is None:sn=ET.SubElement(xmlroot,'sensor')
with np.load(mesh) as z:n=len(z['xyz_mm'])
for side in ['left','right']:
 inst=ET.SubElement(ext,'instance',name=side)
 for key,value in dict(face=side+'_face',target='object_native',nodes=str(n),profile='fr3').items():ET.SubElement(inst,'config',key=key,value=value)
 ET.SubElement(sn,'plugin',instance=side)
mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));P=ct.c_void_p
lib.pilot_trace.argtypes=[P,ct.c_int,P]
m=mj.MjModel.from_xml_string(ET.tostring(xmlroot,encoding='unicode'));d=mj.MjData(m)
jaw=[m.joint(f'fr3_finger_joint{j}').qposadr[0] for j in (1,2)]
sites=[m.site(s+'_face').id for s in ('left','right')];obj=m.geom('object_native').id
adr=m.joint('free_object').qposadr[0];qa=m.joint('free_object').dofadr[0]
rigid_start=d.qpos.copy()
def rigid(j):
 d.qpos[:]=rigid_start;d.qpos[jaw]=j;d.ctrl[:]=j;d.qvel[:]=0;d.qacc_warmstart[:]=0;mj.mj_kinematics(m,d)
 d.qpos[adr:adr+3]=d.site_xpos[sites].mean(0);mj.mj_kinematics(m,d)
def poses():
 arr=[]
 for i in sites:
  A=d.site_xmat[i].reshape(3,3);B=d.geom_xmat[obj].reshape(3,3);origin=d.site_xpos[i]-.0074*A[:,2]
  arr.append(np.r_[(B.T@A).ravel(),1000*A.T@(d.geom_xpos[obj]-origin)])
 return arr
final=fr3_mount.JAW_ZERO_M+.0017;rigid(final);q=poses()[0];half=abs(q[:9].reshape(3,3)[:,2])@(1000*m.geom_size[obj]);depth=7.4+half+.005-q[-1]
rigid(final+.0001);slope=(poses()[0][-1]-q[-1])/.0001
start=final+max(depth,0.)/slope;rigid(start)
hashes={str(f):sha(f) for f in [Path(__file__),plugin,core,mesh,xml,ROOT/'adapters/python/unified.py',ROOT/'profiles/fr3/equivalent_modulus.json']}
poses_input=[];preload_input=[];rows=[];init=[];result=dict(mass_g=args.mass,pull_N=args.pull,modulus=args.mode,requested=args.steps,model='h1.4_z4f1',dt_s=m.opt.timestep,preload_mm=depth,friction_history='persistent material nodes, 0.05 mm elastic stick disk',hashes=hashes,rows=rows,preload=init,complete=False)
def save():
 tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dst)
def diag():
 v=np.zeros((2,12))
 for i in range(2):lib.pilot_trace(d._address,i,v[i].ctypes.data)
 return v
options=json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3']
options['max_N']=float(os.getenv('FR3_TOL',str(options['max_N'])))
options['seed']=int(os.getenv('FR3_SEED',str(options['seed'])))
subdivision=int(str(options['surface_subdiv_by_kind']['box']))
options['cached_lu']=int(os.getenv('FR3_CACHE_LU',str(options['cached_lu'])))
binding_start=time.perf_counter()
pair=NativePair(lib,m,d,solver_options=options,family='fr3',mode='online',kind='box',seeds=[(pos,None) for pos in poses()],compensate=args.mode=='fitted',subdiv=subdivision,box_search=(2,1,1))
binding_wall_ms=(time.perf_counter()-binding_start)*1000

ref=(ROOT/'profiles/fr3/equivalent_modulus.json').read_bytes()
key=hashlib.sha256((sha(plugin)+sha(core)+args.mode+str(depth)+str(start)).encode()+ref).hexdigest()[:16]
cache=out/('preload_'+key+'.npz');initial=d.qpos.copy()
saved_attempt=None
if dst.is_file():
 saved_attempt=json.loads(dst.read_bytes())
 if saved_attempt.get('complete'):
  if any(saved_attempt['hashes'].get(str(f))!=sha(f) for f in (xml,mesh,core,plugin)):
   raise ValueError('an existing complete result uses different physical inputs')
  print(dst.name,len(saved_attempt['rows']),'previously completed');pair.close();sys.exit(0)
 if saved_attempt.get('error'):
  raise RuntimeError('physical failure recorded; a fresh run requires a separate diagnostic directory')
 if saved_attempt.get('rows'):
  history=out/'interrupted_attempts';history.mkdir(exist_ok=True)
  cpfile=history/(dst.stem+'_'+sha(dst)[:16]+'.json')
  if not cpfile.exists():cpfile.write_bytes(dst.read_bytes())
result['dual_pad']=os.getenv('DUAL_PAD','0');save()
batch_start=time.perf_counter()
try:
 if cache.exists():
  a=np.load(cache);d.plugin_state[:]=a['plugin_state'];result['preload_from']=sha(cache)
 else:
  for j in np.linspace(start,final,max(2,1+int(np.ceil(depth/.05))))[1:]:
   rigid(j);preload_input.append(d.qpos.copy());mj.mj_step(m,d);init.append(diag().tolist());save()
  pair.get_state()
  np.savez_compressed(cache,plugin_state=d.plugin_state)
 d.qpos[:]=initial;rigid(final);d.time=0.;mj.mj_forward(m,d)
 for i,j in enumerate(jaw):d.ctrl[i]=d.qpos[j]-d.qfrc_passive[m.joint(f'fr3_finger_joint{i+1}').dofadr[0]]/20000.
 result['release_ctrl_m']=d.ctrl.tolist();z0=d.qpos[adr+2];body=m.geom_bodyid[obj]
 # Reuse only a bitwise identical unloaded prefix or an identical first 100 ms.
 # mjSTATE_INTEGRATION includes the object, generalized velocities, actuator
 # targets, timestep, applied loads and both committed pad/anchor states.
 first=0
 restart=out/(dst.stem+'.checkpoint.npz')
 if args.steps==2000 and restart.exists():
  with np.load(restart,allow_pickle=False) as ck:
   assert str(ck['revision'])==sha(plugin)+sha(core)+sha(mesh)+sha(xml)+sha(Path(__file__))
   rows.extend(json.loads(str(ck['rows_json'])))
   assert rows and all(r['frame']==i+1 and r['pull_N']==0. for i,r in enumerate(rows))
   mj.mj_setState(m,d,ck['mj_state'],mj.mjtState.mjSTATE_INTEGRATION)
   result['release_ctrl_m']=d.ctrl.tolist();first=len(rows)
   assert abs((z0-d.qpos[adr+2])*1000-rows[-1]['slip_mm'])<1e-9
   result['resumed_from_frame']=first
   result['identical_prefix']=json.loads(str(ck['prefix_json']))
 elif saved_attempt and saved_attempt.get('rows'):
  for f in (core,plugin,mesh,xml):
   assert saved_attempt['hashes'][str(f)]==sha(f)
  choices=[]
  for f in out.glob(dst.stem+'_f*.npz'):
   word=f.stem.rsplit('_f',1)[1]
   if word.isdigit() and int(word)<=len(saved_attempt['rows']):choices.append((int(word),f))
  if choices:
   first,state=max(choices);rows.extend(saved_attempt['rows'][:first])
   with np.load(state) as ck:mj.mj_setState(m,d,ck['mj_state'],mj.mjtState.mjSTATE_INTEGRATION)
   assert np.array_equal(d.ctrl,saved_attempt['release_ctrl_m'])
   assert abs((z0-d.qpos[adr+2])*1000-rows[-1]['slip_mm'])<1.e-9
   result['release_ctrl_m']=d.ctrl.tolist()
   result['resumed_from_frame']=first
   result['identical_prefix']=dict(frames=first,interrupted_source=str(cpfile),source_sha256=sha(cpfile),integration_sha256=sha(state))
 elif args.steps==2000 or args.pull in (10,20):
  base_k=100 if args.steps==2000 else 10
  family=f'grip_{args.mass}g_{0 if args.steps==2000 else 5}N_{args.mode}_{100 if args.steps==2000 else 32}'
  source=out/(family+'.json');state=out/(family+f'_f{base_k}.npz')
  if source.is_file() and state.is_file():
   baseline=json.loads(source.read_text())
   if len(baseline['rows'])>=base_k:
    for f in (core,plugin,mesh,xml):
     assert baseline['hashes'][str(f)]==sha(f)
    result['fresh_release_ctrl_m']=result['release_ctrl_m']
    if args.pull:assert all(v['pull_N']==0 for v in baseline['rows'][:base_k])
    with np.load(state) as saved:mj.mj_setState(m,d,saved['mj_state'],mj.mjtState.mjSTATE_INTEGRATION)
    assert np.array_equal(d.ctrl,baseline['release_ctrl_m']), 'stored ctrl differs from its own authoritative prefix'
    result['release_ctrl_m']=d.ctrl.tolist()
    rows.extend(baseline['rows'][:base_k]);first=base_k
    assert abs((z0-d.qpos[adr+2])*1000-rows[-1]['slip_mm'])<1e-9
    result['identical_prefix']=dict(frames=first,source=str(source),source_sha256=sha(source),integration_sha256=sha(state))
    for cut in (1,10,15,20,32,100):
     if cut>first:break
     original=out/(family+f'_f{cut}.npz');output=out/(dst.stem+f'_f{cut}.npz')
     if original.is_file() and not output.exists():os.link(original,output)
    save()
 samples=[]
 for k in range(first,args.steps):
  poses_input.append(d.qpos.copy())
  capture=k in (0,9,14,19,31,49,74,99,999,1999)
  if capture:pair.get_state()
  if capture:previous_u=[p.previous.get() for p in pair.pads];previous_pose=[p.prior.get() for p in pair.pads]
  if capture:previous_anchor=np.stack([d.plugin_state[int(m.plugin_stateadr[i])+3*n+13:int(m.plugin_stateadr[i])+6*n+13].reshape(n,3).copy() for i in range(2)])
  pull=args.pull*float(np.clip((k-10)/8,0,1));d.xfrc_applied[body,2]=-pull;ev1=cp.cuda.Event();ev2=cp.cuda.Event()
  if capture and os.getenv("PAIR_STRICT"):before=pair.get_state()
  tick=time.perf_counter();ev1.record();ev1.synchronize();mj.mj_step(m,d);ev2.record();ev2.synchronize();wall_ms=(time.perf_counter()-tick)*1000
  v=diag();W=d.sensordata.reshape(2,33);forces=[-d.site_xmat[i].reshape(3,3)@w[:3] for i,w in zip(sites,W)]
  native=0.
  for ci,c in enumerate(d.contact):
   if obj in c.geom:
    w=np.zeros(6);mj.mj_contactForce(m,d,ci,w);native+=np.linalg.norm(w[:3])
  rows.append(dict(frame=k+1,wall_ms=wall_ms,event_span_ms=cp.cuda.get_elapsed_time(ev1,ev2),slip_mm=(z0-d.qpos[adr+2])*1000,pull_N=pull,wrenches=W[:,:6].tolist(),Hall_uT=(W[:,6:]*1e6).tolist(),nodes_N=v[:,9].tolist(),J=v[:,10].tolist(),gap_mm=v[:,11].tolist(),newton=v[:,6].tolist(),native_N=native,vertical_balance_N=float(sum(w[2] for w in forces)-args.mass/1000*(9.81+d.qacc[qa+2])-pull)))
  exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
  for side in (0,1):lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
  rows[-1]['primary_exit_info']=exits.tolist()
  if os.getenv('TRACE_WORK')=='1':
   rows[-1]['binding_wall_ms']=binding_wall_ms
   if os.getenv('TACTILE_PAIRED_GCR'):
    lib.paired_linear_calls.argtypes=[P];rows[-1]['pair_linear_calls']=lib.paired_linear_calls(d._address)
   for method,size,dtype in [('initial_seed_diagnostic',4,'d'),('native_lu_stats',4,'i'),('native_search_counts',4,'i'),('graph_phase_times',8,'d'),('lagged_cholesky_counts',2,'i')]:
    stats=np.zeros((2,size),dtype);fn=getattr(lib,method);fn.argtypes=[P,ct.c_int,P]
    for j in (0,1):fn(d._address,j,stats[j].ctypes.data)
    rows[-1][method]=stats.tolist()
  if capture:
   from surface_witness import score
   rows[-1]['independent_cpu']=score(pair,list(zip(previous_u,previous_pose,previous_anchor)),W,'box')
  if capture and os.getenv('PAIR_STRICT'):samples.append((k+1,before,W.copy(),d.qpos.copy()))
  if capture:
   pair.get_state()
   snapshot=np.empty(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION));mj.mj_getState(m,d,snapshot,mj.mjtState.mjSTATE_INTEGRATION)
   np.savez_compressed(out/(dst.stem+f'_f{k+1}.npz'),mj_state=snapshot,anchor=previous_anchor,rule=[p.rule.get() for p in pair.pads],tri=pair.pads[0].faces,u=[p.q.get() for p in pair.pads],previous=previous_u,pose=[p.pose.get() for p in pair.pads],prior=previous_pose,qpos=d.qpos,qvel=d.qvel)
  if args.steps==2000 and (k+1)%50==0:
   checkpoint=np.empty(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION))
   mj.mj_getState(m,d,checkpoint,mj.mjtState.mjSTATE_INTEGRATION)
   tmp=restart.with_suffix('.part')
   with tmp.open('wb') as outstate:
    np.savez_compressed(outstate,mj_state=checkpoint,rows_json=json.dumps(rows,allow_nan=False),prefix_json=json.dumps(result.get('identical_prefix')),revision=sha(plugin)+sha(core)+sha(mesh)+sha(xml)+sha(Path(__file__)))
   tmp.replace(restart)
  if k<40 or k%25==24:save()
 result['complete']=True
 if os.getenv('PAIR_STRICT'):
  from shadow import compare
  compare(pair,dict(solver_options=dict(options,max_N=.0001),family='fr3',mode='online',kind='box',seeds=[(pos,None) for pos in poses()],subdiv=subdivision,compensate=args.mode=='fitted',box_search=(2,1,1)),samples,dst.with_suffix('.strict.json'))
except BaseException as exc:
 result['failed_wall_ms']=1000*(time.perf_counter()-tick) if 'tick' in locals() else None
 result['error']=repr(exc);result['failure_diag']=diag().tolist()
 for side,pad in enumerate(pair.pads):
  np.savez_compressed(out/(dst.stem+f'_failed_{side}.npz'),u=pad.q.get(),previous=pad.previous.get(),pose=pad.pose.get(),prior=pad.prior.get(),rule=pad.rule.get(),tri=pad.faces,qpos=d.qpos,qvel=d.qvel,plugin=d.plugin_state)

 class Row(ct.Structure):
  _fields_=[(key,ct.c_double) for key in 'max_N l2_N J d defect du alpha'.split()]+[('bt',ct.c_int)]
 class Log(ct.Structure):
  _fields_=[(key,ct.c_int) for key in 'status nit factors syncs'.split()]+[('rows',Row*96)]
 lib.failure_trace.argtypes=[P,ct.c_int,ct.POINTER(Log),ct.POINTER(ct.c_int)]
 result['trace']=[]
 for i in range(2):
  z=Log();counts=(ct.c_int*3)();lib.failure_trace(d._address,i,ct.byref(z),counts)
  result['trace'].append(dict(status=z.status,counts=list(counts),rows=[{k:getattr(r,k) for k,_ in Row._fields_} for r in z.rows[:z.nit]]))
finally:
 np.savez(out/'rigid_input.npz',preload=preload_input,states=poses_input,initial=initial)
 result['session_wall_s']=time.perf_counter()-batch_start
 save();pair.close()
print(dst.name,len(rows),result.get('error','complete'))

