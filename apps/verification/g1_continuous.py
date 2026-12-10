"""Same rigid sequence, autonomous per-mesh history; no cross-grid anchors/states."""
from pathlib import Path
import argparse,ctypes as ct,json,sys,time,hashlib,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'adapters/python'));sys.path.insert(0,str(ROOT/'apps'))
from unified import BoundPad,cp
from plane_probe import Log
import mujoco as mj
from independent import check
from scipy.spatial import cKDTree
ap=argparse.ArgumentParser();ap.add_argument('case',choices=['slow_0900','braking_0600']);ap.add_argument('side',type=int,choices=[0,1]);ap.add_argument('--mesh',type=Path,required=True);ap.add_argument('--label',required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--stop',type=int,default=80);o=ap.parse_args()
out=o.out/o.label/o.case/str(o.side);out.mkdir(parents=True,exist_ok=True)
source=ROOT.parent/'tactile_sim_dev_archive/waveD_arch_20261209/results/closed_Z4B_coordinate5'
trace=json.loads((source/(o.case+'.json')).read_text());poses=np.asarray([r['poses'][o.side] for r in trace['rows']])
# Pose file stores world translation; plane layout stores its local world-origin.
def target(p):return np.r_[p[:9],-p[:9].reshape(3,3).T@p[9:]]
case='slow' if o.case.startswith('slow') else 'braking';side=('left','right')[o.side]
initial=np.load(ROOT/f'scenes/g1/bench/{case}/initial_{side}.npz')
prior=initial['pose' if case=='slow' else 'prior'].copy()
mesh=dict(np.load(o.mesh));X=mesh['nodes'];top=np.unique(mesh['top']);fixed=mesh['fixed']
tol=1e-4 if o.label.startswith('F10') else .003
u=np.zeros_like(X);rows=[];first=0
resume=out/'resume.npz';meta=out/'metrics.json'
if resume.exists():
 z=np.load(resume);u=z['u'];prior=z['pose'];first=int(z['next']);rows=json.loads(meta.read_text())['rows']
libpath=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(libpath));lib=ct.CDLL(str(libpath));P=ct.c_void_p
xml=f'<mujoco><option timestep=".001"/><extension><plugin plugin="tactile.unified"><instance name="foot"><config key="profile" value="g1"/><config key="nodes" value="{len(X)}"/><config key="face" value="pcb"/><config key="target" value="floor"/></instance></plugin></extension><worldbody><geom name="floor" type="plane" size="1 1 .1"/><site name="pcb"/></worldbody><sensor><plugin instance="foot"/></sensor></mujoco>'
m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
pad=BoundPad(lib,m,d,0,'g1','offline_reference','plane',prior,seed=u,linear_solver='g1_mg4',reference_mesh=o.mesh)
for fn,args in [('configure_online_physics',[P,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_int]),('configure_newton_graph',[P,ct.c_int,ct.c_int]),('set_plane_search_merit',[P,ct.c_int,ct.c_int]),('prescribed_plane_budget',[P,ct.c_int,ct.c_double,ct.c_double,P,ct.POINTER(Log),ct.c_int]),('prescribed_g1_field',[P,ct.c_int,P,ct.c_int])]:getattr(lib,fn).argtypes=args
assert not lib.configure_online_physics(d._address,0,.005,tol,0,1,0)
assert not lib.configure_newton_graph(d._address,0,1)
assert not lib.set_plane_search_merit(d._address,0,2)
# Initialization seed correction only; immutable previous u and pose are retained.
dist,ix=cKDTree(X[top,:2]).query(X[:,:2],k=8)
def seed_feasible(q,pose):
 gap=(X[top]+q[top]-pose[9:])@pose[6:9]
 if gap.min()<=.00125:
  lift=np.max(np.maximum(0.,.00125-gap)[ix]*np.maximum(0.,1-(dist/3.)**2)**2,axis=1)
  q=q+(lift*np.clip((X[:,2]-1)/6.4,0,1))[:,None]*pose[6:9];q[fixed]=0.
 return q
provenance=dict(mesh=str(o.mesh),mesh_sha256=hashlib.sha256(o.mesh.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),pose_sequence=str(source/(o.case+'.json')),pose_sequence_sha256=hashlib.sha256((source/(o.case+'.json')).read_bytes()).hexdigest(),dh_mm=.005,stop_N=tol,history='own per-mesh previous displacement/pose only; static preload from zero, no cross-grid history',rows=rows,complete=False)
def save():meta.write_text(json.dumps(provenance,indent=2,allow_nan=False))
from runtime_guard import StepWatchdog
watchdog=StepWatchdog(out/'single_solve.timeout.json')
def solve(name,now,dt):
 global u,prior
 watchdog.arm()
 before=u.copy();oldpose=prior.copy();guess=seed_feasible(u.copy(),now);w=np.zeros(6);log=Log()
 with pad.stream:
  for b,a in [(pad.previous,before),(pad.prior,oldpose),(pad.q,guess),(pad.pose,now)]:b.set(np.ascontiguousarray(a))
  pad.stream.synchronize();t=time.monotonic()
  rc=lib.prescribed_plane_budget(d._address,0,dt,.3 if dt else 0.,w.ctypes.data,ct.byref(log),20000 if os.getenv('G1_NUMERIC_JAC')=='1' else 170000)
  attempts=[dict(rc=rc,nit=log.nit)]
  # Continue an iterate at the same target without committing history.
  for retry in range(2):
   if os.getenv('G1_NUMERIC_JAC')=='1' or rc not in (6,7) or time.monotonic()-t>165:break
   rc=lib.prescribed_plane_budget(d._address,0,dt,.3 if dt else 0.,w.ctypes.data,ct.byref(log),max(1,int(1000*(169-(time.monotonic()-t)))))
   attempts.append(dict(rc=rc,nit=log.nit))
  # Target-pose homotopy changes the starting guess only. Kelvin-Voigt and
  # friction ALWAYS retain the same committed before/oldpose and physical dt.
  actual_pose=now.copy()
  if os.getenv('G1_NUMERIC_JAC')!='1' and o.label.startswith('F10') and rc in (5,6,7) and time.monotonic()-t<165:
   from scipy.spatial.transform import Rotation,Slerp
   rotations=Slerp([0.,1.],Rotation.from_matrix([oldpose[:9].reshape(3,3),now[:9].reshape(3,3)]))
   world0=-oldpose[:9].reshape(3,3)@oldpose[9:];world1=-now[:9].reshape(3,3)@now[9:]
   for divisions in (2,4,8):
    if time.monotonic()-t>=167:break
    q=before.copy()
    for part in range(1,divisions+1):
     f=part/divisions;R=rotations(f).as_matrix()
     goal=now.copy() if part==divisions else np.r_[R.ravel(),-R.T@((1-f)*world0+f*world1)]
     q=seed_feasible(q,goal);pad.q.set(q);pad.pose.set(goal);actual_pose=goal
     remain=int(1000*(169-(time.monotonic()-t)))
     if remain<=0:rc=8;break
     rc=lib.prescribed_plane_budget(d._address,0,dt,.3 if dt else 0.,w.ctypes.data,ct.byref(log),remain)
     attempts.append(dict(rc=rc,nit=log.nit,pose_homotopy=[part,divisions],committed_history_changed=False))
     if rc:break
     q=pad.q.get()
    if rc==0 and part==divisions:break
  numerical_rescue=None
  if os.getenv('G1_NUMERIC_JAC')=='1' and rc in (5,6,7,8) and time.monotonic()-t<45:
   from plane_colored_rescue import refine
   numerical_rescue=refine(lib,d,pad,seconds=min(135,168-(time.monotonic()-t)))
   pad.pose.set(now)
   rc=lib.prescribed_plane_budget(d._address,0,dt,.3 if dt else 0.,w.ctypes.data,ct.byref(log),max(1,int(1000*(169-(time.monotonic()-t)))))
   attempts.append(dict(rc=rc,nit=log.nit,offline_colored_Jacobian=True))
  if os.getenv('G1_FD_RESCUE')=='1' and rc in (5,6,7) and time.monotonic()-t<45:
   from plane_fd_rescue import refine
   numerical_rescue=refine(lib,d,pad,seconds=min(120,168-(time.monotonic()-t)))
   rc=lib.prescribed_plane_budget(d._address,0,dt,.3 if dt else 0.,w.ctypes.data,ct.byref(log),max(1,int(1000*(169-(time.monotonic()-t)))))
   attempts.append(dict(rc=rc,nit=log.nit,offline_numerical_Jv=True))
  state=pad.q.get();row=dict(frame=name,rc=rc,attempts=attempts,offline_numerical_rescue=numerical_rescue,wall_ms=1000*(time.monotonic()-t),wrench_pad=w.tolist(),trace=[{k:getattr(r,k) for k,_ in r._fields_} for r in log.rows[:log.nit]])
  rows.append(row)
  if rc:
   np.savez_compressed(out/f'failed_{name}.npz',u=state,previous=before,pose=now,prior=oldpose,actual_iterate_pose=actual_pose,at_final_target=np.array_equal(actual_pose,now))
   save();raise RuntimeError((name,rc,row['trace'][-1:]))
  if isinstance(name,int) and name in (0,16,17,18,20,25,40,60,80):
   field=np.zeros((112,3));assert not lib.prescribed_g1_field(d._address,0,field.ctypes.data,112)
   cpu=check(dict(u_mm=state,previous_u_mm=before,pose=now,previous_pose=oldpose),mesh,dt)
   cpu['published_force_diff_N']=float(np.linalg.norm(np.asarray(cpu['force_world_N'])-w[:3]@now[:9].reshape(3,3).T))
   row['cpu']=cpu;row['strict_pass']=bool(cpu['max_N']<=tol and cpu['L2_N']<=(.01 if tol<=1e-4 else np.sqrt(max(.0001,len(pad.X[~pad.fixed])*tol*tol))) and cpu['min_J']>0 and cpu['minimum_surface_d_mm']>0 and cpu['published_force_diff_N']<1e-9)
   np.savez_compressed(out/f'frame_{name}.npz',u=state,previous=before,pose=now,prior=oldpose,wrench_pad=w,field_T=field)
   if not row['strict_pass']:save();raise RuntimeError(('CPU witness',name,cpu))
  u=state;prior=now.copy()
 watchdog.disarm();save();print(o.label,o.case,o.side,name,rc,log.nit,row['wall_ms'],flush=True)
if not resume.exists():
 origin=prior.copy();lift=max(0.,.03-np.min((X[top]-origin[9:])@origin[6:9]))
 for k,h in enumerate(np.linspace(lift,0.,max(2,int(np.ceil(lift/.035))+1))):
  now=origin.copy();now[9:]-=h*origin[6:9];solve('preload_'+str(k),now,0.)
for frame in range(first,min(o.stop+1,len(poses))):
 solve(frame,target(poses[frame]),.001)
 np.savez_compressed(resume,u=u,pose=prior,next=frame+1)
provenance['complete']=True;save()
