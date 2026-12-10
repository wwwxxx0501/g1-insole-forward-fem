"""Single-step mesh regression on identical archived coarse histories; not a trajectory certification."""
import ctypes as ct,json,os,sys,time,gc
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'adapters/python'))
from unified import BoundPad,cp
import mujoco as mj
from independent import check
from plane_probe import Log
out=ROOT/'deliverables/final_release/waveE_fix_20261209/results/mesh_frozen';out.mkdir(exist_ok=True)
archive=ROOT.parent/'tactile_sim_dev_archive/waveD_arch_20261209/results/closed_Z4B_coordinate5'
libpath=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(libpath));lib=ct.CDLL(str(libpath));P=ct.c_void_p
for fn,args in [('configure_online_physics',[P,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_int]),('configure_newton_graph',[P,ct.c_int,ct.c_int]),('set_plane_search_merit',[P,ct.c_int,ct.c_int]),('prescribed_plane_budget',[P,ct.c_int,ct.c_double,ct.c_double,P,ct.POINTER(Log),ct.c_int]),('prescribed_g1_field',[P,ct.c_int,P,ct.c_int])]:getattr(lib,fn).argtypes=args
records=[]
for variant,path in [('original',ROOT/'profiles/g1/compact_Z4B.npz'),('diaglocal',ROOT/'profiles/g1/candidates/compact_Z4B_diaglocal.npz')]:
 for frame in (0,20,25,80):
  src=np.load(archive/f'slow_0900_{frame}.npz')
  for side in range(2):
   mesh=dict(np.load(path));n=len(mesh['nodes']);m=mj.MjModel.from_xml_string(f'<mujoco><extension><plugin plugin="tactile.unified"><instance name="foot"><config key="profile" value="g1"/><config key="nodes" value="{n}"/><config key="face" value="pcb"/><config key="target" value="floor"/></instance></plugin></extension><worldbody><geom name="floor" type="plane" size="1 1 .1"/><site name="pcb"/></worldbody><sensor><plugin instance="foot"/></sensor></mujoco>');d=mj.MjData(m)
   u=src['u'][side];old=src['previous'][side];pose=src['pose'][side];prior=src['previous_pose'][side]
   pad=BoundPad(lib,m,d,0,'g1','offline_reference','plane',prior,seed=old,linear_solver='g1_mg4',reference_mesh=path)
   assert not lib.configure_online_physics(d._address,0,.005,1e-4,0,1,1)
   assert not lib.configure_newton_graph(d._address,0,1)
   assert not lib.set_plane_search_merit(d._address,0,2)
   with pad.stream:
    pad.q.set(u);pad.previous.set(old);pad.pose.set(pose);pad.prior.set(prior);pad.stream.synchronize()
    w=np.zeros(6);log=Log();t=time.monotonic();rc=lib.prescribed_plane_budget(d._address,0,.001,.3,w.ctypes.data,ct.byref(log),170000)
    field=np.zeros((112,3))
    if not rc:assert not lib.prescribed_g1_field(d._address,0,field.ctypes.data,112)
    state=pad.q.get()
   cpu=check(dict(u_mm=state,previous_u_mm=old,pose=pose,previous_pose=prior),mesh,.001) if not rc else {}
   row=dict(variant=variant,frame=frame,side=side,rc=rc,wrench=w.tolist(),field_T=field.tolist(),cpu=cpu,seconds=time.monotonic()-t);records.append(row)
   np.savez_compressed(out/f'{variant}_{frame}_{side}.npz',u=state,previous=old,pose=pose,prior=prior,wrench=w,field_T=field)
   (out/'metrics.json').write_text(json.dumps(records,indent=2))
   print(variant,frame,side,rc,cpu.get('max_N'),flush=True)
   del pad,d,m;gc.collect()
