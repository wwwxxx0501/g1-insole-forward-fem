"""One saved pre-failure step, same controller inputs/history; never a full-task pass."""
import argparse,ctypes as ct,json,sys,time,hashlib,signal
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'adapters/python'),str(R/'apps/verification')]
from unified import NativePair,cp
from surface_witness import previous,score
from scene_assets import relocated_scene
import mujoco as mj
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--name',default='smoke_1700_v2');p.add_argument('--subdiv',type=int,default=12);p.add_argument('--output',required=True);a=p.parse_args()
src=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
z=np.load(src/(a.name+'_pre_failure.npz'));meta=json.loads((src/(a.name+'.json')).read_text())
mj.mj_loadPluginLibrary(str(R/'build/libtactile_mujoco.so'));lib=ct.CDLL(str(R/'build/libtactile_mujoco.so'));P=ct.c_void_p
m=mj.MjModel.from_xml_string(relocated_scene(src/(a.name+'.xml')));d=mj.MjData(m)
mj.mj_setState(m,d,z['state'],mj.mjtState.mjSTATE_INTEGRATION);mj.mj_kinematics(m,d)
target=m.geom('object_visual').id;seeds=[]
with np.load(R/'profiles/fr3/h1.4_z4f1.npz') as mesh:n=len(mesh['xyz_mm'])
for side in range(2):
 data=d.plugin_state[int(m.plugin_stateadr[side]):];seeds.append((data[3*n:3*n+12].copy(),data[:3*n].reshape(n,3).copy()))
pair=NativePair(lib,m,d,solver_options=meta['solver_options'],family='fr3',mode='online',kind='auto',seeds=seeds,compensate=True,object_geom_name='object_visual',subdiv=a.subdiv,mesh_environment='disabled')
pair.set_state((z['state'],[(z['info'][i].astype('i'),z['field'][i].astype('d')) for i in (0,1)]))
lib.pilot_trace.argtypes=[P,ct.c_int,P];lib.primary_exit_info.argtypes=[P,ct.c_int,P]
before=previous(pair,m,d);report=dict(complete=False,scope="one pre-failure step with recorded controller forces; NOT full grasp",subdiv=a.subdiv,environment={k:v for k,v in __import__('os').environ.items() if k.startswith('TACTILE_')})
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('step exceeded 90s')));signal.alarm(90)
try:
 t=time.perf_counter();aa,bb=cp.cuda.Event(),cp.cuda.Event();aa.record();mj.mj_step(m,d);bb.record();bb.synchronize()
 report.update(wall_ms=1000*(time.perf_counter()-t),event_ms=float(cp.cuda.get_elapsed_time(aa,bb)))
 raw=d.sensordata.reshape(2,33).copy();checks=np.zeros((2,12));exits=np.zeros((2,2),'i')
 for side in range(2):lib.pilot_trace(d._address,side,checks[side].ctypes.data);lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
 report.update(check=checks.tolist(),primary_exit_info=exits.tolist(),CPU=score(pair,before,raw,'mesh'),wrench=raw[:,:6].tolist(),Hall_uT=(1e6*raw[:,6:]).tolist())
 report['complete']=bool((checks[:,9]<=meta['solver_options']['max_N']).all() and (checks[:,10:12]>0).all() and all(c['cpu_pass'] for c in report['CPU']))
except Exception as exc:report['error']=repr(exc)
finally:
 signal.alarm(0)
 report['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),R/'adapters/python/unified.py',src/(a.name+'_pre_failure.npz'),R/'build/libtactile_sim.so']}
 (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));pair.close()
print(json.dumps(report,indent=2));sys.exit(0 if report['complete'] else 2)

