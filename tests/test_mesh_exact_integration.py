"""Frozen-state diagnostic for the three production residual dispatches."""
import os,sys,ctypes as ct,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'adapters/python'),str(ROOT/'apps/verification')]
import mujoco as mj
from unified import NativePair,cp
from mesh_numpy_reference import MeshReference
from mesh_exact_numpy import ExactReference
def main():
 out=ROOT/'runs/YCB_exact_ipc_20261210/stage1';source=ROOT/'runs/V2/B2/C2/C2';z=np.load(source/'mesh_static_f32.npz')
 os.environ['TACTILE_EXPERIMENTAL_MESH']='1';mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));lib=ct.CDLL(str(ROOT/'build/libtactile_mujoco.so'));P=ct.c_void_p
 m=mj.MjModel.from_xml_path(str(source/'mesh_static.xml'));d=mj.MjData(m)
 opts=json.loads((source/'mesh_static.json').read_text())['solver_options'];opts.update(graph=0,fp32=1,cached_lu=0);opts['backend_environment']={}
 pair=NativePair(lib,m,d,solver_options=opts,family='fr3',mode='online',kind='auto',seeds=[(z['pose'][j],z['u'][j]) for j in (0,1)],compensate=True,subdiv=7,object_geom_name='object_native',mesh_environment='disabled')
 lib.inspect_mesh_contact_mode.argtypes=[P,ct.c_int,P,P,ct.c_int]
 rows=[];dumps=[]
 for j,pad in enumerate(pair.pads):
  with pad.stream:
   pad.previous.set(z['previous'][j]);pad.prior.set(z['prior'][j]);pad.rule.set(z['rule'][j]);anchor=cp.asarray(z['anchor'][j]);original_rule=pad.rule.get();nq=len(pad.faces)*pad.rule.shape[1];buf=cp.empty(3*pad.nf+25*nq,'d');mode_results=[]
   for mode in (0,1,2):
    assert lib.inspect_mesh_contact_mode(d._address,j,buf.data.ptr,anchor.data.ptr,mode)==0
    pad.stream.synchronize();mode_results.append(buf.get());dumps.append(mode_results[-1])
  assert np.array_equal(original_rule.view('u8'),pad.rule.get().view('u8'))
  rows.append(dict(weights_bitwise_unchanged=True,side=j,path01_max_abs=float(np.max(np.abs(mode_results[0][:3*pad.nf]-mode_results[1][:3*pad.nf]))),path02_max_abs=float(np.max(np.abs(mode_results[0][:3*pad.nf]-mode_results[2][:3*pad.nf]))),contact_equal=all(np.array_equal(mode_results[0][3*pad.nf:],a[3*pad.nf:]) for a in mode_results[1:])))
 report=dict(rows=rows,weight=os.getenv('TACTILE_MESH_EXACT_IPC_WEIGHT'),enabled=os.getenv('TACTILE_MESH_EXACT_IPC'),note='FP32 material/reduction routes compared to exact FP64 residual; no tolerance relaxed')
 np.savez_compressed(out/('paths_'+os.getenv('TACTILE_MESH_EXACT_IPC','0')+'.npz'),**{str(i):a for i,a in enumerate(dumps)})
 (out/('paths_'+os.getenv('TACTILE_MESH_EXACT_IPC','0')+'.json')).write_text(json.dumps(report,indent=2));print(report)
 assert all(a['contact_equal'] and max(a['path01_max_abs'],a['path02_max_abs'])<1e-5 for a in rows)
 pair.close()

if __name__=='__main__':main()
