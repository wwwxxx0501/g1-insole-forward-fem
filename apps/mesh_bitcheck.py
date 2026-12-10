"""Frozen C2 exact byte comparison; also reports same-mode reduction noise."""
import subprocess
import argparse,ctypes as ct,json,sys,os,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'adapters/python')]
import mujoco as mj
from unified import NativePair,cp
def main(a):
 os.environ['TACTILE_EXPERIMENTAL_MESH']='1';out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 src=Path(a.input) if a.input else ROOT/'runs/S7/conformance_final/C2';z=np.load(Path(a.state) if a.state else src/'mesh_static_f32.npz')
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));lib=ct.CDLL(str(ROOT/'build/libtactile_mujoco.so'));P=ct.c_void_p
 m=mj.MjModel.from_xml_path(str(src/'mesh_static.xml'));d=mj.MjData(m)
 opts=json.loads((src/'mesh_static.json').read_text())['solver_options'];opts.update(graph=0)
 pair=NativePair(lib,m,d,solver_options=opts,family='fr3',mode='online',kind='auto',seeds=[(z['pose'][j],z['u'][j]) for j in (0,1)],compensate=True,subdiv=a.subdiv,object_geom_name='object_native',mesh_environment='disabled')
 lib.configure_mesh_scan.argtypes=[P,ct.c_int,ct.c_int];lib.inspect_mesh_contact.argtypes=[P,ct.c_int,P,P]
 arrays=[];tim=[]
 pad=pair.pads[0];nq=len(pad.faces)*pad.rule.shape[1];length=3*pad.nf+25*nq
 try:
  with pad.stream:
   pad.previous.set(z['previous'][0]);pad.prior.set(z['prior'][0]);pad.rule.set(z['rule'][0]);anchor=cp.asarray(z['anchor'][0]);buffer=cp.empty(length,'d')
   for mode in (1,1,0):
    if lib.configure_mesh_scan(d._address,0,mode):raise RuntimeError('scan setup')
    begin,end=cp.cuda.Event(),cp.cuda.Event();begin.record()
    if lib.inspect_mesh_contact(d._address,0,buffer.data.ptr,anchor.data.ptr):raise RuntimeError('frozen inspection')
    end.record();end.synchronize();tim.append(float(cp.cuda.get_elapsed_time(begin,end)));arrays.append(buffer.get())
  fields={};offset=0
  for name,n in [('nodal_residual',3*pad.nf),('force',3*nq),('Hessian',9*nq),('scalars',3*nq),('point',3*nq),('friction',3*nq),('normals',4*nq)]:
   x,y,v=[r[offset:offset+n] for r in arrays];offset+=n
   fields[name]=dict(numeric_equal=bool(np.array_equal(x,v)),self_repeat_max_abs=float(np.max(np.abs(x-y))),bytes_equal=bool(np.array_equal(x.view('u8'),v.view('u8'))),self_repeat_bytes_equal=bool(np.array_equal(x.view('u8'),y.view('u8'))),changed=int(np.count_nonzero(x.view('u8')!=v.view('u8'))),max_abs=float(np.max(np.abs(x-v))))
  report=dict(fields=fields,all_contact_numeric_equal=all(v['numeric_equal'] for k,v in fields.items() if k!='nodal_residual'),zero_sign_policy='IEEE +0 == -0 accepted numerically; byte comparisons retained; existing nodal reduction repeat noise is reported separately',all_contact_bytes_equal=all(v['bytes_equal'] for k,v in fields.items() if k!='nodal_residual'),all_bytes_equal=all(v['bytes_equal'] for v in fields.values()),event_span_including_dump_ms=tim,library_sha256=hashlib.sha256((ROOT/'build/libtactile_sim.so').read_bytes()).hexdigest(),scope='same saved displacement/history/rule; per-sample production fields; existing nodal scatter repeat noise separately shown')
  report['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
  report['sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'adapters/python/unified.py',Path(a.state) if a.state else src/'mesh_static_f32.npz',src/'mesh_static.json',src/'mesh_static.xml',ROOT/'configs/calibrated_shared_material.json',ROOT/'tests/assets/stl/cylinder256.stl']}
  (out/'metrics.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'arrays.npz',scan=arrays[0],repeat=arrays[1],optimized=arrays[2]);print(report,flush=True)
 finally:pair.close()
 return 0 if report['all_contact_numeric_equal'] else 2
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--input');p.add_argument('--state');p.add_argument('--subdiv',type=int,default=7);sys.exit(main(p.parse_args()))

