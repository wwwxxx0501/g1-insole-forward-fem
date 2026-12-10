"""Same-pose, same-history one-step A/B from an actual free-grasp trajectory."""
import os,sys,json,ctypes as ct,time,hashlib,argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'adapters/python'),str(ROOT/'apps/verification')]
import mujoco as mj
from unified import NativePair,cp
from surface_witness import previous
from fr3_cpu import assemble
from mesh_numpy_reference import MeshReference
from analytic_box_reference import tractions
def run(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 source=Path(a.source);states=sorted(source.glob('*_pre*.npz'))
 if len(states)!=100:raise ValueError('exactly100 preserved pre-step states required')
 scene=next(source.glob('*.xml'));plugin=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin))
 lib.pilot_trace.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p];lib.primary_exit_info.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
 results={}
 for backend in ('box','mesh'):
  root=ET.parse(scene).getroot()
  if backend=='mesh':
   g=root.find(".//geom[@name='object_native']");g.set('type','mesh');g.attrib.pop('size',None);g.set('mesh','ab_original')
   ET.SubElement(root.find('asset'),'mesh',name='ab_original',file=str(Path(a.stl).resolve()),scale='.001 .001 .001')
  m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mj.MjData(m)
  mj.mj_setState(m,d,np.load(states[0])['state'],mj.mjtState.mjSTATE_INTEGRATION);mj.mj_kinematics(m,d)
  obj=m.geom('object_native').id;sites=[m.site(s+'_face').id for s in ('left','right')]
  def pose(i):
   r=d.site_xmat[i].reshape(3,3);b=d.geom_xmat[obj].reshape(3,3)
   return np.r_[(b.T@r).ravel(),1000*r.T@(d.geom_xpos[obj]-d.site_xpos[i]+.0074*r[:,2])]
  kwargs=dict(family='fr3',mode='online',kind=backend,object_geom_name='object_native',seeds=[(pose(i),None) for i in sites],subdiv=3,compensate=True)
  if backend=='mesh':kwargs['mesh_environment']='exact_convex'
  else:kwargs['box_edge_mm']=0.
  opts=dict(json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3'],max_N=1e-6,fp32=0,cached_lu=0,compact_features=0)
  os.environ['TACTILE_EXPERIMENTAL_MESH']='1'
  pair=NativePair(lib,m,d,solver_options=opts,**kwargs);rows=[];cpu=[]
  target_rotation=Rotation.from_quat(np.asarray(m.geom_quat[obj])[[1,2,3,0]]).as_matrix()
  target_shift=np.asarray(m.geom_pos[obj])*1000
  ref=None
  if backend=='mesh':
   mid=m.geom_dataid[obj];va=m.mesh_vertadr[mid];fa=m.mesh_faceadr[mid]
   ref=MeshReference(1000*np.asarray(m.mesh_vert[va:va+m.mesh_vertnum[mid]],float),m.mesh_face[fa:fa+m.mesh_facenum[mid]])
  try:
   for k,file in enumerate(states):
    snapshot=np.load(file);mj.mj_setState(m,d,snapshot['state'],mj.mjtState.mjSTATE_INTEGRATION)
    if backend=='mesh':
     for side,pad in enumerate(pair.pads):
      start=int(m.plugin_stateadr[side])+3*len(pad.X);prior=d.plugin_state[start:start+12]
      old=prior[:9].copy().reshape(3,3)
      prior[9:]+=old.T@target_shift;prior[:9]=(target_rotation.T@old).ravel()
      # Anchors are target-local residual coordinates, unlike pad-local u.
      # This is only a rigid coordinate change of identical physical history.
      anchor=d.plugin_state[start+13:start+13+3*len(pad.X)].reshape(-1,3)
      anchor[:]=anchor@target_rotation
    for side in (0,1):
     if lib.restore_tactile_snapshot(d._address,side):raise RuntimeError('history restore')
     info=snapshot['info'][side].copy();field=snapshot['field'][side].copy()
     if lib.tactile_field_snapshot(d._address,side,1,info.ctypes.data,field.ctypes.data):raise RuntimeError('field restore')
    history=previous(pair,m,d);begin,end=cp.cuda.Event(),cp.cuda.Event()
    begin.record();tick=time.perf_counter();mj.mj_step(m,d);end.record();end.synchronize()
    row=dict(index=k,source_state=file.name,wall_ms=1000*(time.perf_counter()-tick),event_span_ms=float(cp.cuda.get_elapsed_time(begin,end)),wrench=d.sensordata.reshape(2,33)[:,:6].tolist(),Hall_uT=(d.sensordata.reshape(2,33)[:,6:]*1e6).tolist())
    trace=np.zeros((2,12));exits=np.zeros((2,2),'i')
    for side in (0,1):lib.pilot_trace(d._address,side,trace[side].ctypes.data);lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
    row['trace']=trace.tolist();row['exits']=exits.tolist()
    row['valid']=bool((trace[:,9]<=1e-6).all() and (trace[:,10:12]>0).all());rows.append(row)
    if not row['valid']:raise ValueError('strict physical gate')
    if k in (0,49,99):
     cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text());scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
     for side,pad in enumerate(pair.pads):
      u=pad.q.get();p=pad.pose.get();old,prior,anchor=history[side];moment=np.zeros(3)
      def provider(pos,before,area,w,ix):
       force=ref.tractions(pos,before,area,w,ix,p,prior,anchor) if ref else tractions(pos,before,area,w,ix,p,prior,anchor,1000*np.asarray(m.geom_size[obj]))
       moment[:]+=np.cross(pos,force).sum((0,1))*.001
       return force
      mx,l2,J,F=assemble(pad.X,pad.T,pad.fixed,pad.mat,pad.faces,pad.rule.get(),u,old,p,prior,anchor,scale,cal,dt_s=m.opt.timestep,traction_provider=provider)
      output=np.asarray(row['wrench'])[side];df=float(np.linalg.norm(F-output[:3]));dm=float(np.linalg.norm(moment-output[3:]))
      cpu.append(dict(index=k,side=side,max_N=float(mx),L2_N=float(l2),min_J=float(J),force_diff_N=df,moment_diff_Nm=dm,passed=bool(mx<=1e-6 and df<1e-9 and dm<1e-9 and J>0)))
   results[backend]=dict(complete=True,rows=rows,cpu=cpu)
  except Exception as exc:results[backend]=dict(complete=False,error=repr(exc),rows=rows,cpu=cpu)
  finally:pair.close()
 result=dict(scope='100 independent same-input/history one-step replays from450-549 of a free grasp. Restore outside timers; not continuous production speed.',solver_tolerance_N=1e-6,results=results,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dependency_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'apps/verification/analytic_box_reference.py',ROOT/'apps/verification/mesh_numpy_reference.py',ROOT/'apps/verification/fr3_cpu.py',ROOT/'adapters/python/unified.py']},config_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'configs/default_runtime.json',ROOT/'configs/calibrated_shared_material.json',ROOT/'profiles/fr3/equivalent_modulus.json',ROOT/'profiles/fr3/h1.4_z4f1.npz']},binary_sha256=hashlib.sha256(plugin.read_bytes()).hexdigest(),inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in states})
 (out/'same_input_ab.json').write_text(json.dumps(result,indent=2));print({k:(v['complete'],len(v['rows']),v.get('error')) for k,v in results.items()},flush=True)
 return 0 if all(z['complete'] for z in results.values()) else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--stl',required=True);p.add_argument('--output',required=True);sys.exit(run(p.parse_args()))

