"""Same frozen face geometry: vertex-distance upper seed off versus on."""
import hashlib
import argparse,ctypes as ct,json,time,sys,subprocess,os
from pathlib import Path
import numpy as np
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'adapters/python')]
import mujoco as mj
from unified import NativePair,cp
def main(a):
 os.environ['TACTILE_EXPERIMENTAL_MESH']='1'
 folder=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 state=np.load(a.state);record=json.loads((folder/(a.name+'.json')).read_text())
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));lib=ct.CDLL(str(ROOT/'build/libtactile_mujoco.so'));P=ct.c_void_p
 m=mj.MjModel.from_xml_path(str(folder/(a.name+'.xml')));d=mj.MjData(m);poses=state['pose'].copy()
 if a.stl:
  mj.mj_kinematics(m,d);g=m.geom('object_native').id;oldB=d.geom_xmat[g].reshape(3,3).copy();oldp=d.geom_xpos[g].copy()
  xml=ET.parse(folder/(a.name+'.xml')).getroot();target=xml.find(".//geom[@name='object_native']");asset=xml.find(".//mesh[@name='"+target.get('mesh')+"']");asset.set('file',str(Path(a.stl).resolve()))
  m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mj.MjData(m);mj.mj_kinematics(m,d);g=m.geom('object_native').id;newB=d.geom_xmat[g].reshape(3,3);newp=d.geom_xpos[g]
  for j in (0,1):
   A=poses[j,:9].reshape(3,3).copy();padR=oldB@A
   poses[j,:9]=(newB.T@oldB@A).ravel();poses[j,9:]+=1000*padR.T@(newp-oldp)
 opts=dict(record['solver_options']);opts.update(graph=0)
 pair=NativePair(lib,m,d,solver_options=opts,family='fr3',mode='online',kind='auto',
   seeds=[(poses[j],state['u'][j]) for j in (0,1)],compensate=True,
   object_geom_name='object_native',mesh_environment='disabled',subdiv=7)
 lib.mesh_probe_bounds.argtypes=[P,ct.c_int,P,ct.c_int]
 results=[];arrays={};cache_build_ms=None
 if any(k>=4 for k in a.modes):
  with pair.pads[0].stream:
   begin,end=cp.cuda.Event(),cp.cuda.Event();begin.record()
   if lib.mesh_probe_bounds(d._address,0,0,3):raise RuntimeError('cache build')
   end.record();end.synchronize();cache_build_ms=float(cp.cuda.get_elapsed_time(begin,end))
 provenance={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'cpp/unified/cpp/contact/mesh_bounds.cuh',ROOT/'cpp/unified/cpp/contact/mesh_bvh.cuh',ROOT/'build/libtactile_sim.so',ROOT/'build/libtactile_mujoco.so',Path(a.state),folder/(a.name+'.xml')]}
 for mesh in ET.parse(folder/(a.name+'.xml')).getroot().findall('.//asset/mesh'):
  file=Path(mesh.get('file',''))
  if file.is_file():provenance[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
 for file in [ROOT/'configs/calibrated_shared_material.json',folder/(a.name+'.json'),ROOT/'profiles/fr3/h1.4_z4f1.npz']:
  provenance[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
 patch=subprocess.check_output(['git','diff','HEAD'],cwd=ROOT);provenance['working_patch_sha256']=hashlib.sha256(patch).hexdigest()
 (out/'source.patch').write_bytes(patch)
 try:
  for mode in a.modes:
   pad=pair.pads[0]
   with pad.stream:
    buffer=cp.empty((len(pad.faces),8),'d')
    pad.previous.set(state['previous'][0]);pad.prior.set(state['prior'][0])
    if lib.mesh_probe_bounds(d._address,0,buffer.data.ptr,mode):raise RuntimeError('probe launch')
    pad.stream.synchronize()
    wall=[];gpu=[]
    for repeat in range(a.repeats):
     begin,end=cp.cuda.Event(),cp.cuda.Event();begin.record();t=time.perf_counter()
     if lib.mesh_probe_bounds(d._address,0,buffer.data.ptr,mode):raise RuntimeError('probe launch')
     end.record();end.synchronize();wall.append(1000*(time.perf_counter()-t));gpu.append(cp.cuda.get_elapsed_time(begin,end))
    b=buffer.get();arrays['upper_seed_'+str(mode)]=b
   def stats(v):return dict(p50=float(np.median(v)),p99=float(np.quantile(v,.99)),avg=float(np.mean(v)))
   results.append(dict(cache_hits=int(b[:,7].sum()) if mode>=4 else None,mode=mode,upper_seed=bool(mode),wall_ms=stats(wall),gpu_event_ms=stats(gpu),
    support_plane_exits=int(b[:,6].sum()),full_traversal_queries=int(((b[:,6]==0)&(b[:,7]==0)).sum()) if mode>=4 else int((b[:,6]==0).sum()),
    complete_tree_queries=int((b[:,4]>=pair.pads[0].mesh_diagnostic['triangles']).sum()) if 'triangles' in pair.pads[0].mesh_diagnostic else None,
    nodes_visited=int(b[:,3].sum()),triangles_tested=int(b[:,4].sum()),GJK_iterations=int(b[:,5].sum())))
  b,c=list(arrays.values())[0],list(arrays.values())[-1];changed=np.flatnonzero(np.signbit(b[:,0])!=np.signbit(c[:,0]))
  np.savez_compressed(out/'per_face.npz',**arrays)
  report=dict(probe_version=2,cache_prebuild_cuda_event_ms=cache_build_ms,comparison_modes={'1':'baseline seeded-upper traversal','2':'tightened traversal and guarded early-stop GJK','4':'same optimized six-point hull without cache reuse','5':'same hull with cached Lipschitz proof or exact fallback'},sha256=provenance,mesh_triangles=pair.pads[0].mesh_diagnostic['triangles'],scope='frozen original target and skin faces; certificate microbenchmark only, not end-to-end FEM',
   git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),rows=results,
   lower_sign_changes=[dict(face=int(i),old=float(b[i,0]),new=float(c[i,0]),reason='different traversal lower bound; investigate before acceptance') for i in changed],
   old_nonpositive_to_positive=np.flatnonzero((b[:,0]<=0)&(c[:,0]>0)).tolist(),positive_exceeds_old_upper=np.flatnonzero((c[:,0]>0)&(c[:,0]>b[:,1])).tolist(),max_lower_difference_mm=float(np.max(np.abs(b[:,0]-c[:,0]))),all_valid=bool((b[:,2]>0).all() and (c[:,2]>0).all()))
  (out/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 finally:pair.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--name',default='mesh_static');p.add_argument('--state',required=True);p.add_argument('--output',required=True);p.add_argument('--stl');p.add_argument('--modes',type=int,nargs='+',default=[0,1]);p.add_argument('--repeats',type=int,default=5)
 main(p.parse_args())

