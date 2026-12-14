"""Independent CPU full-FEM equilibrium audit for saved mesh-target states."""
import argparse,itertools,json,sys,hashlib,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'apps/verification')]
import mujoco as mj
from fr3_cpu import assemble
from mesh_numpy_reference import MeshReference
def target_asset(model,name=None):
 names=[name] if name else ['object_native','object_visual']
 for candidate in names:
  geom=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,candidate)
  if geom<0:continue
  asset=int(model.geom_dataid[geom])
  if model.geom_type[geom]!=mj.mjtGeom.mjGEOM_MESH or not 0<=asset<model.nmesh:
   raise ValueError(f"{candidate!r} requires mjGEOM_MESH and valid geom_dataid. Select --object-geom <mesh geom name>.")
  return asset
 raise ValueError(f"Missing target geom {names}. Select --object-geom <mesh geom name> from the saved XML.")

def main(args):
 folder=Path(args.input)
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'))
 model=mj.MjModel.from_xml_path(str(folder/(args.name+'.xml')))
 asset=target_asset(model,getattr(args,'object_geom',None))
 va=model.mesh_vertadr[asset];nv=model.mesh_vertnum[asset];fa=model.mesh_faceadr[asset];nf=model.mesh_facenum[asset]
 reference=MeshReference(1000*np.asarray(model.mesh_vert[va:va+nv],dtype=float),model.mesh_face[fa:fa+nf])
 z=np.load(ROOT/'profiles/fr3/h1.4_z4f1.npz');X=z['xyz_mm'];T=z['tet'];fixed=z['fixed'];mat=z['mat']
 faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)])
 faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
 cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text())
 scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
 source_log=json.loads((folder/(args.name+'.json')).read_text())
 from mesh_exact_numpy import ExactReference,PureReference
 # A saved state's producer defines its physics; the current shell must not
 # silently reinterpret an enabled state as disabled (or conversely).
 saved=source_log.get('exact_ipc')
 recorded=source_log.get('provenance',{}).get('backend_environment',{}).copy()
 recorded.update(source_log.get('provenance',{}).get('backend_environment_after_bind',{}))
 if args.exact_weight is not None:alpha=float(args.exact_weight)
 elif saved is not None:alpha=float(saved['weight']) if saved.get('enabled') else 0.
 elif 'TACTILE_MESH_EXACT_IPC' in recorded:alpha=float(recorded.get('TACTILE_MESH_EXACT_IPC_WEIGHT','1e-4')) if recorded['TACTILE_MESH_EXACT_IPC']=='1' else 0.
 else:alpha=float(os.getenv('TACTILE_MESH_EXACT_IPC_WEIGHT','1e-4')) if os.getenv('TACTILE_MESH_EXACT_IPC')=='1' else 0.
 if not np.isfinite(alpha) or alpha<0:raise ValueError('invalid exact IPC verification weight')
 pure=source_log.get('pure_ipc',source_log.get('provenance',{}).get('pure_ipc',{}))
 pure_enabled=pure.get('enabled',False)
 coeff=tuple(pure.get(k,v) for k,v in [('c_fv',.5),('c_vf',.5),('c_ee',.35)])
 exact=PureReference(reference,faces) if pure_enabled else ExactReference(reference,faces) if alpha else None
 rows=[]
 log_by_frame={int(r.get('frame',i)):r for i,r in enumerate(source_log.get('rows',[]))}
 for path in sorted(folder.glob(args.name+'_f*.npz')):
  suffix=path.stem.rsplit('_f',1)[1]
  if not suffix.isdigit():continue
  frame=int(suffix);state=np.load(path)
  for side in (0,1):
   moment=np.zeros(3);u=state['u'][side];old=state['previous'][side];pose=state['pose'][side]
   prior=state['prior'][side];anchor=state['anchor'][side]
   extra=(exact.evaluate(X,u,pose,old,prior,anchor,coeff) if pure_enabled else exact.evaluate(X,u,pose,alpha)) if exact else None
   if extra:moment[:]+=extra['wrench'][3:]
   def provider(pos,before,area,w,ix):
    traction=np.zeros_like(pos) if pure_enabled else reference.tractions(pos,before,area,w,ix,pose,prior,anchor)
    moment[:]+=np.cross(pos,traction).sum((0,1))*.001
    return traction
   stats={};maxr,l2,J,F=assemble(X,T,fixed,mat,faces,state['rule'][side],u,old,pose,prior,anchor,scale,cal,
                       dt_s=float(state['step_dt_s']) if 'step_dt_s' in state else float(source_log['dt']),traction_provider=provider,diagnostics=stats,extra_contact_forces=extra['force'] if extra else None)
   published=state['wrench'][side] if 'wrench' in state else np.asarray(log_by_frame[frame]['wrench'])[side]
   df=float(np.linalg.norm(F-published[:3]));dm=float(np.linalg.norm(moment-published[3:6]))
   row=dict(**stats,primitive_counts=extra['counts'] if extra else [0,0,0],primitive_energy_Nmm=extra['energy'] if extra else 0.,frame=frame,side=side,max_N=float(maxr),L2_N=float(l2),min_J=float(J),force_diff_N=df,moment_diff_Nm=dm,
            pass_equilibrium=bool(maxr<=args.tolerance and df<1e-9 and dm<1e-9 and J>0))
   rows.append(row)
 report=dict(pure_ipc=pure,tolerance_N=args.tolerance,exact_primitive_weight=alpha,scope='independent NumPy original-triangle feature/contact assembly + existing CPU FP64 material reassembly; CCD separately tested',
             rows=rows,pass_all=bool(rows) and all(r['pass_equilibrium'] for r in rows))
 report['provenance']={'source_sha256':{
   str(file.relative_to(ROOT)):hashlib.sha256(file.read_bytes()).hexdigest()
   for file in [Path(__file__),ROOT/'apps/verification/fr3_cpu.py',ROOT/'apps/verification/mesh_numpy_reference.py',ROOT/'apps/verification/mesh_exact_numpy.py']},
   'input_sha256':{str(file):hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in [ROOT/'configs/calibrated_shared_material.json',
                                ROOT/'profiles/fr3/equivalent_modulus.json',
                                ROOT/'profiles/fr3/h1.4_z4f1.npz']},
   'state_sha256':{file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in folder.glob('*.npz')}}
 output=Path(args.output) if args.output else folder/'independent_mesh_cpu.json'
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2))
 print(json.dumps(report,indent=2),flush=True)
 return 0 if report['pass_all'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--object-geom');p.add_argument('--name',default='mesh_concave');p.add_argument('--tolerance',type=float,default=1e-6);p.add_argument('--exact-weight',type=float);p.add_argument('--output',help='Optional separate JSON path; never overwrites frozen evidence when set')
 sys.exit(main(p.parse_args()))

