"""Independent CPU full-FEM equilibrium audit for saved mesh-target states."""
import argparse,itertools,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'apps/verification')]
import mujoco as mj
from fr3_cpu import assemble
from mesh_numpy_reference import MeshReference
def main(args):
 folder=Path(args.input)
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'))
 model=mj.MjModel.from_xml_path(str(folder/(args.name+'.xml')))
 geom=model.geom('object_native' if any(model.geom(i).name=='object_native' for i in range(model.ngeom)) else 'object_visual').id;asset=model.geom_dataid[geom]
 va=model.mesh_vertadr[asset];nv=model.mesh_vertnum[asset];fa=model.mesh_faceadr[asset];nf=model.mesh_facenum[asset]
 reference=MeshReference(1000*np.asarray(model.mesh_vert[va:va+nv],dtype=float),model.mesh_face[fa:fa+nf])
 z=np.load(ROOT/'profiles/fr3/h1.4_z4f1.npz');X=z['xyz_mm'];T=z['tet'];fixed=z['fixed'];mat=z['mat']
 faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)])
 faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
 cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text())
 scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
 source_log=json.loads((folder/(args.name+'.json')).read_text())
 rows=[]
 for path in sorted(folder.glob(args.name+'_f*.npz')):
  suffix=path.stem.rsplit('_f',1)[1]
  if not suffix.isdigit():continue
  frame=int(suffix);state=np.load(path)
  for side in (0,1):
   moment=np.zeros(3);u=state['u'][side];old=state['previous'][side];pose=state['pose'][side]
   prior=state['prior'][side];anchor=state['anchor'][side]
   def provider(pos,before,area,w,ix):
    traction=reference.tractions(pos,before,area,w,ix,pose,prior,anchor)
    moment[:]+=np.cross(pos,traction).sum((0,1))*.001
    return traction
   maxr,l2,J,F=assemble(X,T,fixed,mat,faces,state['rule'][side],u,old,pose,prior,anchor,scale,cal,
                       dt_s=float(state['step_dt_s']) if 'step_dt_s' in state else float(source_log['dt']),traction_provider=provider)
   published=state['wrench'][side] if 'wrench' in state else np.asarray(source_log['rows'][frame]['wrench'])[side]
   df=float(np.linalg.norm(F-published[:3]));dm=float(np.linalg.norm(moment-published[3:6]))
   row=dict(frame=frame,side=side,max_N=float(maxr),L2_N=float(l2),min_J=float(J),force_diff_N=df,moment_diff_Nm=dm,
            pass_equilibrium=bool(maxr<=args.tolerance and df<1e-9 and dm<1e-9 and J>0))
   rows.append(row)
 report=dict(tolerance_N=args.tolerance,scope='independent NumPy original-triangle feature/contact assembly + existing CPU FP64 material reassembly; CCD separately tested',
             rows=rows,pass_all=bool(rows) and all(r['pass_equilibrium'] for r in rows))
 report['provenance']={'source_sha256':{
   str(file.relative_to(ROOT)):hashlib.sha256(file.read_bytes()).hexdigest()
   for file in [Path(__file__),ROOT/'apps/verification/fr3_cpu.py',ROOT/'apps/verification/mesh_numpy_reference.py']},
   'input_sha256':{str(file):hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in [ROOT/'configs/calibrated_shared_material.json',
                                ROOT/'profiles/fr3/equivalent_modulus.json',
                                ROOT/'profiles/fr3/h1.4_z4f1.npz']},
   'state_sha256':{file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in folder.glob('*.npz')}}
 (folder/'independent_mesh_cpu.json').write_text(json.dumps(report,indent=2))
 print(json.dumps(report,indent=2),flush=True)
 return 0 if report['pass_all'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--name',default='mesh_concave');p.add_argument('--tolerance',type=float,default=1e-6)
 sys.exit(main(p.parse_args()))

