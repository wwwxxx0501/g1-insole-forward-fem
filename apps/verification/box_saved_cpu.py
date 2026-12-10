"""Reaudit saved analytic-box fixtures using their actual dimensions and edge radius."""
import argparse,json,sys,itertools,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'apps/verification')]
import mujoco as mj
from fr3_cpu import assemble
def run(a):
 folder=Path(a.input);record=json.loads((folder/(a.name+'.json')).read_text())
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));m=mj.MjModel.from_xml_path(str(folder/(a.name+'.xml')))
 half=1000*np.asarray(m.geom('object_native').size)
 z=np.load(ROOT/'profiles/fr3/h1.4_z4f1.npz');X,T,fixed,mat=[z[k] for k in ('xyz_mm','tet','fixed','mat')]
 faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)]);faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
 cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text());scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient'];rows=[]
 for p in sorted(folder.glob(a.name+'_f*.npz')):
  frame=int(p.stem.rsplit('_f',1)[1]);state=np.load(p)
  for side in (0,1):
   mx,l2,J,F=assemble(X,T,fixed,mat,faces,state['rule'][side],state['u'][side],state['previous'][side],state['pose'][side],state['prior'][side],state['anchor'][side],scale,cal,dt_s=record['dt'],box_half=half,box_edge=a.edge)
   dif=float(np.linalg.norm(F-np.asarray(record['rows'][frame]['wrench'])[side,:3]))
   rows.append(dict(frame=frame,side=side,max_N=float(mx),L2_N=float(l2),min_J=float(J),force_diff_N=dif,passed=bool(mx<=a.tolerance and dif<1e-9 and J>0)))
 report=dict(scope='same CPU full feature equations, actual saved model box extents, explicit edge radius; supersedes out-of-scope default-size embedded oracle checks',rows=rows,pass_all=all(r['passed'] for r in rows),box_half_mm=half.tolist(),edge_mm=a.edge,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'apps/verification/fr3_cpu.py']},state_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob(a.name+'_f*.npz')})
 (folder/'independent_box_cpu_correct_dimensions.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 return 0 if report['pass_all'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--name',required=True);p.add_argument('--edge',type=float,required=True);p.add_argument('--tolerance',type=float,default=1e-6);sys.exit(run(p.parse_args()))

