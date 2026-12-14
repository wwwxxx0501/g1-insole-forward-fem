"""Original-triangle controlled contact example; not an automatic grasp planner."""
import argparse,json,os,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'apps'),str(ROOT/'adapters/python')]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stl',type=Path,required=True);p.add_argument('--scale',type=float,default=.001)
 p.add_argument('--fixture',choices=['box','cylinder','sphere'],default='box')
 p.add_argument('--half-mm',type=float,nargs=3)
 p.add_argument('--depths-mm',type=float,nargs='+',default=[.1,.3,.5])
 p.add_argument('--output',type=Path,default=ROOT/'runs/my_stl')
 a=p.parse_args()
 if not a.stl.is_file():p.error('STL file does not exist')
 # MuJoCo compiles originals; C++ validates manifold/winding/intersections on bind.
 # Bbox inference only chooses an initial prescribed placement. It is not a hull contact approximation.
 import mujoco as mj,numpy as np
 from xml.etree import ElementTree as E
 mroot=E.Element('mujoco');asset=E.SubElement(mroot,'asset')
 E.SubElement(asset,'mesh',name='input',file=str(a.stl.resolve()),scale=' '.join([str(a.scale)]*3))
 E.SubElement(E.SubElement(mroot,'worldbody'),'geom',type='mesh',mesh='input',contype='0',conaffinity='0')
 try:
  model=mj.MjModel.from_xml_string(E.tostring(mroot,encoding='unicode'))
  vertices=np.asarray(model.mesh_vert);R=model.geom_quat[0]
  matrix=np.empty(9);mj.mju_quat2Mat(matrix,R)
  extent=np.ptp(vertices@matrix.reshape(3,3).T,axis=0)*1000
  half=a.half_mm or (extent/2).tolist()
 except Exception as exc:raise SystemExit('Mesh import rejected: '+str(exc))
 from verify_mesh_target import run
 from types import SimpleNamespace
 o=SimpleNamespace(backend='mesh',fixture=a.fixture,production_flags=False,tolerance=1e-6,
  sharp_box=True,save_all=False,slide_mm=0.,stl=str(a.stl.resolve()),stl_scale=a.scale,
  environment='disabled',case='flat',subdiv=7,graph=0 if os.getenv('TACTILE_MESH_PURE_IPC')=='1' else 1,precision='clean64',
  output=str(a.output),steps=3,depths_mm=a.depths_mm,target_half_mm=half)
 code=run(o)
 # Saved states contain contact forces and rule/area definitions for pressure postprocessing.
 # No rendering inside timed mj_step.
 if code:return code
 report=json.loads((a.output/'mesh_static.json').read_text())
 import itertools
 with np.load(ROOT/'profiles/fr3/h1.4_z4f1.npz') as z:X=z['xyz_mm'];T=z['tet']
 faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)])
 faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
 pressure_dir=a.output/'pressure';pressure_dir.mkdir(exist_ok=True)
 for statefile in a.output.glob('mesh_static_f[0-9]*.npz'):
  with np.load(statefile) as z:
   u=z['u'];forces=z['contact_force'].reshape(2,len(faces),-1,3).sum(2);points=X[None]+u
   if 'primitive_face_force_N' in z:forces=z['primitive_face_force_N'].sum(2) if os.getenv('TACTILE_MESH_PURE_IPC')=='1' else forces+z['primitive_face_force_N'].sum(2)
   tri=points[:,faces];cross=np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0]);area=.5*np.linalg.norm(cross,axis=2)
   normal=cross/np.maximum(2*area[:,:,None],1e-30);normal*=np.where(normal[:,:,2:3]<0,-1.,1.)
   pressure=np.maximum(0.,-np.sum(forces*normal,axis=2))/np.maximum(area,1e-30)*1000
   np.savez_compressed(pressure_dir/(statefile.stem+'_pressure.npz'),face_pressure_kPa=pressure,face_force_N=forces,Hall_T=z['Hall_T'])
 print(json.dumps(dict(complete=report['complete'],task='controlled indentation; not free grasp',
   mesh=str(a.stl.resolve()),extent_mm=extent.tolist(),timing=report.get('wall_ms'),
   raw_contact_and_Hall='mesh_static_f*.npz'),ensure_ascii=False))
 return 0
if __name__=='__main__':sys.exit(main())

