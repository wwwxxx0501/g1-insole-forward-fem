"""P5 bind-time collision policy rejection tests with real compiled mjModel."""
import argparse,sys,json,ctypes as ct,hashlib,os
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'adapters/python')]
import mujoco as mj
from unified import NativePair
def run(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);libpath=ROOT/'build/libtactile_mujoco.so';mj.mj_loadPluginLibrary(str(libpath));lib=ct.CDLL(str(libpath))
 ring=ET.parse(a.ring).getroot().find('asset/mesh');rows=[]
 for case in ('decomposition_valid','nonconvex_as_exact','missing_pieces','native_original','native_pad_piece','nonconvex_piece'):
  root=ET.parse(a.scene).getroot();asset=ET.SubElement(root.find('asset'),'mesh',dict(ring.attrib,name='ring_original'))
  g=root.find(".//geom[@name='object_native']");g.set('type','mesh');g.attrib.pop('size',None);g.set('mesh','ring_original');g.set('contype','0');g.set('conaffinity','0')
  body=root.find(".//body[@name='free_payload']")
  inertia=body.find('inertial')
  if inertia is None:inertia=ET.SubElement(body,'inertial')
  inertia.attrib.clear();inertia.attrib.update(pos='0 0 0',mass='.15',diaginertia='4.55e-6 4.55e-6 9e-6')
  # Exact ring decomposition from audited nonoverlapping cells. Visual target
  # remains original triangles; native pieces never touch the finger pads.
  if case!='missing_pieces':
   for x in (-1,0,1):
    for y in (-1,0,1):
     if x or y:ET.SubElement(body,'geom',name=f'piece_{x}_{y}',type='box',pos=f'{x*.006} {y*.006} 0',size='.003 .003 .001',contype='4',conaffinity='8',mass='0')
  if case=='native_original':g.set('contype','4');g.set('conaffinity','8')
  if case=='nonconvex_piece':ET.SubElement(body,'geom',name='invalid_nonconvex_piece',type='mesh',mesh='ring_original',contype='4',conaffinity='8',mass='0')
  model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mj.MjData(model);mj.mj_kinematics(model,data)
  if case=='native_pad_piece':
   pad=model.geom('left_silicone').id;model.geom_contype[pad]=8;model.geom_conaffinity[pad]=4
  sites=[model.site(s+'_face').id for s in ('left','right')];obj=model.geom('object_native').id
  def pose(i):
   R=data.site_xmat[i].reshape(3,3);B=data.geom_xmat[obj].reshape(3,3)
   return np.r_[(B.T@R).ravel(),1000*R.T@(data.geom_xpos[obj]-data.site_xpos[i]+.0074*R[:,2])]
  pair=None;row=dict(case=case,expected_accept=case=='decomposition_valid')
  try:
   os.environ['TACTILE_EXPERIMENTAL_MESH']='1'
   opts=dict(json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3'],fp32=0,cached_lu=0,compact_features=0)
   pair=NativePair(lib,model,data,family='fr3',mode='online',kind='auto',object_geom_name='object_native',mesh_environment='exact_convex' if case=='nonconvex_as_exact' else 'convex_decomposition',subdiv=3,compensate=True,seeds=[(pose(i),None) for i in sites],solver_options=opts)
   row['target_body_inertia_kgm2']=model.body_inertia[model.geom_bodyid[obj]].tolist();row['accepted']=True;row['geometry']=[p.mesh_diagnostic for p in pair.pads]
   mj.mj_step(model,data);row['unloaded_force_N']=data.sensordata.reshape(2,33)[:,:6].tolist()
  except Exception as e:row.update(accepted=False,error=repr(e))
  finally:
   if pair:pair.close()
  row['passed']=row['accepted']==row['expected_accept'];rows.append(row)
 report=dict(rows=rows,pass_all=all(r['passed'] for r in rows),scope='bind policies only; valid ring exact piece union demonstrated separately by actual sphere passage',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(libpath.read_bytes()).hexdigest())
 (out/'policy.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);return 0 if report['pass_all'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--ring',required=True);p.add_argument('--output',required=True);sys.exit(run(p.parse_args()))

