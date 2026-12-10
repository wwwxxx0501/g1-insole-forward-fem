"""CPU MuJoCo environment-only L0, independently reports original-surface table clearance."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,trimesh,mujoco as mj
from xml.etree import ElementTree as ET
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
src=Path(a.manifest).resolve();base=src.parent;v=json.loads(src.read_text());mesh=trimesh.load(base/v['mesh_file'],force='mesh')
root=ET.Element('mujoco');ET.SubElement(root,'option',timestep='.001',gravity='0 0 -9.81');asset=ET.SubElement(root,'asset');wb=ET.SubElement(root,'worldbody')
ET.SubElement(wb,'geom',name='table',type='plane',size='1 1 .1',contype='8',conaffinity='4')
b=ET.SubElement(wb,'body',name='payload',pos=f"0 0 {-mesh.bounds[0,2]*.001+.001}");ET.SubElement(b,'freejoint')
fmt=lambda x:' '.join(map(str,x))
ET.SubElement(b,'inertial',pos=fmt(v['inertial_pos_m']),mass=str(v['mass_kg']),fullinertia=fmt(v['fullinertia_kg_m2']))
ET.SubElement(asset,'mesh',name='original',file=str(base/v['mesh_file']),scale='.001 .001 .001')
ET.SubElement(b,'geom',name='object_visual',type='mesh',mesh='original',contype='0',conaffinity='0',mass='0')
for i,file in enumerate(v['coacd_parts']):
 name=f'object_coll_{i}';ET.SubElement(asset,'mesh',name=name,file=str(base/file),scale='.001 .001 .001')
 ET.SubElement(b,'geom',name=name,type='mesh',mesh=name,contype='4',conaffinity='8',mass='0',friction='.7 .001 .001')
if not v['coacd_parts']:raise ValueError('No environment collision parts; L0 cannot run')
model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mj.MjData(model)
vertices=mesh.vertices*.001;rows=[]
for k in range(200):
 mj.mj_step(model,data);R=data.xmat[1].reshape(3,3);height=(vertices@R.T+data.xpos[1])[:,2].min()*1000
 rows.append(dict(frame=k,min_original_surface_table_gap_mm=float(height),contacts=int(data.ncon)))
out=Path(a.output);out.mkdir(parents=True,exist_ok=True);mj.mj_saveLastXML(str(out/'scene.xml'),model)
info=dict(complete=True,steps=200,rows=rows,min_original_surface_table_gap_mm=min(x['min_original_surface_table_gap_mm'] for x in rows),final_gap_mm=rows[-1]['min_original_surface_table_gap_mm'],native_environment_contact_frames=sum(x['contacts']>0 for x in rows),masks=dict(object_visual=[0,0],object_coll=[4,8],table=[8,4]),overflow=0,overflow_scope='no FEM candidates in CPU-only L0',strict_nonpenetration=all(x['min_original_surface_table_gap_mm']>=0 for x in rows),scope='native MuJoCo environmental proxy contacts; measured soft-contact penetration is NOT FEM min_d',sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),src,base/v['mesh_file']]})
(out/'metrics.json').write_text(json.dumps(info,indent=2));print(json.dumps({k:v for k,v in info.items() if k!='rows'}))

