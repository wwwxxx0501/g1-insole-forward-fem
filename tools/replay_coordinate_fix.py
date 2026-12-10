"""Display-only correction for legacy G1 skin world coordinates; never changes simulation."""
import argparse,json,hashlib,shutil
from pathlib import Path
import numpy as np,mujoco as mj
from xml.etree import ElementTree as ET
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
src=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
with np.load(src,allow_pickle=False) as z:data={k:z[k] for k in z.files}
stem=src.stem.replace('_video_traj','');record_path=src.with_name(stem+'.json');record=json.loads(record_path.read_text())
if str(data['family'])!='g1':raise ValueError('G1 only')
if int(data.get('skin_coordinate_version',1))>=2:raise ValueError('already corrected; refusing a second offset')
if 'skin_nodes_world_m' not in data:raise ValueError('no original solved-surface recording')
scene=Path(str(data['scene_xml']));xml=ET.parse(scene).getroot()
for e in list(xml.findall('extension')):xml.remove(e)
for sensor in xml.findall('sensor'):
 for child in list(sensor):
  if child.tag=='plugin':sensor.remove(child)
model=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mj.MjData(model)
for i,k in enumerate(data['step']):
 # Prefer the recorded preceding integration state for the frame used by the solver.
 previous=record['rows'][int(k)-1].get('joint_qpos') if int(k)>0 else None
 d.qpos[:]=previous if previous is not None else data['qpos'][i];mj.mj_kinematics(model,d)
 for side,label in enumerate(('left','right')):
  site=model.site(label+'_insole_pcb').id;R=d.site_xmat[site].reshape(3,3)
  data['skin_nodes_world_m'][i,side]+=.0074*R[:,2]
data['skin_coordinate_version']=np.asarray(2)
data['skin_coordinate_note']=np.asarray('Legacy G1 display-only +7.4mm*PCB_z correction; unchanged forces, pressures, Hall, qpos and timing; raw trajectory retained.')
scene_out=out/scene.name;shutil.copy2(scene,scene_out);data['scene_xml']=np.asarray(str(scene_out.resolve()))
np.savez_compressed(out/src.name,**data);shutil.copy2(record_path,out/record_path.name)
meta=src.with_name(stem+'.render_meta.json')
if meta.exists():shutil.copy2(meta,out/meta.name)
report=dict(original=str(src),corrected=str(out/src.name),display_only=True,simulation_rerun=False,correction_mm=7.4,original_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'coordinate_fix.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

