"""Loaded material surface displacement, not a claim of exact interface slip."""
from pathlib import Path
import sys,json,hashlib
from xml.etree import ElementTree as E
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
import mujoco as mj
b=ROOT/'deliverables/final_release/waveE_four_closure_20261209';rows=[]
for folder in ('pull_anticipatory_10_adaptive','pull_10_preload65'):
 p=b/f'results/{folder}/pull_adaptive_2700_10N_video_traj.npz';z=np.load(p);raw=json.loads(p.with_name('pull_adaptive_2700_10N.json').read_text());xml=E.parse(str(z['scene_xml'])).getroot();xml.remove(xml.find('extension'))
 for sn in list(xml.find('sensor')):xml.find('sensor').remove(sn)
 m=mj.MjModel.from_xml_string(E.tostring(xml,encoding='unicode'));d=mj.MjData(m)
 xy=z['skin_reference_xy_mm'];tri=z['skin_triangles'];X=np.c_[xy,np.full(len(xy),7.4)]
 vals=[]
 for idx in [int(np.argmin(abs(z['time_s']-.850))),len(z['step'])-1]:
  d.qpos[:]=z['qpos'][idx];mj.mj_kinematics(m,d);metrics=[]
  for side in (0,1):
   site=m.site(('left','right')[side]+'_face').id;R=d.site_xmat[site].reshape(3,3);origin=d.site_xpos[site]-.0074*R[:,2]
   zero=.001*X@R.T+origin
   du=1000*(z['skin_nodes_world_m'][idx,side].astype(float)-zero)
   weights=np.maximum(0.,-(z['skin_face_force_world_N'][idx,side]@R[:,2]))
   mean=float(np.average(du[tri].mean(1)[:,2],weights=weights))
   metrics.append(mean)
  k=int(z['step'][idx]);r=raw['rows'][k]
  vals.append(dict(step=k,time_s=float(z['time_s'][idx]),loaded_skin_vertical_mm=metrics,object_relative_vertical_mm=r['relative_mm'][2]))
 data=dict(case=folder,samples=vals,loaded_skin_vertical_change_mm=(np.asarray(vals[1]['loaded_skin_vertical_mm'])-vals[0]['loaded_skin_vertical_mm']).tolist(),body_relative_change_mm=vals[1]['object_relative_vertical_mm']-vals[0]['object_relative_vertical_mm'],qualification='Reference-material contact-load-weighted displacement; changing contact patch means this is not an exact no-slip certificate or additive slip decomposition.',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 rows.append(data)
(b/'results/pull_elastic_evidence.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));print(json.dumps(rows,ensure_ascii=False,indent=2))
