"""Condense controlled terrain evidence; preserve failures and input errors."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(Path(__file__).resolve().parents[1]/'third_party/fonts/NotoSansCJK-Regular.ttc'))
plt.rcParams['font.family']='Noto Sans CJK JP'
import matplotlib.tri as tri
R=Path(__file__).resolve().parents[1];base=R/'runs/T2_terrain';root=base/'analytic_slope_step'
g=np.load(R/'profiles/g1/compact_Z4B.npz');X=g['nodes'];faces=g['top'];rows=[]
for name in ['slope15_audited','slope17','slope20','toe2_correct_geometry','toe5_correct_geometry','toe10_correct_geometry']:
 p=root/name;m=json.loads((p/'metrics.json').read_text());s=np.load(p/'final.npz')
 cpu=p/('independent_box_cpu.json' if m['kind']=='box' else 'independent_cpu.json')
 if not cpu.exists():
  found=list(p.glob('*cpu*.json'));cpu=found[0] if found else None
 checks=np.asarray([x['check'] for x in m['rows']]);row=dict(name=name,complete=m['complete'],steps=len(m['rows']),wall_ms=m['timing']['wall_ms'],event_span_ms=m['timing']['event_ms'],min_J=float(checks[:,:,1].min()),min_d_mm=float(checks[:,:,2].min()),max_N=float(checks[:,:,0].max()),native_N_max=max(x['native_N'] for x in m['rows']),last_window_tangent_drift_mm=m['steady_tangent_delta_mm'],independent_cpu=(json.loads(cpu.read_text()) if cpu else None),metadata_sha256=hashlib.sha256((p/'metrics.json').read_bytes()).hexdigest())
 if m['case']=='slope':
  row['static_no_slide_pass']=bool(abs(m['angle_deg'])!=15 or max(abs(x) for x in m['steady_tangent_delta_mm'])<.5)
 row['scope']=m['fixture'];rows.append(row)
 if 'face_force_N' in s:
  force=s['face_force_N'].reshape(2,len(faces),-1,3)
  area=np.linalg.norm(np.cross(X[faces[:,1]]-X[faces[:,0]],X[faces[:,2]]-X[faces[:,0]]),axis=1)/2
  points=X[None,:,:]+s['u'];t=points[:,faces];cross=np.cross(t[:,:,1]-t[:,:,0],t[:,:,2]-t[:,:,0]);deformed_area=np.linalg.norm(cross,axis=2)/2
  normal=cross/np.maximum(2*deformed_area[:,:,None],1e-30);normal*=np.where(normal[:,:,2:3]<0,-1.,1.)
  normal_load=np.maximum(0.,-np.einsum('sfi,sfi->sf',force.sum(2),normal));pressure=normal_load/deformed_area*1000
  row['pressure_definition']='normal projection of complete assembled face force / CURRENT deformed triangle area; spatially averaged for display only'
  if m['case']=='step':
   crossing=(X[faces,1].min(1)<=-70)&(X[faces,1].max(1)>=-70)
   row['edge_band_faces']=int(crossing.sum());row['edge_band_positive_pressure_faces']=[int(np.sum(pressure[j,crossing]>1e-8)) for j in (0,1)]
  delta=np.linalg.norm(s['Hall_T']-s['Hall0_T'],axis=1)*1e6
  fig,axes=plt.subplots(2,2,figsize=(10,9))
  vmax=float(pressure.max());xy=X[:,:2]
  for j in (0,1):
   nodal=np.zeros(len(X));den=np.zeros(len(X))
   for k in range(3):np.add.at(nodal,faces[:,k],normal_load[j]);np.add.at(den,faces[:,k],deformed_area[j])
   nodal=1000*nodal/np.maximum(den,1e-30)
   im=axes[0,j].tripcolor(tri.Triangulation(xy[:,0],xy[:,1],faces),nodal,shading='gouraud',cmap='inferno',vmin=0,vmax=vmax)
   center=(points[j,faces].mean(1)*normal_load[j,:,None]).sum(0)/max(normal_load[j].sum(),1e-30)
   if normal_load[j].sum()>0:axes[0,j].scatter(center[0],center[1],s=45,facecolors='white',edgecolors='black',label='压力中心');axes[0,j].legend(loc='upper right',fontsize=8)
   if m['case']=='step':axes[0,j].axhline(-70,color='cyan',linestyle='--',linewidth=.8)
   axes[0,j].set_aspect('equal');axes[0,j].set_title(('左脚' if j==0 else '右脚')+' 连续压力 (kPa)');fig.colorbar(im,ax=axes[0,j])
  # Chip positions are taken from the authoritative profile when available.
  chip=np.load(R/'profiles/g1/chips.npy')[:,:2]
  for j in (0,1):
   values=delta[j*112:(j+1)*112]
   hm=axes[1,j].scatter(chip[:,0],chip[:,1],c=values,cmap='viridis',s=28,vmin=0,vmax=float(delta.max()));axes[1,j].set_aspect('equal');axes[1,j].set_title(('左脚' if j==0 else '右脚')+' |ΔB| (μT)');axes[1,j].set_xlabel('PCB x (mm)');axes[1,j].set_ylabel('PCB y (mm)');fig.colorbar(hm,ax=axes[1,j])
  fig.suptitle(name+' — 受控压载，非整机行走');fig.tight_layout();fig.savefig(p/'pressure_hall.png',dpi=150);plt.close(fig)
uniform=[]
for n in ('uniform_plane','uniform_box'):
 m=json.loads((root/n/'metrics.json').read_text());uniform.append(dict(name=n,checks=m['frozen_contact_checks'],scope=m['scope']))
payload=dict(producer=dict(script=str(Path(__file__).relative_to(R)),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),scope='controlled two-foot translation/load tests, NOT full robot stair/ramp locomotion',rows=rows,uniform_contact=uniform,known_boundaries=['15 degree static no-slip NOT met: measured finite drift with Ft/Fn about0.266. Velocity-regularized friction is a plausible contributor, NOT an isolated proven cause; coefficient and anchors were not changed.', 'Step tangent axes and ankle rotations locked: validates local rounded-Box support, not dynamic stair climbing.', 'Earlier steps used an erroneous 100mm-thick Box (INVALID INPUT); the subsequent three correct-height runs crossed the HEEL, retained as extra controls. Only toe*_correct_geometry is the requested forefoot-overhang qualification.', 'Optional heightfield not implemented; explicit unsupported guard retained.'],timing_scope='whole mj_step CPU wall and CUDA Event elapsed span; excludes offline CPU oracle/Hall final capture; Event span not summed kernel time')
(base/'summary.json').write_text(json.dumps(payload,indent=2))
lines=['# T2 controlled terrain results','',payload['scope'],'','| Fixture | steps | Wall P50 / P99 / Avg ms | min J | min d mm | tangent drift mm |','|---|---:|---|---:|---:|---|']
for r in rows:
 t=r['wall_ms'];lines.append(f"| {r['name']} | {r['steps']} | {t['p50']:.2f} / {t['p99']:.2f} / {t['avg']:.2f} | {r['min_J']:.6g} | {r['min_d_mm']:.6g} | {r['last_window_tangent_drift_mm']} |")
lines+=['',*payload['known_boundaries'],'','Uniform-gap Box/Plane comparison counts the area quadrature slots only; all feature-constraint slots are retained and are not area samples. No weights were rescaled.','CPU witness is independent reassembly at the SAME converged GPU state, not an independent trajectory.']
foot=base/'toe_footprint.json'
if foot.exists():
 f=json.loads(foot.read_text());lines += [f"\nFootprint: {100*f['supported_area_fraction']:.4f}% reference area supported, {f['toe_overhang_mm']:.4f}mm forefoot overhang.",'Unsmoothed cross-section coverage is separately reported in edge_band_audit.json; nominal side boundary remains partially unloaded and is not painted over.']
(base/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps([{k:v for k,v in r.items() if k!='independent_cpu'} for r in rows],indent=2))

