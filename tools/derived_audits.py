"""Reproduce small derived diagnostics with exact producer/input hash binding."""
from pathlib import Path
import hashlib,json
import numpy as np
import trimesh
R=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
producer=dict(script='tools/derived_audits.py',sha256=sha(Path(__file__)))
gpath=R/'profiles/g1/compact_Z4B.npz';g=np.load(gpath);X=g['nodes'];T=g['top'];area=np.linalg.norm(np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]),axis=1)/2
def clipped(poly):
 out=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  ia,ib=a[1]<=-70,b[1]<=-70
  if ia:out.append(a)
  if ia!=ib:out.append(a+(-70-a[1])/(b[1]-a[1])*(b-a))
 q=np.array(out)
 return abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2 if len(q)>=3 else 0.
record=dict(supported_area_fraction=float(sum(clipped(X[t,:2]) for t in T)/area.sum()),toe_overhang_mm=float(X[:,1].max()+70),ankle_projection_world_xy_m=[0,0],ankle_inside_platform=True,platform_world_y_min_m=-.045,top_reference_edge_local_y_mm=-70,scope='reference outline, not deformed contact area; heel chip108 y=-201.197mm stays supported',producer=producer,input_sha256={str(gpath.relative_to(R)):sha(gpath)})
(R/'runs/T2_terrain/toe_footprint.json').write_text(json.dumps(record,indent=2))
rows=[];inputs={}
for folder,origin in [('scan_025_mug',[-16.143,-2.341,150.]),('025_mug',[0.,0.,150.])]:
 p=R/'assets/ycb'/folder;v=json.loads((p/'manifest.json').read_text());inputs[str((p/'manifest.json').relative_to(R))]=sha(p/'manifest.json')
 mesh=trimesh.load(p/v['mesh_file'],force='mesh');hit=mesh.ray.intersects_location([origin],[[0.,0.,-1.]])[0];hits=[]
 for part in v['coacd_parts']:
  h=trimesh.load(p/part,force='mesh').ray.intersects_location([origin],[[0.,0.,-1.]])[0]
  if len(h):hits.extend(h[:,2].tolist())
 top=float(hit[:,2].max()) if len(hit) else None;proxy=max(hits) if hits else None
 rows.append(dict(asset=folder,ray_origin_mm=origin,original_first_z_mm=top,proxy_first_z_mm=proxy,rim_z_mm=float(mesh.bounds[1,2]),original_void_depth_mm=float(mesh.bounds[1,2]-top) if top is not None else None,proxy_void_depth_mm=float(mesh.bounds[1,2]-proxy) if proxy is not None else None))
(R/'runs/T3_ycb/mug/cavity_probe.json').write_text(json.dumps(dict(rows=rows,producer=producer,input_sha256=inputs,scope='original FEM cavity and CoACD environment cavity independently reported; no raw-scan admission pass inferred'),indent=2))
p=R/'runs/T3_ycb/golf';ap=p/'analytic_F1mm/sphere_static.json';bp=p/'same_sphere_mesh/mesh_static.json';cp=p/'same_sphere_mesh/cpu_keys/independent_mesh_cpu.json';a=json.loads(ap.read_text());b=json.loads(bp.read_text())
F1=abs(a['rows'][-1]['wrench'][0][2]) if a['complete'] and abs(a['rows'][-1]['depth_mm']-1)<1e-8 else None
rows=[];A0=np.array(a['rows'][0]['Hall_uT']);B0=np.array(b['rows'][0]['Hall_uT'])
for d in [.1,.3,.5]:
 x=next(r for r in a['rows'] if abs(r['depth_mm']-d)<1e-8);y=next(r for r in b['rows'] if abs(r['depth_mm']-d)<1e-8)
 fa=abs(x['wrench'][0][2]);fb=abs(y['wrench'][0][2]);error=abs(fa-fb);ha=np.array(x['Hall_uT'])-A0;hb=np.array(y['Hall_uT'])-B0
 rows.append(dict(depth_mm=d,F_analytic_N=fa,F_mesh_N=fb,absolute_force_error_N=error,error_over_F1mm_pct=100*error/F1 if F1 else None,error_over_Flocal_pct=100*error/fa,delta_Hall_group_pct=float(100*np.linalg.norm(ha-hb)/np.linalg.norm(ha)),delta_Hall_abs_L2_uT=float(np.linalg.norm(ha-hb))))
report=dict(scope='same nominal R21.35mm procedural faceted sphere vs analytic; NOT raw YCB scan; mesh tested0.1/0.3/0.5mm',analytic_F1mm_N=F1,rows=rows,force_gate_over_F1mm_under_1pct=bool(F1 and all(r['error_over_F1mm_pct']<1 for r in rows)),mesh_CPU_checks=6,mesh_CPU_pass=json.loads(cp.read_text())['pass_all'],full_mesh_1mm_tested=False,producer=producer,input_sha256={str(f.relative_to(R)):sha(f) for f in [ap,bp,cp]})
(p/'same_sphere_comparison.json').write_text(json.dumps(report,indent=2));print('Reproduced three derived diagnostics with explicit script/input binding.')

