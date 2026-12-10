"""One bounded 6k decimation attempt; exact closest-point + Lipschitz continuum certificate."""
import sys,time,json,hashlib,shutil
from pathlib import Path
import numpy as np,trimesh
R=Path(__file__).resolve().parents[1];name=sys.argv[1];src=R/'assets/ycb'/('scan_'+name);dest=R/'assets/ycb'/('reduced_'+name+'_6k');dest.mkdir(exist_ok=True)
v=json.loads((src/'manifest.json').read_text());m=trimesh.load(src/v['mesh_file'],force='mesh');c=m.simplify_quadric_decimation(face_count=6000)
def cert(source,target,seconds=35):
 start=time.monotonic();stack=source.triangles.copy();bound=0.;depth=0
 while len(stack):
  if time.monotonic()-start>seconds:return dict(passed=False,reason='time cap',depth=depth)
  if len(stack)>500000:return dict(passed=False,reason='memory cap',depth=depth)
  center=stack.mean(1);distance=np.empty(len(center));tri_idx=np.empty(len(center),dtype=int)
  for i in range(0,len(center),512):
   _,d,idx=trimesh.proximity.closest_point(target,center[i:i+512]);distance[i:i+512]=d;tri_idx[i:i+512]=idx
   if time.monotonic()-start>seconds:return dict(passed=False,reason='time cap',depth=depth)
  if distance.max()>.15+1e-9:return dict(passed=False,reason='witness exceeds .15mm',distance_mm=float(distance.max()),depth=depth)
  radius=np.linalg.norm(stack-center[:,None,:],axis=2).max(1)
  # Distance to one convex target triangle is convex over the source triangle.
  vertex_bound=np.zeros(len(stack))
  for j in range(3):
   near=trimesh.triangles.closest_point(target.triangles[tri_idx],stack[:,j]);vertex_bound=np.maximum(vertex_bound,np.linalg.norm(near-stack[:,j],axis=1))
  upper=np.minimum(distance+radius,vertex_bound);safe=upper<.15-1e-9
  if safe.any():bound=max(bound,float(upper[safe].max()))
  stack=stack[~safe]
  if not len(stack):return dict(passed=True,continuum_upper_mm=bound,depth=depth)
  if depth>=9:return dict(passed=False,reason='unresolved',remaining=len(stack),depth=depth)
  a,b,z=stack[:,0],stack[:,1],stack[:,2];ab=(a+b)/2;bz=(b+z)/2;za=(z+a)/2
  stack=np.concatenate([np.stack([a,ab,za],1),np.stack([ab,b,bz],1),np.stack([za,bz,z],1),np.stack([ab,bz,za],1)]);depth+=1
rawpath=R/'assets/ycb/raw'/({'004_sugar_box':'sugar_original'}.get(name,name)+'.stl')
raw=trimesh.load(rawpath,force='mesh');raw.vertices*=1000;raw.vertices-=raw.bounds.mean(0)
if name=='004_sugar_box':raw.vertices=raw.vertices@np.array([[0,1,0],[-1,0,0],[0,0,1.]]).T
alignment=float(np.max(np.abs(raw.bounds-m.bounds)))
certificate=dict(forward=cert(raw,c),reverse=cert(c,raw)) if alignment<1e-4 else dict(alignment_error_mm=alignment)
volume_change=abs(c.volume/m.volume-1)
passed=bool(c.is_watertight and c.is_winding_consistent and 2000<=len(c.faces)<=6000 and volume_change<=.005 and alignment<1e-4 and all(certificate.get(k,{}).get('passed') for k in ['forward','reverse']))
report=dict(name=name,passed=passed,faces=len(c.faces),watertight=c.is_watertight,volume_relative_change=volume_change,raw_alignment_max_mm=alignment,certificate=certificate,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if passed:
 c.export(dest/'original.stl')
 for part in v['coacd_parts']:shutil.copy2(src/part,dest/part)
 I=c.moment_inertia*(v['mass_kg']/c.volume)*1e-6
 v.update(mesh_file='original.stl',source_kind='Hausdorff_certified_decimated_official_YCB_scan',raw_YCB_scan=False,official_scan_derived=True,faces=len(c.faces),volume_mm3=float(c.volume),inertial_pos_m=(c.center_mass*.001).tolist(),fullinertia_kg_m2=[float(I[0,0]),float(I[1,1]),float(I[2,2]),float(I[0,1]),float(I[0,2]),float(I[1,2])],hausdorff_certificate=certificate,face_budget_passed=True,reduced_and_repair_gate_passed=True,coacd_scope='explicit old original-scan environment proxy; tactile uses certified decimated surface',script_sha256=report['script_sha256'])
 v['sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in dest.glob('*.stl')}
 v['certified_raw_input_sha256']=hashlib.sha256(rawpath.read_bytes()).hexdigest()
 (dest/'manifest.json').write_text(json.dumps(v,indent=2));report['manifest']=str((dest/'manifest.json').relative_to(R))
else:report['manifest']=str((src/'manifest.json').relative_to(R));report['fallback']='original scan retained; reduction NOT certified'
out=R/'runs/T5_extension/preparation';out.mkdir(exist_ok=True);(out/(name+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

