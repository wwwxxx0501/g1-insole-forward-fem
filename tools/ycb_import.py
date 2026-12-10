"""Original YCB surfaces, bounded topology repair and conservative Hausdorff certification."""
import argparse,time,json,hashlib
from pathlib import Path
import numpy as np,trimesh
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--skip-decompose',action='store_true');a=p.parse_args()
out=R/'assets/ycb'/('scan_'+a.name);out.mkdir(parents=True,exist_ok=True)
rawpath=R/'assets/ycb/raw'/({'004_sugar_box':'sugar_original'}.get(a.name,a.name)+'.stl')
raw=trimesh.load(rawpath,force='mesh');raw.vertices*=1000
m=raw.copy();m.update_faces(m.unique_faces());m.update_faces(m.nondegenerate_faces());m.remove_unreferenced_vertices()
repair_diam=[]
for k in range(8):
 counts=np.bincount(m.edges_unique_inverse);bad=np.flatnonzero(counts>2)
 if not len(bad):break
 remove=[]
 for edge in bad:
  ids=np.flatnonzero((m.faces_unique_edges==edge).any(1));small=ids[np.argmin(m.area_faces[ids])];remove.append(small)
  repair_diam.append(float(np.linalg.norm(np.ptp(m.triangles[small],axis=0))))
 keep=np.ones(len(m.faces),bool);keep[remove]=False;m.update_faces(keep);m.remove_unreferenced_vertices()
trimesh.repair.fill_holes(m);trimesh.repair.fix_normals(m,multibody=True)
if not m.is_watertight or not m.is_winding_consistent:raise RuntimeError('repair did not produce oriented watertight material')
if m.volume<0:m.invert()
center=m.bounds.mean(0);m.apply_translation(-center)
if a.name=='004_sugar_box':
 A=np.array([[0,1,0],[-1,0,0],[0,0,1.]])
 m.vertices=m.vertices@A.T
else:A=np.eye(3)
original=m.copy();original.export(out/'repaired_original.stl')
# A positive upper certificate is sufficient: distance to ANY tested target triangle
# bounds true distance from above. Lipschitz + subtriangle covering radius certifies continuum.
def upper_hausdorff(source,target,limit=.15,seconds=55):
 tree=cKDTree(target.triangles_center);stack=source.triangles.copy();depth=0;maxbound=0.;started=time.monotonic()
 while len(stack):
  if len(stack)>1500000:return dict(passed=False,reason='bounded certificate memory cap',depth=depth)
  if time.monotonic()-started>seconds:return dict(passed=False,reason='certificate time cap',depth=depth)
  centers=stack.mean(1);_,ix=tree.query(centers,k=min(8,len(target.faces)))
  if ix.ndim==1:ix=ix[:,None]
  dist=np.full(len(stack),np.inf)
  for j in range(ix.shape[1]):
   near=trimesh.triangles.closest_point(target.triangles[ix[:,j]],centers)
   dist=np.minimum(dist,np.linalg.norm(near-centers,axis=1))
  radius=np.linalg.norm(stack-centers[:,None,:],axis=2).max(1)
  safe=dist+radius<=limit-1e-9
  if safe.any():maxbound=max(maxbound,float((dist+radius)[safe].max()))
  stack=stack[~safe]
  if not len(stack):return dict(passed=True,continuum_upper_mm=maxbound,depth=depth)
  if depth>=7:return dict(passed=False,reason='unresolved certificate',depth=depth,remaining=len(stack))
  ab=(stack[:,0]+stack[:,1])/2;bc=(stack[:,1]+stack[:,2])/2;ca=(stack[:,2]+stack[:,0])/2
  stack=np.concatenate([np.stack([stack[:,0],ab,ca],1),np.stack([ab,stack[:,1],bc],1),np.stack([ca,bc,stack[:,2]],1),np.stack([ab,bc,ca],1)])
  depth+=1
candidate=m.simplify_quadric_decimation(face_count=8000)
certificate=dict(forward=upper_hausdorff(m,candidate),reverse=upper_hausdorff(candidate,m))
reduced=bool(candidate.is_watertight and candidate.is_winding_consistent and all(c['passed'] for c in certificate.values()) and max(repair_diam,default=0)<.15)
if reduced:m=candidate
m.export(out/'original.stl')
mass={'004_sugar_box':.514,'006_mustard_bottle':.603,'058_golf_ball':.046,'025_mug':.118}[a.name]
grasp=np.zeros(3);half=m.extents/2
if a.name=='025_mug':
 grasp=(np.array([45.,15.,40.])-center)@A.T
 # The pinch is on the handle outer bar, not the 80mm cup body.
 local=m.vertices[(abs(m.vertices[:,0]-grasp[0])<4)&(abs(m.vertices[:,2]-grasp[2])<8)]
 if len(local)<5:raise RuntimeError('handle section not found')
 grasp[1]=(local[:,1].min()+local[:,1].max())/2
 half[1]=(local[:,1].max()-local[:,1].min())/2
# Conservative pad-footprint width, not an unrelated global bbox.
patch=m.vertices[(abs(m.vertices[:,0]-grasp[0])<=10.1)&(abs(m.vertices[:,2]-grasp[2])<=10.1)]
if not len(patch):raise RuntimeError('empty grip patch')
lo,hi=patch[:,1].min(),patch[:,1].max();grasp[1]=(lo+hi)/2;half[1]=(hi-lo)/2
clamp={'004_sugar_box':14,'006_mustard_bottle':18,'058_golf_ball':3,'025_mug':6}[a.name]
I=original.moment_inertia*(mass/original.volume)*1e-6
meta=dict(name=a.name,source_kind='official_YCB_google_16k',raw_YCB_scan=True,source_url=f'https://ycb-benchmarks.s3.amazonaws.com/data/google/{a.name}_google_16k.tgz',mesh_file='original.stl',mesh_scale=.001,mass_kg=mass,mass_scope='published nominal YCB assigned mass, not a new weighing',nominal_source='https://publications.ri.cmu.edu/storage/publications/pub_files/2015/8/ycb_journal_v26.pdf',volume_mm3=float(original.volume),inertial_pos_m=(original.center_mass*.001).tolist(),fullinertia_kg_m2=[float(I[0,0]),float(I[1,1]),float(I[2,2]),float(I[0,1]),float(I[0,2]),float(I[1,2])],grasp_center_mm=grasp.tolist(),grip_half_mm=half.tolist(),global_bbox_extent_mm=m.extents.tolist(),grip_width_scope='original vertex bounds in selected 20.2mm pad x/z footprint',grip_width_mm=float(2*half[1]),width_within_62mm=bool(2*half[1]<=62),initial_clamp_N=clamp,faces=len(m.faces),watertight=bool(m.is_watertight),repair_removed_patch_diameter_mm=repair_diam,hausdorff_certificate=certificate,reduced_and_repair_gate_passed=reduced,face_budget_passed=bool(2000<=len(m.faces)<=8000),coacd_parts=[],preparation_note='If reduction certificate fails, original repaired surface retained; face-budget gate honestly UNPASSED',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(rawpath.read_bytes()).hexdigest())
(out/'manifest.json').write_text(json.dumps(meta,indent=2))
if not meta['width_within_62mm']:print(json.dumps(meta));raise SystemExit(0)
if not a.skip_decompose:
 import coacd
 parts=coacd.run_coacd(coacd.Mesh(np.asarray(m.vertices),np.asarray(m.faces)),threshold=.08,max_convex_hull=24,preprocess_mode='off',resolution=500,mcts_nodes=10,mcts_iterations=20,mcts_max_depth=2,seed=0)
 for j,(v,f) in enumerate(parts):
  file=out/f'coll_{j:02}.stl';trimesh.Trimesh(v,f,process=False).export(file);meta['coacd_parts'].append(file.name)
if a.name=='025_mug':
 # The ray is aimed at the actual cup interior, away from the handle.
 origin=(np.array([-25.,15.,130.])-center)@A.T
 hit=m.ray.intersects_location([origin],[[0,0,-1]])[0]
 meta['mouth_probe_original_hit_z_mm']=sorted(hit[:,2].tolist(),reverse=True)
 meta['mouth_open_original']=bool(len(hit) and hit[:,2].max()<20)
meta['sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in out.glob('*.stl')}
(out/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)

