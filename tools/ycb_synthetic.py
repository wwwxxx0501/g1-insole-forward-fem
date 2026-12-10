"""Bounded, provenance-explicit YCB-equivalent fixtures; never claim generated shapes are scans."""
import argparse,json,hashlib,subprocess,time
from pathlib import Path
import numpy as np,trimesh
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--reason',required=True);p.add_argument('name',choices=['004_sugar_box','006_mustard_bottle','058_golf_ball','025_mug']);a=p.parse_args()
out=ROOT/'assets/ycb'/a.name;out.mkdir(parents=True,exist_ok=True)
mass={'004_sugar_box':.514,'006_mustard_bottle':.603,'058_golf_ball':.046,'025_mug':.118}[a.name]
grasp=np.zeros(3)
if a.name=='004_sugar_box':mesh=trimesh.creation.box([89,38,175]).subdivide().subdivide().subdivide().subdivide();half=[44.5,19,87.5];clamp=14
elif a.name=='006_mustard_bottle':
 profile=np.array([[0,-95],[38,-95],[47.5,-85],[47.5,45],[44,60],[12,72],[12,95],[0,95]])
 mesh=trimesh.creation.revolve(profile,sections=64);mesh.vertices[:,1]*=58/95;mesh=mesh.subdivide();half=[47.5,29,95];clamp=18
elif a.name=='058_golf_ball':mesh=trimesh.creation.icosphere(subdivisions=4,radius=21.35);half=[21.35]*3;clamp=3
else:
 cup=trimesh.creation.revolve(np.array([[0,-41],[40,-41],[40,41],[37,41],[37,-37],[0,-37]]),sections=64)
 ring=trimesh.creation.torus(major_radius=25,minor_radius=4,major_sections=64,minor_sections=12)
 ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]));ring.apply_translation([37,0,0])
 clip=trimesh.creation.box([70,30,80]);clip.apply_translation([72,0,0])
 ring=trimesh.boolean.intersection([ring,clip],engine='manifold')
 mesh=trimesh.boolean.union([cup,ring],engine='manifold');grasp=np.array([62.,0,0]);half=[66,4,41];clamp=6
if a.name=='025_mug':
 # Match source scan overall dimensions explicitly; this is a generated equivalent,
 # NOT a repaired scan and NOT a Hausdorff-fidelity claim.
 scale=np.array([116.984,93.131,81.303])/mesh.extents
 mesh.vertices*=scale;grasp*=scale;half=(np.asarray(half)*scale).tolist()
mesh.remove_unreferenced_vertices();trimesh.repair.fix_normals(mesh,multibody=True)
if mesh.volume<0:mesh.invert()
if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:raise RuntimeError('invalid generated original surface')
if len(mesh.faces)<2000:mesh=mesh.subdivide()
original=out/'original.stl';mesh.export(original)
# Explicit inertia uses true generated material volume, not a visual convex hull.
density=mass/mesh.volume;I=mesh.moment_inertia*density*1e-6;com=mesh.center_mass*.001
meta=dict(name=a.name,source_kind='synthetic_equivalent',raw_YCB_scan=False,fallback_reason=a.reason,width_within_62mm=bool(2*half[1]<=62),grip_width_mm=float(2*half[1]),source_note='Generated simplified equivalent; cup overall bbox explicitly matches scanned source dimensions; published nominal assigned mass; NO claim of raw YCB shape fidelity.',nominal_source='https://publications.ri.cmu.edu/storage/publications/pub_files/2015/8/ycb_journal_v26.pdf',mesh_file=original.name,mesh_scale=.001,mass_kg=mass,mass_scope='published nominal assigned mass, not a new weighing',volume_mm3=float(mesh.volume),inertial_pos_m=com.tolist(),fullinertia_kg_m2=[float(I[0,0]),float(I[1,1]),float(I[2,2]),float(I[0,1]),float(I[0,2]),float(I[1,2])],grasp_center_mm=grasp.tolist(),grip_half_mm=half,initial_clamp_N=clamp,faces=len(mesh.faces),watertight=mesh.is_watertight,winding_consistent=mesh.is_winding_consistent,hausdorff_mm=0,hausdorff_scope='identity to the generated original; NO decimation and NO raw-scan equivalence claim',coacd_parts=[],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),mesh_sha256=hashlib.sha256(original.read_bytes()).hexdigest())
(out/'manifest.json').write_text(json.dumps(meta,indent=2))
# Environment collision only. FEM will use the unchanged original surface.
import coacd
t=time.monotonic()
parts=coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices),np.asarray(mesh.faces)),threshold=.08,max_convex_hull=24,preprocess_mode='off',resolution=500,mcts_nodes=10,mcts_iterations=20,mcts_max_depth=2,seed=0)
for i,(v,f) in enumerate(parts):
 path=out/f'coll_{i:02}.stl';trimesh.Trimesh(v,f,process=False).export(path);meta['coacd_parts'].append(path.name)
meta['coacd_seconds']=time.monotonic()-t
if a.name=='025_mug':
 hits=mesh.ray.intersects_location([[0,0,100]],[[0,0,-1]])[0]
 meta['mouth_probe_original_hit_z_mm']=sorted(hits[:,2].tolist(),reverse=True)
 meta['mouth_open_original']=bool(len(hits) and max(hits[:,2])<0)
 if not meta['mouth_open_original']:raise RuntimeError('cup mouth ray blocked')
meta['sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [original,*[out/x for x in meta['coacd_parts']]]}
(out/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)

