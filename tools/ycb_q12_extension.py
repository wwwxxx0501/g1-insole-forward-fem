"""Serial five-minute-per-object trials; every incomplete prefix remains a failure."""
from pathlib import Path
import os,sys,time,json,subprocess,hashlib,datetime
from zoneinfo import ZoneInfo
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'apps'))
from dispatch import run
P=sys.executable;O=R/'runs/T5_extension/YCB';O.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def call(cmd,dest,sec=60,family='fr3'):
 remaining=deadline-time.time()
 if remaining<3:return dict(returncode=124,skipped='case deadline')
 return run(cmd,family,dest,seconds=max(1,int(min(sec,remaining-1))),extra={'TACTILE_CAPTURE_SKIN':'1'})
def stats(v):
 return dict(zip(['p50','p99','avg'],map(float,[np.median(v),np.quantile(v,.99),np.mean(v)]))) if len(v) else None
def test(manifest,folder,l2=True):
 v=read(R/manifest);base=(R/manifest).parent;folder.mkdir(parents=True,exist_ok=True);jobs=[]
 jobs.append(call(['apps/ycb_table_probe.py','--manifest',manifest,'--output',folder/'L0'],folder/'L0',10))
 mesh=base/v['mesh_file'];L1=folder/'L1'
 cmd=['apps/verify_mesh_target.py','mesh','--stl',mesh,'--fixture','box','--target-half-mm',*map(str,v['grip_half_mm']),'--grasp-offset-mm',*map(str,v['grasp_center_mm']),'--depths-mm','.1','.3','.5','--subdiv','12','--graph','1','--precision','clean64','--tolerance','1e-6','--output',L1]
 jobs.append(call(cmd,L1,45))
 raw=read(L1/'mesh_static.json')
 if raw.get('rows'):jobs.append(call(['apps/verification/mesh_fem_cpu.py','--input',L1,'--name','mesh_static','--tolerance','1e-6'],L1,25))
 if l2 and deadline-time.time()>30:
  L2=folder/'L2';jobs.append(call(['apps/fr3_grasp.py','smoke','1700','--object-manifest',manifest,'--mesh-subdiv','12','--clean64','--tag','q12','--output',L2],L2,min(185,deadline-time.time()-15)))
  raw2=read(L2/'smoke_1700_q12.json')
  if raw2.get('complete') and deadline-time.time()>10:jobs.append(call(['apps/verification/mesh_fem_cpu.py','--input',L2,'--name','smoke_1700_q12','--tolerance','.001'],L2,25))
 else:raw2={}
 cpu=read(folder/'L2/independent_mesh_cpu.json');L0=read(folder/'L0/metrics.json')
 rows=raw2.get('rows',[]);times=[r['wall_ms'] for r in rows];failed=raw2.get('failed_wall_ms')
 item=dict(manifest=manifest,source_kind=v.get('source_kind'),faces=v.get('faces'),jobs=jobs,L0_complete=L0.get('complete'),L0_strict_nonpenetration=L0.get('strict_nonpenetration'),L0_min_gap_mm=L0.get('min_original_surface_table_gap_mm'),L1_complete=raw.get('complete',False),L1_CPU=read(L1/'independent_mesh_cpu.json').get('pass_all',False),L2_complete=raw2.get('complete',False),L2_action_pass=raw2.get('action_pass',False),L2_error=raw2.get('error'),L2_failed_frame=raw2.get('failed_frame'),accepted_steps=len(rows),CPU_pass=cpu.get('pass_all',False),CPU_checks=len(cpu.get('rows',[])),task_score=raw2.get('task_score'),accepted_prefix_wall_ms=stats(times),attempt_wall_ms=stats(times+([failed] if failed else [])),scope='complete/action/physics/CPU independent gates; an incomplete prefix is not a successful grasp; tangent slip decomposition remains separately audited')
 (folder/'summary.json').write_text(json.dumps(item,indent=2));print(json.dumps(item),flush=True)
 return item
# Uniform sphere is a procedural control, explicitly not the official scan.
sphere=R/'assets/ycb/same_sphere_R21p35'
if not (sphere/'manifest.json').exists():
 import trimesh,shutil
 sphere.mkdir(exist_ok=True);m=trimesh.load(R/'tests/assets/stl/ico4.stl',force='mesh');m.vertices*=4.27;m.export(sphere/'original.stl');shutil.copy2(sphere/'original.stl',sphere/'coll_00.stl');mass=.046;I=m.moment_inertia*(mass/m.volume)*1e-6
 v=dict(name='same_sphere_R21p35',source_kind='procedural_icosphere_not_YCB_scan',raw_YCB_scan=False,mesh_file='original.stl',mesh_scale=.001,mass_kg=mass,faces=len(m.faces),grasp_center_mm=[0,0,0],grip_half_mm=[21.35]*3,width_within_62mm=True,grip_width_mm=42.7,initial_clamp_N=3,coacd_parts=['coll_00.stl'],volume_mm3=float(m.volume),inertial_pos_m=(m.center_mass*.001).tolist(),fullinertia_kg_m2=[float(I[0,0]),float(I[1,1]),float(I[2,2]),float(I[0,1]),float(I[0,2]),float(I[1,2])],environment_scope='one exact convex source part; FEM original triangles unchanged')
 (sphere/'manifest.json').write_text(json.dumps(v,indent=2))
allrows=[]
for name in ['058_golf_ball','004_sugar_box','006_mustard_bottle','025_mug']:
 now=datetime.datetime.now(ZoneInfo('Asia/Shanghai'))
 if now.hour>=8 or now.strftime('%H:%M')>='07:45':break
 deadline=min(time.time()+300,now.replace(hour=7,minute=45,second=0,microsecond=0).timestamp())
 if name=='025_mug':manifest='assets/ycb/025_mug/manifest.json'
 else:
  prep=read(R/'runs/T5_extension/preparation'/((name)+'.json'));manifest=prep.get('manifest','assets/ycb/scan_'+name+'/manifest.json')
 folder=O/name
 if name=='058_golf_ball':
  # The procedural control gets its own run, never substituted for the scan.
  allrows.append(test('assets/ycb/same_sphere_R21p35/manifest.json',folder/'same_sphere_control',l2=False))
 item=test(manifest,folder)
 allrows.append(item)
 (O/'summary.json').write_text(json.dumps(dict(rows=allrows,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 if item['L2_complete'] and item['L2_action_pass'] and item['CPU_pass'] and deadline-time.time()>25:
  call(['apps/render_videos.py','--input',folder/'L2','--output',folder/'videos','--only','smoke_1700_q12'],folder/'videos',40)
 # Commit only this newly prepared asset (if any) plus concise evidence index.
 subprocess.run(['git','add','tools/ycb_quick_reduce.py','tools/ycb_q12_extension.py'],cwd=R,check=True)
 for asset in [R/manifest,sphere/'manifest.json']:
  subprocess.run(['git','add',str(asset.parent.relative_to(R))],cwd=R,check=True)
 p=R/'docs/overnight_progress_20261210.md';p.open('a').write('\nDelayed extension '+name+': '+json.dumps({k:item[k] for k in ['manifest','L1_complete','L2_complete','L2_action_pass','CPU_pass','L2_error']})+'\n')
 subprocess.run(['git','add','docs/overnight_progress_20261210.md'],cwd=R,check=True)
 subprocess.run(['git','commit','-m','Record bounded subdiv12 original-YCB contact and free-grasp trial '+name],cwd=R,check=True)

