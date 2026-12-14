"""Bounded, reproducible basic original-STL conformance; keeps every failure."""
import argparse,json,subprocess,sys,time,hashlib,shutil,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main(a):
 cfg=json.loads((ROOT/a.cases).read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if (out/'summary.json').exists():raise FileExistsError('Choose a fresh --output directory to preserve prior results')
 rows=[];jobs=[];stamp=time.perf_counter()
 def call(args,dest,budget=480):
  dest.parent.mkdir(parents=True,exist_ok=True)
  with dest.open('w') as f:
   try:return subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=budget).returncode
   except subprocess.TimeoutExpired:return 124
 def save():
  data=dict(schema=cfg['schema'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
   commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip(),
   dh_mm=.005,max_N=1e-6,fp32=0,subdiv=7,rows=rows,jobs=jobs,wall_s=time.perf_counter()-stamp,
   task_success='NOT ASSESSED: prescribed contact suite',all_required_pass=bool(len(rows)==len(cfg['cases']) and all(r['required_pass'] for r in rows)))
  (out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False))
  lines=['# Basic original-STL conformance','', 'Same build; dh=0.005 mm, FP64 material/contact, max_N=1e-6, subdiv=7.',
   'Timings are complete timed mj_step spans including synchronization; cold first step retained. Diagnostic recording is outside this span.',
   'No free-grasp success is inferred from prescribed contact.','',
   '|Case|Triangles|Completed|Physics|CPU max force difference N|Overflow|Wall P50 / P99 / mean ms|Analytic normalized max %|Required|',
   '|---|---:|---|---|---:|---:|---|---:|---|']
  for r in rows:
   t=r.get('timing',{});ts=' / '.join(f'{t[k]:.3f}' for k in ('p50','p99','avg')) if t else '—'
   lines.append(f"|{r['id']}|{r['triangles']}|{r['complete']}|{r['physical_pass']}|{r.get('cpu_force_diff_max_N','—')}|{r.get('overflow','—')}|{ts}|{r.get('analytic_normalized_max_pct','—')}|{r['required_pass']}|")
  lines+=['','Curved analytic error is measured, not a guarantee for other shapes. Local denominators are also in the raw JSON.','C4 CPU reassembly is not required by this suite and is marked NOT RUN; original geometry/CCD unit tests remain separate.']
  (out/'summary.md').write_text('\n'.join(lines)+'\n')
 for case in cfg['cases']:
  if a.only and case['id'] not in a.only:continue
  dest=out/case['id'];dest.mkdir(exist_ok=True)
  asset=ROOT/case['asset']
  if case.get('from'):shutil.copy2(ROOT/cfg['cases'][0]['asset'],asset)
  common=['--fixture',case['shape'],'--depths-mm',.1,.3,.5,1.,'--tolerance',1e-6,'--subdiv',7,'--graph',0 if os.getenv('TACTILE_MESH_PURE_IPC')=='1' else 1,'--precision','clean64']
  if case.get('example'):
   args=['examples/fr3_my_stl.py','--stl',asset,'--depths-mm',.1,.3,.5,1.,'--output',dest]
  else:args=['apps/verify_mesh_target.py','mesh','--stl',asset,'--sharp-box','--output',dest,*common]
  rc=call(args,dest/'run.log');jobs.append(dict(case=case['id'],command=list(map(str,args)),rc=rc))
  file=dest/'mesh_static.json';rec=json.loads(file.read_text()) if file.exists() else {}
  data=rec.get('rows',[]);trace=np.asarray([r['trace'] for r in data])
  cpu={};cpurc=None
  if case['cpu'] and data:
   cpurc=call(['apps/verification/mesh_fem_cpu.py','--input',dest,'--name','mesh_static','--tolerance',1e-6],dest/'cpu.log',600)
   cf=dest/'independent_mesh_cpu.json'
   if cf.exists():cpu=json.loads(cf.read_text())
  physics=bool(len(data) and (trace[:,:,9]<=1e-6).all() and (trace[:,:,10:12]>0).all() and all(r['native_finger_contacts']==0 and r.get('overflow',-1)==0 for r in data))
  row=dict(id=case['id'],triangles=case['triangles'],complete=bool(rec.get('complete')),physical_pass=physics,overflow=sum(r.get('overflow',0) for r in data),
   min_d_mm=float(trace[:,:,11].min()) if len(data) else None,min_J=float(trace[:,:,10].min()) if len(data) else None,
   native_N=0 if physics else None,pair_count_max_per_sample=max((r.get('pair_count_max_per_sample',0) for r in data),default=0),
   timing=rec.get('wall_ms',{}),GPU_event_span_ms=rec.get('gpu_event_span_ms',{}),CPU_status='PASS' if cpu.get('pass_all') else 'UNPASSED' if case['cpu'] else 'NOT REQUIRED / NOT RUN',
   cpu_force_diff_max_N=max((r['force_diff_N'] for r in cpu.get('rows',[])),default=None),error=rec.get('error'),rc=rc,cpu_rc=cpurc)
  if data:
   ref=out/('analytic_'+case['shape'])
   ref_file=ref/(case['shape']+'_static.json' if case['shape']!='box' else 'box_static.json')
   if not ref_file.exists():
    args=['apps/verify_mesh_target.py',case['shape'],'--sharp-box','--output',ref,*common]
    arc=call(args,ref/'run.log');jobs.append(dict(case='analytic_'+case['shape'],command=list(map(str,args)),rc=arc))
   if ref_file.exists():
    ar=json.loads(ref_file.read_text())
    if ar.get('complete') and len(ar['rows'])>=len(data):
     # Wrenches are pad-local; reaction normal is their z component.
     F=np.abs(np.asarray([r['wrench'] for r in data])[:,:,2])
     Rfull=np.abs(np.asarray([r['wrench'] for r in ar['rows']])[:,:,2])
     denom=Rfull[-1];R=Rfull[:len(F)];delta=np.abs(F-R)
     full=100*delta/np.maximum(denom,1e-30);local=100*delta/np.maximum(R,1e-30)
     window=np.array([r['depth_mm']>=.1-1e-10 and r['depth_mm']<=1.+1e-10 for r in data])
     row.update(analytic_normalized_max_pct=float(full[window].max()) if window.any() else None,force_monotonic=bool((np.diff(F,axis=0)>=-1e-6).all()),
      force_error_curve=[dict(depth_mm=r['depth_mm'],abs_delta_N=delta[i].tolist(),pct_F_1mm=full[i].tolist(),pct_F_local=local[i].tolist()) for i,r in enumerate(data)])
  row['analytic_accuracy_pass']=bool(row.get('analytic_normalized_max_pct') is not None and row['analytic_normalized_max_pct']<1.)
  row['required_pass']=bool(row['analytic_accuracy_pass'] and rc==0 and row['complete'] and physics and (cpu.get('pass_all') if case['cpu'] else True) and (row.get('force_monotonic',False) if case['id']=='C2' else True))
  rows.append(row);save();print(case['id'],row['required_pass'],row.get('error'),flush=True)
 save()
 return 0 if all(r['required_pass'] for r in rows) and len(rows)==len([c for c in cfg['cases'] if not a.only or c['id'] in a.only]) else 2
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cases',default='tests/stl_cases.json');p.add_argument('--output',type=Path,default=ROOT/'runs/conformance');p.add_argument('--only',nargs='+');sys.exit(main(p.parse_args()))

