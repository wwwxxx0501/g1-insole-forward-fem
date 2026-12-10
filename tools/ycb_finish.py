"""Honest L0/L1/L2 ledger: incomplete prefixes never become successful grasps."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--only',default='');a=p.parse_args()
base=R/'runs/T3_ycb';cases=['sugar','mustard','golf','mug'];summary={}
def stat(values):
 x=np.asarray(values,float);return dict(p50=float(np.median(x)),p99=float(np.quantile(x,.99)),avg=float(x.mean())) if len(x) else None
for case in cases:
 if a.only and case!=a.only:continue
 directory=base/case;entries=[]
 for path in sorted(directory.rglob('*.json')):
  if path.name in ['summary.json','independent_mesh_cpu.json']:continue
  try:v=json.loads(path.read_text())
  except Exception:continue
  if 'rows' not in v:continue
  rows=v['rows'];e=dict(path=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),complete=v.get('complete',False),action_pass=v.get('action_pass'),error=v.get('error'),accepted_steps=len(rows))
  if v.get('object_manifest'):
   e.update(source_kind=v['object_manifest'].get('source_kind'),raw_YCB_scan=v['object_manifest'].get('raw_YCB_scan'))
  e['failed_frame']=v.get('failed_frame');e['failed_wall_ms']=v.get('failed_wall_ms')
  if rows and isinstance(rows[0],dict) and 'wall_ms' in rows[0]:
   accepted=[x['wall_ms'] for x in rows];e['accepted_prefix_wall_ms']=stat(accepted)
   failed=v.get('failed_wall_ms')
   e['attempt_wall_ms_including_failure']=stat(accepted+([failed] if failed is not None else []))
   e['timing_scope']='CPU wall around mj_step only; accepted prefix is NOT completed task performance'
   if 'event_span_ms' in rows[0]:e['accepted_prefix_event_span_ms']=stat([x['event_span_ms'] for x in rows])
   elif 'gpu_event_span_ms' in rows[0]:e['accepted_prefix_event_span_ms']=stat([x['gpu_event_span_ms'] for x in rows])
   e['max_contact_force_N']=max((float(np.linalg.norm(x['wrench'][0][:3])) for x in rows if 'wrench' in x),default=0)
   e['task_score']=v.get('task_score');e['failed_depth_mm']=v.get('failed_depth_mm')
  if 'strict_nonpenetration' in v:e.update(L0_strict_nonpenetration=v['strict_nonpenetration'],min_original_table_gap_mm=v['min_original_surface_table_gap_mm'],table_scope=v['scope'])
  entries.append(e)
 cpu=[]
 for path in directory.rglob('independent_mesh_cpu.json'):
  v=json.loads(path.read_text());log=next((path.parent/x for x in ['mesh_static.json',*sorted(p.name for p in path.parent.glob('smoke_*.json'))] if (path.parent/x).exists()),None)
  raw=json.loads(log.read_text()) if log else {};audit=[]
  for row in v.get('rows',[]):
   i=row['frame'];force=float(np.linalg.norm(np.asarray(raw['rows'][i]['wrench'])[row['side'],:3])) if raw.get('rows') and i<len(raw['rows']) else None
   audit.append(dict(**row,published_force_magnitude_N=force))
  cpu.append(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),path=str(path.relative_to(R)),pass_all=v['pass_all'],checks=len(v['rows']),rows=audit,scope='same-state independent FP64 reassembly; pre-contact rows explicitly carry zero force; NOT an independent full successful trajectory'))
 result=dict(producer=dict(script=str(Path(__file__).relative_to(R)),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),case=case,status='UNPASSED' if not any(e.get('action_pass') is True and e.get('complete') for e in entries) else 'TASK_PASS_REVIEW_OTHER_GATES',entries=entries,CPU=cpu,known_notes=['No failed or timed-out prefix is counted as a successful lift/hold.', 'Native MuJoCo soft environment contact penetration is reported separately from FEM continuous min_d.', '16k originals retained when 8k reduction could not be certified; face budget remains UNPASSED.'])
 (directory/'summary.json').write_text(json.dumps(result,indent=2));summary[case]=result
if not a.only:
 # Read individual ledgers created earlier if necessary.
 for case in cases:
  f=base/case/'summary.json'
  if case not in summary and f.exists():summary[case]=json.loads(f.read_text())
 (base/'summary.json').write_text(json.dumps(summary,indent=2))
 lines=['# T3 official YCB / explicit generated fallback','', '| Case | L2 outcome | Geometry / preparation boundary |','|---|---|---|']
 notes={'sugar':'Original closed 16k scan; contact-certification boundary near initial touch; earlier oversized-grip run was non-contact, not an L1 pass.', 'mustard':'Actual selected 20.2mm pad-footprint grip width 58.85mm <=62mm; global bbox width66.62mm is NOT the grip width.', 'golf':'Raw scan free grasp stopped in both dt1/.5ms; separate R21.35mm procedural sphere comparison is not the raw scan.', 'mug':'Official scan self-intersection; Boolean repair nonmanifold after compiled import. Explicit synthetic_equivalent hollow/loop-handle fallback tested; never called raw YCB.'}
 for case in cases:lines.append(f"| {case} | {summary[case]['status']} | {notes[case]} |")
 lines+=['','All four official archives downloaded in <5min. No convex hull was used as the FEM target; visual original 0/0, separate CoACD environment parts 4/8 versus table8/4, explicit material-volume inertia and published nominal mass.','Original-surface mouth-ray and CoACD proxy diagnostics are separate. A passing CPU prefix does not imply completed contact/grasp acceptance.','Timing columns are P50/P99/full attempted-window Avg, including failed-call wall when captured. Missing failed-call timing is marked unavailable, never replaced by zero.']
 (base/'report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v['status'] for k,v in summary.items()}))

