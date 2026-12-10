"""Report observed records, including incomplete runs; never infer an acceptance pass."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];F=ROOT/'deliverables/final_release'
def stats(x):
 if not x:return None
 a=np.array(x,float);return dict(avg_ms=float(a.mean()),p50_ms=float(np.percentile(a,50)),p99_ms=float(np.percentile(a,99)),fps=1000/float(a.mean()))
def summarize(folder):
 out=[]
 for p in sorted(folder.rglob('*.json')):
  if p.name in ('metrics.json','queue.json','sass.json'):continue
  try:d=json.loads(p.read_text())
  except Exception:continue
  if not isinstance(d,dict) or not isinstance(d.get('rows'),list):continue
  rows=d['rows'];valid=[r for r in rows if 'wall_ms' in r]
  if not valid:continue
  def vals(*keys):
   result=[]
   for row in valid:
    for k in keys:
     if k in row:result.extend(np.asarray(row[k]).ravel().tolist());break
   return result
  diag=np.array([r.get('diagnostics',[]) for r in valid],dtype=float)
  checks=np.array([r.get('check',[]) for r in valid],dtype=float)
  js=vals('min_J','J');ds=vals('min_d_mm','gap_mm');rs=vals('max_N','nodes_N')
  if diag.size:rs=diag[:,:,9].ravel().tolist();js=diag[:,:,10].ravel().tolist();ds=diag[:,:,11].ravel().tolist()
  if checks.size:rs=checks[:,:,0].ravel().tolist();js=checks[:,:,1].ravel().tolist();ds=checks[:,:,2].ravel().tolist()
  exits=[]
  for row in valid:
   if 'primary_exit_info' in row:
    a=np.asarray(row['primary_exit_info']);exits.append(bool((a[:,0]!=0).any()))
  cpu=[c for row in valid for c in row.get('independent_cpu',[])]
  row=dict(file=str(p.relative_to(F)),complete=d.get('complete',False),measured_steps=len(valid),requested_steps=d.get('requested',d.get('steps',d.get('steps_requested',81))),wall=stats([r['wall_ms'] for r in valid]),
    gpu_event_span=stats(vals('event_span_ms','event_ms')),min_J=min(js) if js else None,min_d_mm=min(ds) if ds else None,max_node_N=max(rs) if rs else None,
    native_max_N=max(vals('native_N','native_ground_N','native_finger_N','native_Fz_N'),default=None),
    graph_exit_frames=sum(exits) if exits else None,cpu_witnesses=len(cpu),cpu_pass=sum(c.get('online_pass',c.get('cpu_pass',False)) for c in cpu),error=d.get('error'))
  strict=p.with_suffix('.strict.json')
  if strict.exists():
   sr=json.loads(strict.read_text());row['strict_checked']=len(sr);row['strict_valid']=sum(v.get('reference_valid',False) for v in sr)
   for k in ('force_pct','moment_pct','hall_pct'):
    v=[s[k] for s in sr if s.get(k) is not None];row['strict_max_'+k]=max(v) if v else None
   row['strict_all_drift_below_0p2pct']=all(v.get('reference_valid',False) and all(v.get(k) is None or v[k]<.2 for k in ('force_pct','moment_pct','hall_pct')) for v in sr)
  row['speed_goal_met']=row['wall']['avg_ms']<=(33.3 if 'slow' in p.name or 'braking' in p.name or 'mode3' in p.name else 25.)
  out.append(row)
 return out
if __name__=='__main__':
 stage=sys.argv[1];out=F/stage;out.mkdir(exist_ok=True,parents=True);rows=summarize(out)
 (out/'metrics.json').write_text(json.dumps(dict(status='OBSERVED_NOT_INFERRED',runs=rows),indent=2))
 lines=['# '+stage,'','冻结配置不等于验收全绿；未完成、恢复与未复核项按原始记录保留。','','| 场景 | 完成/实测步 | Wall Avg/P50/P99 ms | FPS | 出图帧 | min J / min d mm | CPU通过/检查 |','|---|---|---|---|---|---|---|']
 for r in rows:
  t=r['wall'];lines.append(f"| {r['file']} | {r['complete']} / {r['measured_steps']} | {t['avg_ms']:.3f} / {t['p50_ms']:.3f} / {t['p99_ms']:.3f} | {t['fps']:.2f} | {r['graph_exit_frames']} | {r['min_J']} / {r['min_d_mm']} | {r['cpu_pass']}/{r['cpu_witnesses']} |")
 (out/'report.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines),flush=True)
