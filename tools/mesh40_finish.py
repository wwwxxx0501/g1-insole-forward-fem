import json,hashlib,subprocess,numpy as np
from pathlib import Path
out=Path('runs/T1_40fps');rows=[]
for mode in ('production','clean64'):
 folder=out/mode;p=folder/'smoke_1700_cylinder_STL.json';x=json.loads(p.read_text());r=x['rows'];cpu=json.loads((folder/'independent_mesh_cpu.json').read_text())
 def stats(k):
  a=[v[k] for v in r];return dict(zip(('p50','p99','avg'),map(float,[np.percentile(a,50),np.percentile(a,99),np.mean(a)])))
 rows.append(dict(mode=mode,source=x['provenance']['git_commit'],raw=str(p),fp32=x['solver_options']['fp32'],cached_lu=x['solver_options']['cached_lu'],stop_N=x['solver_options']['max_N'],complete=x['complete'],action=x['action_pass'],wall_ms=stats('wall_ms'),gpu_event_span_ms=stats('event_span_ms'),CPU_pass=sum(v['pass_equilibrium'] for v in cpu['rows']),CPU_total=len(cpu['rows']),CPU_force_max_N=max(v['force_diff_N'] for v in cpu['rows']),CPU_max_residual_N=max(v['max_N'] for v in cpu['rows']),primary_exit_frames=sum(any(any(a) for a in v['primary_exit_info']) for v in r),min_J=min(min(v['min_J']) for v in r),min_d_mm=min(min(v['min_d_mm']) for v in r),native_N=max(v['native_finger_N'] for v in r)))
bounds={}
for n in ('bounds_final_cylinder','bounds_final_ico'):
 p=out/n/'metrics.json';x=json.loads(p.read_text());assert x['all_valid'] and not x['old_nonpositive_to_positive'] and not x['positive_exceeds_old_upper'];bounds[n]=x
report=dict(rows=rows,bounds=bounds,CPU_gate='FP64 residual <=unchanged online1e-3N AND published force difference<1e-9N; not claiming residual1e-9N',timing='Event is end-to-end stream span; report both wall and Event P50/P99/full mean. No rendering in measured steps.',speed_goal_pass=all(v['wall_ms']['avg']<=25 for v in rows),recommendation='Both settings qualified physically; clean64 was faster on this Mesh cylinder. No extrapolation to arbitrary STL; no hardware-limit claim.',sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__)]+[out/m/'smoke_1700_cylinder_STL.json' for m in ('production','clean64')]})
(out/'summary.json').write_text(json.dumps(report,indent=2))
lines=['# 20-minute Mesh supplement','export TACTILE_EXPERIMENTAL_MESH=1','|Mode|fp32/cache|Wall P50/P99/mean ms|CPU|Action|Graph exits|','|--|--|--|--|--|--|']
for v in rows:
 t=v['wall_ms'];lines.append(f"|{v['mode']}|{v['fp32']}/{v['cached_lu']}|{t['p50']:.3f}/{t['p99']:.3f}/{t['avg']:.3f}|{v['CPU_pass']}/{v['CPU_total']}|{v['action']}|{v['primary_exit_frames']}|")
lines+=['Full-window mean<=25ms goal: '+str(report['speed_goal_pass']),report['CPU_gate'],report['recommendation'],'Same build, unchanged dh=.005mm and maxN=.001N; both1700-step windows include first/cold frame.','Cache prebuild is explicitly timed separately in frozen microprobes and included normally in full mj_step.']
(out/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(rows),flush=True)

