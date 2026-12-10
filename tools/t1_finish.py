import json,numpy as np,subprocess
from pathlib import Path
base=json.loads(Path('runs/T1_speedup/baseline_S4_summary.json').read_text())
p=Path('runs/T1_speedup/cylinder_safe/smoke_1700_cylinder_STL.json');x=json.loads(p.read_text());rows=x['rows']
def stats(k):
 a=[r[k] for r in rows];return dict(zip(('p50','p99','avg'),map(float,[np.percentile(a,50),np.percentile(a,99),np.mean(a)])))
cpu=json.loads(Path('runs/T1_speedup/cylinder_safe/independent_mesh_cpu.json').read_text())
out=dict(baseline=base,final=dict(raw=str(p),source_commit=x.get('provenance',{}).get('git_commit'),complete=x['complete'],action_pass=x['action_pass'],task_score=x['task_score'],wall_ms=stats('wall_ms'),gpu_event_span_ms=stats('event_span_ms'),CPU_checks=len(cpu['rows']),CPU_pass=sum(r['pass_equilibrium'] for r in cpu['rows']),CPU_force_max_N=max(r['force_diff_N'] for r in cpu['rows'])),decisions={'item1':'kept; contact bytes exact; legacy atomic nodal reduction not repeat bit deterministic','item2':'reverted signed-zero difference','item3_item4':'reverted after complete-rollout CUDA launch failure at1396; causality unproven; failed output retained','C3':'442173d also fails same .46mm frame; isolated and stopped','goal':'UNPASSED if P50>40ms; no hardware-limit claim'})
out['speed_goal_pass']=out['final']['wall_ms']['p50']<=40
Path('runs/T1_speedup/summary.json').write_text(json.dumps(out,indent=2))
lines=['# T1 bounded result','Mesh mode requires TACTILE_EXPERIMENTAL_MESH=1.','|Run|Wall P50/P99/mean ms|CPU|Action|','|--|--|--|--|']
for title,z in [('S4 baseline',base),('safe T1',out['final'])]:
 t=z['wall_ms'];lines.append(f"|{title}|{t['p50']:.3f}/{t['p99']:.3f}/{t['avg']:.3f}|{z['CPU_pass']}/{z['CPU_checks']}|{z['action_pass']}|")
lines+=['P50<=40ms gate: '+str(out['speed_goal_pass']),json.dumps(out['decisions'],ensure_ascii=False),'Event spans include GPU idle; not pure PCIe or summed kernel compute.','Density curves: runs/bench/density_curve.md; graph PhaseSpan currently does not supply individual Newton iteration times; aggregate values are retained without inventing per-round timing.']
Path('runs/T1_speedup/report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(out['final']),flush=True)

