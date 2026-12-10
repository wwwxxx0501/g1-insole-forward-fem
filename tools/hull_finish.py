import json,hashlib,numpy as np,subprocess
from pathlib import Path
root=Path('.');out=Path('runs/T1_hull');base=json.loads(Path('runs/T1_speedup/baseline_S4_summary.json').read_text())
bench={}
for n in ('knife1_cylinder','knife1_ico6','knife2_cylinder','knife2_ico6','knife3_cylinder','knife3_ico6','release_cylinder','release_ico6','sweep_cylinder','sweep_ico6'):
 p=out/n/'metrics.json'
 if p.exists():
  z=json.loads(p.read_text());bench[n]={k:z.get(k) for k in ('git_commit','rows','all_valid','old_nonpositive_to_positive','positive_exceeds_old_upper','max_lower_difference_mm')}
full={}
for name in ('cylinder','cylinder_release','cylinder_sweep'):
 folder=out/name;p=folder/'smoke_1700_cylinder_STL.json'
 if not p.exists():continue
 z=json.loads(p.read_text());rows=z['rows'];cpu=folder/'independent_mesh_cpu.json'
 c=json.loads(cpu.read_text()) if cpu.exists() else {'rows':[]}
 def stats(k):
  a=[r[k] for r in rows];return dict(zip(('p50','p99','avg'),map(float,[np.percentile(a,50),np.percentile(a,99),np.mean(a)])))
 full[name]=dict(raw=str(p),source_commit=z.get('provenance',{}).get('git_commit'),complete=z.get('complete'),action=z.get('action_pass'),steps=len(rows),wall_ms=stats('wall_ms'),gpu_event_span_ms=stats('event_span_ms'),CPU_pass=sum(v['pass_equilibrium'] for v in c['rows']),CPU_total=len(c['rows']),CPU_max_force_diff_N=max((v['force_diff_N'] for v in c['rows']),default=None),min_J=min(min(r['min_J']) for r in rows),min_d_mm=min(min(r['min_d_mm']) for r in rows),native_N=max(r['native_finger_N'] for r in rows))
old=json.loads(Path(base['raw']).read_text())['rows']
best=full.get('cylinder_sweep',full.get('cylinder_release'))
if best:
 now=json.loads(Path(best['raw']).read_text())['rows']
 if len(now)==len(old):
  f=np.asarray([r['wrench'] for r in now]);b=np.asarray([r['wrench'] for r in old]);h=np.asarray([r['Hall_uT'] for r in now]);g=np.asarray([r['Hall_uT'] for r in old])
  best['trajectory_differences']=dict(max_abs_wrench=float(abs(f-b).max()),Hall_rel_L2_pct=float(100*np.linalg.norm(h-g)/np.linalg.norm(g)))
 best['P50_target_35ms_pass']=best['wall_ms']['p50']<=35
meta=dict(baseline=base,benchmarks=bench,full_rollouts=full,decision='bounded certificate optimizations only; no hardware-limit claim; physical per-contact force/Hessian byte check retained',scope='Event spans include GPU idle and are not pure PCIe; P50/P99/mean includes whole completed window including cold first step',git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path('cpp/unified/cpp/contact/mesh_bounds.cuh'),Path('cpp/unified/cpp/contact/mesh_bvh.cuh'),Path('cpp/unified/contact_exact_feature.cu')]+list(out.glob('*/metrics.json'))})
(out/'summary.json').write_text(json.dumps(meta,indent=2))
lines=['# hull_mesh bounded result','export TACTILE_EXPERIMENTAL_MESH=1','|Full run|Wall P50/P99/mean ms|CPU|Action|','|--|--|--|--|']
for name,z in [('S4 baseline',dict(wall_ms=base['wall_ms'],CPU_pass=base['CPU_pass'],CPU_total=base['CPU_checks'],action=base['action_pass'])),*full.items()]:
 t=z['wall_ms'];lines.append(f"|{name}|{t['p50']:.3f}/{t['p99']:.3f}/{t['avg']:.3f}|{z['CPU_pass']}/{z['CPU_total']}|{z['action']}|")
lines+=['|Frozen certificate|Old/new Event mean ms|Signs/upper guard|','|--|--|--|']
for n,z in bench.items():
 a,b=z['rows'][0],z['rows'][-1];lines.append(f"|{n}|{a['gpu_event_ms']['avg']:.3f}/{b['gpu_event_ms']['avg']:.3f}|{z['old_nonpositive_to_positive']}/{z['positive_exceeds_old_upper']}|")
lines+=['No physical contact model or force/Hessian formula was changed. Numerical scatter is not repeat bit deterministic; per-sample production fields pass exact-byte comparison.','Read JSON and source.patch for exact generated-source binding; early diagnostic-only outputs without binary SHA are not final qualification evidence.']
(out/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(full),flush=True)

