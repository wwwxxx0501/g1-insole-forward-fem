import json
from pathlib import Path
p=Path('runs/bench/density_curve.md')
lines=['# Frozen-pose Mesh certificate density probe','Source: f5ef73a; 3 repeats; not FEM end-to-end.','|Triangles|Old Event mean ms|Seeded Event P50/P99/mean ms|Triangles tested seeded|','|--:|--:|--|--:|']
for n in (3,4,5,6):
 x=json.loads(Path(f'runs/bench/density/ico{n}/metrics.json').read_text());a,b=x['rows'];t=b['gpu_event_ms']
 lines.append(f"|{x['mesh_triangles']}|{a['gpu_event_ms']['avg']:.3f}|{t['p50']:.3f}/{t['p99']:.3f}/{t['avg']:.3f}|{b['triangles_tested']}|")
p.write_text('\n'.join(lines)+'\n')
x=json.loads(Path('runs/bench/cylinder_phase/mesh_static.json').read_text())
Path('runs/bench/cylinder_phase/phase_scope.json').write_text(json.dumps({'scope':'PhaseSpan per saved step/Newton aggregate; exact per-iteration phase trace only if backend supplied. No synthetic division treated as measured Newton trace.','keys':list(x),'first_row':x['rows'][0] if x['rows'] else None},indent=2))
Path('runs/T1_speedup/item2_decision.json').write_text(json.dumps({'status':'REVERTED','reason':'official Mesh zero return changes friction signed zero; numerical magnitude zero but bit gate fails','ctest':'11/11','evidence':'runs/T1_speedup/item2/metrics.json'},indent=2))

