from pathlib import Path
import json,os,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
p=root/'deliverables/phase1a_20261208'; rows={}
lines=['# FR3 P0 小步长实测','', 'RTX 3060 单指，历史 3.4 mm 小样、无摩擦、1 颗 Hall。每档从同一预载连续推进 50 步，每步读磁。双指串行列按单指均值乘二计算。','','|压头|步长 µm|牛顿均值|Krylov 均值|Wall Avg / P99 ms|GPU Avg / P99 ms|双指串行估算 ms|失败|','|---|---:|---:|---:|---:|---:|---:|---:|']
for h in ('B3','G5'):
 means=[]
 for d in (2,5,10,20):
  r=json.loads((p/f'p0_{h}_{d}.json').read_text())
  metrics={}
  for k in ('newton','krylov','gpu_ms','wall_ms','max_node_N','min_triangle_d_m','min_J'):
   v=np.array([a[k] for a in r]); metrics[k]=dict(avg=v.mean(),p50=np.median(v),p99=np.percentile(v,99),min=float(v.min()),max=float(v.max()))
  nw,ki,w,g=[metrics[k] for k in ('newton','krylov','wall_ms','gpu_ms')]
  rows[f'{h}_{d}']=dict(samples=r,summary=metrics);fails=sum(not a['ok'] for a in r)
  lines.append(f"|{h}|{d}|{nw['avg']:.2f}|{ki['avg']:.2f}|{w['avg']:.2f} / {w['p99']:.2f}|{g['avg']:.2f} / {g['p99']:.2f}|{2*w['avg']:.2f}|{fails}|"); means.append(w['avg'])
 plt.plot([2,5,10,20],means,'o-',label=h)
plt.axhline(12.5,color='gray',ls='--',label='25 ms / 2');plt.xlabel('Step size (um)');plt.ylabel('Single pad wall time (ms)');plt.legend();plt.tight_layout();plt.savefig(p/'probe_p0.png',dpi=150)
(p/'probe_p0.json').write_text(json.dumps(rows,indent=1));(p/'probe_p0.md').write_text('\n'.join(lines)+'\n')

