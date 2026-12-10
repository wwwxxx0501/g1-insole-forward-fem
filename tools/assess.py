"""Same-session acceptance. All timed rows remain in raw JSON including failures."""
import json,os,sys
from pathlib import Path
import numpy as np
from hist_verify import verify
dst=Path(sys.argv[1]).resolve(); wave=Path(os.environ['WAVE']); hist=Path(os.environ['HISTDIR']);combo=Path(os.environ['COMBO'])
read=lambda p:json.loads(p.read_text())
def stats(rows):
 return {k:dict(avg=float(np.mean([r[k] for r in rows])),p99=float(np.percentile([r[k] for r in rows],99))) for k in ['wall_ms','gpu_ms']}
def metric(s,ref,zeros):
 x=np.array(s['hall']);y=np.array(ref['hall']);return np.array([100*abs(s['force'][2]/ref['force'][2]-1),100*np.linalg.norm(x-y)/np.linalg.norm(y),100*np.linalg.norm((x-zeros['model'])-(y-zeros['16k']))/np.linalg.norm(y-zeros['16k'])])
results={}
for h in ('B3','G5'):
 checks={};detail=[];timing={};witness=[];errors=[];equil=[];ns=[];ks=[];zeros=read(wave/'fr_universal_sym'/f'Bzero_{h}.json')
 for run in range(1,4):
  py=[r for r in read(dst/f'py_{h}_{run}.json')['rows'] if not r['profile']];cpp=read(dst/f'cpp_{h}_{run}.json')['rows']
  assert [(r['scenario'],r['frame']) for r in py]==[(r['scenario'],r['frame'] if r['scenario']=='regular' else 99) for r in cpp]
  for a,b in zip(py,cpp):
   mode=a['scenario'];s=b['substeps'][-1];u=a['substeps'][-1]
   for j in b['substeps']:equil.append(j['ok'] and j['min_J']>0 and j['min_triangle_d']>0 and j['max_node_N']<=.0003)
   gold=read(hist/f"normalref_1_{h}_{a['frame']}.json" if mode=='regular' else combo/f'ref_1_{h}_6.json')
   diff=np.abs(metric(s,gold,zeros)-metric(u,gold,zeros));fz=abs(s['force'][2]/u['force'][2]-1);B=np.linalg.norm(np.subtract(s['hall'],u['hall']))/np.linalg.norm(u['hall'])
   kk=sum(v['krylov_iters'] for v in a['substeps']);rec=dict(run=run,scenario=mode,frame=a['frame'],n_py=a['newton'],n_cpp=b['newton'],k_py=kk,k_cpp=b['krylov_iters'],fz_rel=fz,hall_rel=B,error_pp=diff.tolist(),error_vs16k_pct=metric(s,gold,zeros).tolist())
   detail.append(rec)
   if mode in ['regular','impact_1']:errors.append(fz<=1e-5 and B<=1e-5 and max(diff)<=.02)
  for mode in ['regular','impact_1','impact_2','impact_4']:
   v=timing.setdefault(mode,{});v.setdefault('py',[]).append(stats([r for r in py if r['scenario']==mode]));v.setdefault('cpp',[]).append(stats([r for r in cpp if r['scenario']==mode]))
  sub=[i for i in detail if i['run']==run and i['scenario']=='regular'];impact=next(i for i in detail if i['run']==run and i['scenario']=='impact_1')
  ns.append(sum(r['n_cpp']==r['n_py'] for r in sub)>=9 and all(abs(r['n_cpp']-r['n_py'])<=1 for r in sub+[impact]))
  ks.append(all(abs(r['k_cpp']/r['k_py']-1)<=.15 for r in sub+[impact]) and abs(sum(r['k_cpp'] for r in sub)/sum(r['k_py'] for r in sub)-1)<=.05)
 for mode,v in timing.items():
  for key in ('py','cpp'):
   v[key+'_median']={k:{m:float(np.median([a[k][m] for a in v[key]])) for m in ('avg','p99')} for k in ('wall_ms','gpu_ms')}
 checks['newton']=all(ns);checks['krylov']=all(ks);checks['numerical']=all(errors);checks['physical']=all(equil)
 for mode,ms in [('regular',['avg','p99']),('impact_1',['avg'])]:
  for stat in ms:
   a,b=(timing[mode][v+'_median']['wall_ms'][stat] for v in ['py','cpp'])
   checks[mode+'_'+stat]=b<=a+.50 and (b<33.3 if stat=='p99' or mode=='impact_1' else True)
 # Verify every exported equilibrium at the same depth, outside formal timing.
 exports=read(dst/f'export_{h}.json')['rows']
 for row in exports:
  mode=row['scenario'];split=0 if mode=='regular' else int(mode.split('_')[-1])
  for j,s in enumerate(row['substeps'],1):
   src=dst/f"export_{h}.json_{split}_{row['frame']}_{j}.bin";qpath=src.with_suffix('.npz');np.savez_compressed(qpath,q=np.fromfile(src,dtype='<f8'),travel_m=s['target_m'])
   cpu=verify(h,qpath);cpu.update(scenario=mode,frame=row['frame'],substep=j,force_diff_N=float(np.linalg.norm(np.subtract(cpu['force_N'],s['force']))))
   witness.append(cpu)
 checks['hist_verify']=all(s['max_node_N']<=3e-4 and s['min_J']>0 for s in witness)
 checks['wall_minus_gpu']=np.median([r['wall_ms']-r['gpu_ms'] for run in range(1,4) for r in read(dst/f'cpp_{h}_{run}.json')['rows'] if r['scenario']=='regular'])<=.20
 results[h]=dict(checks={k:bool(v) for k,v in checks.items()},timing=timing,rows=detail,CPU=witness)
(dst/'assessment.json').write_text(json.dumps(results,indent=1,allow_nan=False))
for h,d in results.items():print(h,d['checks'],d['timing']['regular']['cpp_median'])

