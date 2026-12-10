"""Independent full-domain FP64 Hall and force comparison of autonomous histories."""
from pathlib import Path
import sys,json,hashlib,os
import numpy as np
from g1_field_cpu import field
ROOT=Path(__file__).resolve().parents[2];b=ROOT/'deliverables/final_release/waveE_four_closure_20261209'
fine=Path(os.environ['TACTILE_FINE_REFERENCE'])
candidate=os.getenv('CANDIDATE_LABEL','diagfix_online')
grids={candidate:ROOT/'profiles/g1/candidates/compact_Z4B_diagfix.npz','F10_z8_f2':fine}
cache=b/'results/field_cpu';cache.mkdir(exist_ok=True)
def get(label,case,side,frame):
 path=b/f'results/independent/{label}/{case}/{side}/frame_{frame}.npz'
 z=np.load(path);dst=cache/f'{label}_{case}_{side}_{frame}.npy'
 if dst.exists():return z,np.load(dst)
 B=field(grids[label],z['u']);np.save(dst,B);print(dst.name,flush=True);return z,B
zero={}
for label,path in grids.items():
 dst=cache/(label+'_rest.npy')
 if not dst.exists():np.save(dst,field(path,None))
 zero[label]=np.load(dst)
def stats(A,B):
 amp=np.linalg.norm(B,axis=1);diff=np.linalg.norm(A-B,axis=1);pct=100*diff/np.maximum(amp,1e-30)
 mask=amp>=.1*amp.max();mask25=amp>=.25*amp.max()
 ids=np.flatnonzero(mask);j=int(ids[np.argmax(pct[mask])])
 return dict(group_pct=float(100*np.linalg.norm(A-B)/max(np.linalg.norm(B),1e-30)),strong_median_pct=float(np.median(pct[mask])),strong_p90_pct=float(np.percentile(pct[mask],90)),strong_p95_pct=float(np.percentile(pct[mask],95)),strong_max_pct=float(pct[j]),worst_chip_zero_based=j,reference_uT=float(amp[j]),peak_fraction_pct=float(100*amp[j]/amp.max()),absolute_error_uT=float(diff[j]),h25_pct=float(pct[mask25].max()),h25_worst_zero_based=int(np.flatnonzero(mask25)[np.argmax(pct[mask25])]),per_chip_pct=pct.tolist())
rows=[]
for case in ('slow_0900','braking_0600'):
 for frame in ((0,20,25,80) if case.startswith('slow') else (0,16,17,18,20,25,80)):
  paths=[b/f'results/independent/{label}/{case}/{side}/frame_{frame}.npz' for label in grids for side in (0,1)]
  if not all(p.exists() for p in paths):continue
  states={};fields={}
  for label in grids:
   zB=[get(label,case,side,frame) for side in (0,1)];states[label]=[x[0] for x in zB]
   fields[label]=1e6*np.concatenate([x[1]-zero[label] for x in zB])
  wz={}
  for label in grids:
   wz[label]=np.array([z['wrench_pad'].reshape(2,3)@z['pose'][:9].reshape(3,3).T for z in states[label]])
  ref=wz['F10_z8_f2'];delta=wz[candidate]-ref;Fz=ref[:,0,2]
  H=stats(fields[candidate],fields['F10_z8_f2'])
  row=dict(candidate=candidate,case=case,frame=frame,eFz_pct=float(100*abs(delta[:,0,2].sum())/max(abs(Fz.sum()),5)),eFt_pct=(100*np.linalg.norm(delta[:,0,:2],axis=1)/np.maximum.reduce([np.linalg.norm(ref[:,0,:2],axis=1),.05*abs(Fz),np.full(2,5)])).tolist(),hall=H,reference_world_wrenches=ref.tolist(),candidate_world_wrenches=wz[candidate].tolist())
  rows.append(row);(b/f'results/independent_precision_{candidate}.json').write_text(json.dumps(rows,indent=2));print(case,frame,row['eFz_pct'],row['eFt_pct'],H['group_pct'],H['h25_pct'],flush=True)
