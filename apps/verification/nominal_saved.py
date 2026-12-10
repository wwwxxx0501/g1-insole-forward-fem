"""Correct material-specific witness without rerunning any mechanics."""
from pathlib import Path
import json,numpy as np
from independent import check
R=Path(__file__).resolve().parents[2];folder=R/'deliverables/final_release/waveE/nominal_fallback'
material=dict(bulk_E_MPa=.1601,film_E_MPa=.330,bulk_nu=.49,film_nu=.49)
record=json.loads((folder/'walk_mode3_Z4B_nominal_1500.json').read_text());records=[]
for p in sorted(folder.glob('*_f[0-9]*.npz')):
 frame=int(p.stem.rsplit('_f',1)[1])
 with np.load(p) as state,np.load(R/'profiles/g1/compact_Z4B.npz') as mesh:
  for side in (0,1):
   ss=dict(u_mm=state['u'][side],previous_u_mm=state['previous'][side],pose=state['pose'][side],previous_pose=state['prior'][side])
   item=check(ss,mesh,.001,material=material)
   item['published_force_diff_N']=float(np.linalg.norm(np.array(item['force_world_N'])-np.array(record['rows'][frame]['wrenches'][side][:3])))
   item.update(frame=frame,side=side,material=material,online_pass=bool(item['max_N']<=.003 and item['published_force_diff_N']<1e-9 and item['min_J']>0 and item['minimum_surface_d_mm']>0))
   records.append(item)
(folder/'cpu_correct_material.json').write_text(json.dumps(dict(note='Supersedes in-run nominal witnesses that used calibrated material; mechanics not rerun.',rows=records),indent=2))
print([(r['frame'],r['side'],r['max_N'],r['published_force_diff_N'],r['online_pass']) for r in records])
