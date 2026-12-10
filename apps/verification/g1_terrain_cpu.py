"""Independent frozen G1 Plane reassembly for rotated controlled fixtures."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'apps/verification'))
from independent import check
p=argparse.ArgumentParser();p.add_argument('--input',required=True);a=p.parse_args();folder=Path(a.input);record=json.loads((folder/'metrics.json').read_text())
if record['kind']!='plane':raise SystemExit('Box requires its own same-geometry oracle; Plane oracle must not certify it')
z=np.load(folder/'final.npz');mesh=np.load(ROOT/'profiles/g1/compact_Z4B.npz')
angle=np.deg2rad(record['angle_deg']);c,s=np.cos(angle),np.sin(angle);B=np.array([[1,0,0],[0,c,-s],[0,s,c]])
rows=[]
for j in (0,1):
 state=dict(u_mm=z['u'][j],previous_u_mm=z['previous'][j],pose=z['pose'][j],previous_pose=z['prior'][j])
 q=check(state,mesh,.001);world=B@q['force_world_N'];q['force_world_rotated_N']=world.tolist()
 q['published_force_diff_N']=float(np.linalg.norm(world-z['wrench'][j,:3]))
 q['pass']=bool(q['max_N']<=.003 and q['published_force_diff_N']<1e-9 and q['min_J']>0 and q['minimum_surface_d_mm']>0)
 rows.append(q)
report=dict(rows=rows,pass_all=all(v['pass'] for v in rows),scope='same production Kelvin-Voigt/F-bar/Plane friction; target-frame CPU force rotated into actual world',sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'apps/verification/independent.py',folder/'final.npz',folder/'metrics.json',ROOT/'profiles/g1/compact_Z4B.npz']})
(folder/'independent_cpu.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
sys.exit(0 if report['pass_all'] else 2)

