"""Measure pressure-band coverage; do not hide zero-load strips by interpolation."""
import json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];grid=np.load(R/'profiles/g1/compact_Z4B.npz');X=grid['nodes'];faces=grid['top']
def intervals(tri,y,mask):
 spans=[]
 for t in tri[mask]:
  xs=[]
  for a,b in zip(t,np.roll(t,-1,axis=0)):
   if (a[1]<=y<b[1]) or (b[1]<=y<a[1]):xs.append(a[0]+(y-a[1])/(b[1]-a[1])*(b[0]-a[0]))
  if len(xs)>=2:spans.append((min(xs),max(xs)))
 merged=[]
 for a,b in sorted(spans):
  if merged and a<=merged[-1][1]+1e-9:merged[-1][1]=max(merged[-1][1],b)
  else:merged.append([a,b])
 return merged
rows=[]
for height in [2,5,10]:
 folder=R/'runs/T2_terrain/analytic_slope_step'/f'toe{height}_correct_geometry';s=np.load(folder/'final.npz')
 for side in [0,1]:
  points=X+s['u'][side];t=points[faces];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(cross,axis=1)/2;n=cross/np.maximum(2*area[:,None],1e-30);n*=np.where(n[:,2:3]<0,-1.,1.)
  force=s['face_force_N'][side].reshape(len(faces),-1,3).sum(1);load=np.maximum(0,-np.einsum('fi,fi->f',force,n));pressure=load/area*1000
  for y in [-70.,-70.5,-71.,-72.,-73.,-75.]:
   full=intervals(t,y,np.ones(len(t),bool));active=intervals(t,y,pressure>1e-8);full_length=sum(b-a for a,b in full);active_length=sum(b-a for a,b in active)
   gaps=[active[i+1][0]-active[i][1] for i in range(len(active)-1)]
   rows.append(dict(height_mm=height,side=side,edge_local_y_mm=-70,probe_y_mm=y,full_outline_mm=full_length,positive_pressure_coverage_mm=active_length,unloaded_length_mm=max(0,full_length-active_length),largest_internal_zero_load_interval_mm=max(gaps,default=0),positive_intervals=active))
report=dict(producer=dict(script=str(Path(__file__).relative_to(R)),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),input_sha256={str((R/'profiles/g1/compact_Z4B.npz').relative_to(R)):hashlib.sha256((R/'profiles/g1/compact_Z4B.npz').read_bytes()).hexdigest()},scope='CURRENT deformed triangle face-average pressure, no nodal smoothing; all prescribed cross-sections reported; rounded edge top tangent is about y=-70.5mm, not nominal side edge y=-70mm',rows=rows,not_a_new_acceptance_threshold=True)
(R/'runs/T2_terrain/edge_band_audit.json').write_text(json.dumps(report,indent=2))
for row in rows:
 if row['height_mm']==10 and row['side']==0:print(row)

