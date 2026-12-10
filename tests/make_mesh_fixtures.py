"""Generate deterministic binary STL TEST assets; never parse production STL."""
from pathlib import Path
import argparse,struct
import numpy as np
def box(path,n=1,half=None):
 half=np.array([31.25,3.90625,31.25] if half is None else half)
 triangles=[]
 for axis in range(3):
  b,c=(axis+1)%3,(axis+2)%3
  for sign in (-1,1):
   for i in range(n):
    for j in range(n):
     points=[]
     for u,v in ((i,j),(i+1,j),(i+1,j+1),(i,j+1)):
      p=np.zeros(3);p[axis]=sign;p[b]=-1+2*u/n;p[c]=-1+2*v/n;points.append(p*half)
     if sign>0:triangles.extend([[points[0],points[1],points[2]],[points[0],points[2],points[3]]])
     else:triangles.extend([[points[0],points[2],points[1]],[points[0],points[3],points[2]]])
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('wb') as f:
  f.write(b'tactile test box; mm; original non-hull contact'.ljust(80,b' '));f.write(struct.pack('<I',len(triangles)))
  for p in np.array(triangles):
   normal=np.cross(p[1]-p[0],p[2]-p[0]);normal/=np.linalg.norm(normal)
   f.write(struct.pack('<12fH',*normal,*p.ravel(),0))
 print(path,len(triangles),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('--subdiv',type=int,default=1);p.add_argument('--half-mm',nargs=3,type=float);args=p.parse_args()
 if args.subdiv<1 or args.subdiv>128:raise ValueError('fixture subdiv')
 box(args.path,args.subdiv,args.half_mm)

