"""Binary STL validation assets, mm; no production STL parser."""
import argparse,struct
from pathlib import Path
import numpy as np
def write(path,kind,n):
 triangles=[]
 if kind=='icosphere':
  from scipy.spatial import ConvexHull
  t=(1+np.sqrt(5))/2
  v=np.array([(0,a,b*t) for a in (-1,1) for b in (-1,1)]+[(a,b*t,0) for a in (-1,1) for b in (-1,1)]+[(b*t,0,a) for a in (-1,1) for b in (-1,1)],float)
  v*=5/np.linalg.norm(v,axis=1)[:,None];triangles=ConvexHull(v).simplices.tolist()
  for level in range(n):
   vertices=list(v);cache={};children=[]
   def mid(a,b):
    key=tuple(sorted((a,b)))
    if key not in cache:
     p=(v[a]+v[b])/2;p*=5/np.linalg.norm(p);cache[key]=len(vertices);vertices.append(p)
    return cache[key]
   for a,b,c in triangles:
    ab,bc,ca=mid(a,b),mid(b,c),mid(c,a);children.extend([[a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]])
   v=np.array(vertices);triangles=children
 elif kind=='sphere':
  vertices=[[0,0,5.]]
  for j in range(1,n):
   t=np.pi*j/n
   vertices.extend([[5*np.sin(t)*np.cos(2*np.pi*i/(2*n)),5*np.sin(t)*np.sin(2*np.pi*i/(2*n)),5*np.cos(t)] for i in range(2*n)])
  bottom=len(vertices);vertices.append([0,0,-5.]);v=np.array(vertices);m=2*n
  for i in range(m):
   k=(i+1)%m;triangles.append([0,1+i,1+k])
   for j in range(n-2):
    a=1+j*m+i;b=1+j*m+k;c=a+m;d=b+m;triangles.extend([[a,c,d],[a,d,b]])
   triangles.append([bottom,1+(n-2)*m+k,1+(n-2)*m+i])
 else:
  v=np.array([[5*np.cos(2*np.pi*i/n),5*np.sin(2*np.pi*i/n),z] for z in (-31.25,31.25) for i in range(n)]+[[0,0,-31.25],[0,0,31.25]])
  for i in range(n):
   k=(i+1)%n;triangles.extend([[i,k,n+k],[i,n+k,n+i],[2*n,k,i],[2*n+1,n+i,n+k]])
 points=v[np.array(triangles)]
 # Orient triangles outwards. Sphere radial dot and cylinder centroid radial
 # or cap normal define exact orientation of these synthetic assets.
 for p in points:
  if np.dot(np.cross(p[1]-p[0],p[2]-p[0]),p.mean(0))<0:p[[1,2]]=p[[2,1]]
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('wb') as f:
  f.write(('original '+kind+' validation asset mm').encode().ljust(80,b' '));f.write(struct.pack('<I',len(points)))
  for p in points:
   normal=np.cross(p[1]-p[0],p[2]-p[0]);normal/=np.linalg.norm(normal)
   f.write(struct.pack('<12fH',*normal,*p.ravel(),0))
 print(path,len(points))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['sphere','cylinder','icosphere']);p.add_argument('path');p.add_argument('--resolution',type=int,required=True)
 a=p.parse_args();write(a.path,a.kind,a.resolution)

