"""Independent NumPy triangle-feature contact reference (offline auditing only).
No production BVH, device query, C++ pair code, or source rewriting is used.
"""
import numpy as np
from collections import defaultdict,deque
class MeshReference:
 def __init__(self,vertices,triangles,candidate_filter=True):
  self.candidate_filter=candidate_filter
  self.X=np.array(vertices,dtype=float);self.T=np.array(triangles,dtype=int).copy()
  edges=defaultdict(list)
  for f,t in enumerate(self.T):
   for e in range(3):
    a,b=t[e],t[(e+1)%3];edges[tuple(sorted((a,b)))].append((f,e,1 if a<b else -1))
  if any(len(a)!=2 for a in edges.values()):raise ValueError('not closed manifold')
  adjacency=defaultdict(list)
  for pair in edges.values():
   a,b=pair;parity=a[2]==b[2];adjacency[a[0]].append((b[0],parity));adjacency[b[0]].append((a[0],parity))
  flipped={};components=[]
  for root in range(len(self.T)):
   if root in flipped:continue
   q=deque([root]);flipped[root]=False;component=[]
   while q:
    f=q.popleft();component.append(f)
    for g,parity in adjacency[f]:
     if g not in flipped:flipped[g]=flipped[f]^parity;q.append(g)
   components.append(component)
  for f,flip in flipped.items():
   if flip:self.T[f,[1,2]]=self.T[f,[2,1]]
  for fs in components:
   t=self.X[self.T[fs]];v=np.einsum('fi,fi->f',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6
   depth=0;probe=self.X[self.T[fs[0],0]]
   for other in components:
    if other is fs:continue
    a,b,c=(self.X[self.T[other]]-probe).transpose(1,0,2)
    la,lb,lc=[np.linalg.norm(t,axis=1) for t in (a,b,c)]
    omega=2*np.arctan2(np.einsum('ij,ij->i',a,np.cross(b,c)),la*lb*lc+np.einsum('ij,ij->i',a,b)*lc+np.einsum('ij,ij->i',b,c)*la+np.einsum('ij,ij->i',c,a)*lb).sum()
    depth+=abs(omega)>6.
   if (v>0)!=(depth%2==0):self.T[np.array(fs)[:,None],[1,2]]=self.T[np.array(fs)[:,None],[2,1]]
  edges=defaultdict(list)
  for f,t in enumerate(self.T):
   for e in range(3):edges[tuple(sorted((t[e],t[(e+1)%3])))].append((f,e))
  points=self.X[self.T];normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
  self.normal=normal/np.linalg.norm(normal,axis=1)[:,None]
  self.edge_normal=np.zeros((len(self.T),3,3));self.edge_other=np.zeros((len(self.T),3),int)
  self.edge_key=np.zeros((len(self.T),3),int);self.neighbors=defaultdict(set)
  self.vertex_normal=np.zeros_like(self.X);planar=defaultdict(list)
  for key,(ab,pair) in enumerate(sorted(edges.items())):
   (f,e),(g,h)=pair
   self.edge_key[f,e]=self.edge_key[g,h]=key
   self.edge_other[f,e]=self.T[g,(h+2)%3];self.edge_other[g,h]=self.T[f,(e+2)%3]
   self.edge_normal[f,e]=self.edge_normal[g,h]=self.normal[f]+self.normal[g]
   self.neighbors[ab[0]].add(ab[1]);self.neighbors[ab[1]].add(ab[0])
   if np.linalg.norm(self.normal[f]-self.normal[g])<1e-12:planar[f].append(g);planar[g].append(f)
  self.flat_vertex=np.ones(len(self.X),bool)
  incident=defaultdict(list)
  for f,t in enumerate(self.T):
   for v in t:incident[v].append(f)
  for v,fs in incident.items():
   self.flat_vertex[v]=all(np.linalg.norm(self.normal[f]-self.normal[fs[0]])<1e-12 for f in fs)
  self.triangle_lo=points.min(1);self.triangle_hi=points.max(1)
  self.nedge=len(edges)
  for f,t in enumerate(self.T):
   for i in range(3):
    a=self.X[t[(i+1)%3]]-self.X[t[i]];b=self.X[t[(i+2)%3]]-self.X[t[i]]
    angle=np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))
    self.vertex_normal[t[i]]+=angle*self.normal[f]
  norms=np.linalg.norm(self.vertex_normal,axis=1)
  self.vertex_normal/=np.maximum(norms,1e-30)[:,None]
  self.patch=np.full(len(self.T),-1,int)
  for root in range(len(self.T)):
   if self.patch[root]>=0:continue
   todo=[root];self.patch[root]=root
   while todo:
    f=todo.pop()
    for g in planar[f]:
     if self.patch[g]<0:self.patch[g]=root;todo.append(g)
 def pairs(self,p,dh=.005):
  p=np.asarray(p).reshape(-1,3);result=[{} for _ in p];eps=np.finfo(float).eps
  if not len(p):return result
  guard=256*eps*(1+np.max(np.abs(p))+np.max(np.abs(self.X)))
  candidates=np.flatnonzero((self.triangle_hi>=p.min(0)-dh-guard).all(1)&(self.triangle_lo<=p.max(0)+dh+guard).all(1)) if self.candidate_filter else range(len(self.T))
  for f in candidates:
   t=self.T[f]
   a,b,c=self.X[t];ab=b-a;ac=c-a;n=self.normal[f]
   plane=(p-a)@n;qface=p-plane[:,None]*n
   d00=ab@ab;d01=ab@ac;d11=ac@ac
   uv=(qface-a)@np.array([ab,ac]).T
   u=(d11*uv[:,0]-d01*uv[:,1])/(d00*d11-d01*d01)
   v=(d00*uv[:,1]-d01*uv[:,0])/(d00*d11-d01*d01)
   inface=(u>=0)&(v>=0)&(u+v<=1)
   choices=[qface];dist=[np.where(inface,plane**2,np.inf)];params=[]
   for edge in range(3):
    start=self.X[t[edge]];direction=self.X[t[(edge+1)%3]]-start
    param=np.clip((p-start)@direction/(direction@direction),0,1)
    q=start+param[:,None]*direction;choices.append(q);dist.append(((p-q)**2).sum(1));params.append(param)
   which=np.argmin(np.array(dist),axis=0)
   q=np.array(choices)[which,np.arange(len(p))]
   delta=p-q;distance=np.linalg.norm(delta,axis=1)
   for k in np.flatnonzero((distance<dh)&(distance>0)):
    feature=0;local=0;stationary=True
    guard=128*eps*(1+np.linalg.norm(p[k])+np.linalg.norm(q[k]))
    if which[k]:
     local=which[k]-1;param=params[local][k];feature=1
     if param<=0:feature=2
     elif param>=1:feature=2;local=(local+1)%3
     if feature==1:
      direction=self.X[self.edge_other[f,local]]-q[k]
      stationary=np.dot(delta[k],direction)<=guard*(1+np.linalg.norm(direction))
     else:
      for neighbor in self.neighbors[t[local]]:
       direction=self.X[neighbor]-q[k]
       if np.dot(delta[k],direction)>guard*(1+np.linalg.norm(direction)):stationary=False;break
    if not stationary:continue
    pn=n if feature==0 else self.edge_normal[f,local] if feature==1 else self.vertex_normal[t[local]]
    if np.dot(delta[k],pn)<=0:continue
    flat=feature==0 or (feature==1 and np.linalg.norm(pn/np.linalg.norm(pn)-n)<1e-12) or (feature==2 and self.flat_vertex[t[local]])
    key=self.patch[f] if flat or feature==0 else len(self.T)+self.edge_key[f,local] if feature==1 else len(self.T)+self.nedge+t[local]
    value=(float(np.dot(p[k]-a,n)),n) if flat else (distance[k],delta[k]/distance[k])
    if key not in result[k] or value[0]<result[k][key][0]:result[k][key]=value
  return [sorted(a.items()) for a in result]
 def tractions(self,pos,before,area,rule,ix,pose,prior,anchor,slots=8,dh=.005,mu=.3,epsilon=.05):
  R=pose[:9].reshape(3,3);oldR=prior[:9].reshape(3,3)
  w=rule[:,::slots];x=(pos[:,::slots]-pose[9:])@R.T
  xp=(before[:,::slots]-prior[9:])@oldR.T
  material=np.einsum('fqa,faj->fqj',w[:,:,:3],anchor[ix])
  slip_local=x-xp+material
  force=np.zeros_like(pos).reshape(-1,slots,3)
  all_pairs=self.pairs(x.reshape(-1,3),dh)
  for point,pairs in enumerate(all_pairs):
   if len(pairs)>slots:raise ValueError('CPU pair capacity overflow')
   f,q=divmod(point,w.shape[1])
   slip=slip_local[f,q]@R
   for slot,(_, (d,n_local)) in enumerate(pairs):
    n=n_local@R;tangent=slip-n*np.dot(n,slip);length=np.linalg.norm(tangent)
    phi=(2/epsilon-length/epsilon**2) if length<epsilon else 1/length
    t=d/dh;y=t-1
    pressure=area[f]*w[f,q,3]*1000*dh*(2*y*np.log(t)+y*y/t)
    force[point,slot]=pressure*(n-mu*phi*tangent)
  return force.reshape(pos.shape)

