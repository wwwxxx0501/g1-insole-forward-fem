"""Independent FP64 envelope gradients for additive VF/FV/EE IPC.
No device primitive code or production candidate list is called.
"""
from collections import Counter
import numpy as np

def closest(p,t):
 a,b,c=t;ab=b-a;ac=c-a;ap=p-a;d1=ab@ap;d2=ac@ap
 if d1<=0 and d2<=0:return a,np.array([1.,0,0])
 bp=p-b;d3=ab@bp;d4=ac@bp
 if d3>=0 and d4<=d3:return b,np.array([0.,1,0])
 vc=d1*d4-d3*d2
 if vc<=0 and d1>=0 and d3<=0:
  v=d1/(d1-d3);return a+v*ab,np.array([1-v,v,0])
 cp=p-c;d5=ab@cp;d6=ac@cp
 if d6>=0 and d5<=d6:return c,np.array([0.,0,1])
 vb=d5*d2-d1*d6
 if vb<=0 and d2>=0 and d6<=0:
  v=d2/(d2-d6);return a+v*ac,np.array([1-v,0,v])
 va=d3*d6-d5*d4
 if va<=0 and d4-d3>=0 and d5-d6>=0:
  v=(d4-d3)/((d4-d3)+(d5-d6));return b+v*(c-b),np.array([0,1-v,v])
 inv=1/(va+vb+vc);v=vb*inv;w=vc*inv;return a+v*ab+w*ac,np.array([1-v-w,v,w])

def segments(a,b,p,q):
 u=b-a;v=q-p;w=a-p;aa=u@u;bb=u@v;cc=v@v;dd=u@w;ee=v@w;det=aa*cc-bb*bb
 s=np.clip((bb*ee-cc*dd)/det,0,1) if det>1e-24*aa*cc else 0.
 t=(bb*s+ee)/cc
 if t<0:t=0.;s=np.clip(-dd/aa,0,1)
 elif t>1:t=1.;s=np.clip((bb-dd)/aa,0,1)
 return (a+s*u)-(p+t*v),s,t

def barrier(d,w,dh):
 if not d>0:raise ValueError('exact IPC nonpositive distance')
 if d>=dh:return 0.,0.
 t=d/dh;y=t-1;energy=-w*1000*dh**2*y*y*np.log(t)
 pressure=w*1000*dh*(2*y*np.log(t)+y*y/t)
 return energy,pressure

class ExactReference:
 def __init__(self,reference,skin_faces):
  self.X=reference.X;self.T=reference.T;self.object=self.X[self.T];self.faces=np.asarray(skin_faces)
  self.areas=.5*np.linalg.norm(np.cross(self.object[:,1]-self.object[:,0],self.object[:,2]-self.object[:,0]),axis=1)
  self.varea=np.full(len(self.X),np.inf);self.earea={}
  for t,area in zip(self.T,self.areas):
   for k in range(3):
    self.varea[t[k]]=min(self.varea[t[k]],area);key=tuple(sorted((int(t[k]),int(t[(k+1)%3]))));self.earea[key]=min(self.earea.get(key,np.inf),area)
  self.vval=Counter(self.faces.ravel());self.eval=Counter(tuple(sorted((int(t[k]),int(t[(k+1)%3])))) for t in self.faces for k in range(3))
  self.lo=self.object.min(1);self.hi=self.object.max(1)
 def evaluate(self,X,u,pose,alpha,dh=.005):
  R=pose[:9].reshape(3,3);positions=X+u;local=(positions-pose[9:])@R.T
  nodal=np.zeros_like(X);energy=0.;counts=[0,0,0]
  for ids in self.faces:
   skin=local[ids];area=.5*np.linalg.norm(np.cross(X[ids[1]]-X[ids[0]],X[ids[2]]-X[ids[0]]));force=np.zeros((3,3))
   guard=2048*np.finfo(float).eps*(1+np.max(np.abs(skin)))
   candidates=np.flatnonzero((self.hi>=skin.min(0)-dh-guard).all(1)&(self.lo<=skin.max(0)+dh+guard).all(1))
   vertices=set();edges=set();fv=set()
   for tid in candidates:
    t=self.T[tid];obj=self.object[tid]
    for c in range(3):
     q,_=closest(obj[c],skin)
     if np.linalg.norm(obj[c]-q)<dh:vertices.add(int(t[c]))
     q,_=closest(skin[c],obj)
     if np.linalg.norm(skin[c]-q)<dh:fv.add((int(tid),c))
     for s in range(3):
      delta,_,_=segments(skin[s],skin[(s+1)%3],obj[c],obj[(c+1)%3])
      if np.linalg.norm(delta)<dh:edges.add(tuple(sorted((int(t[c]),int(t[(c+1)%3])))))
   if max(len(vertices),len(edges),len(fv))>64:raise OverflowError('exact IPC per-face capacity 64')
   for v in sorted(vertices):
    q,bary=closest(self.X[v],skin);delta=self.X[v]-q;d=np.linalg.norm(delta);E,P=barrier(d,alpha*min(area,self.varea[v]),dh)
    force-=bary[:,None]*P*(delta/d);energy+=E;counts[0]+=1
   for tid,c in sorted(fv):
    q,_=closest(skin[c],self.object[tid]);delta=skin[c]-q;d=np.linalg.norm(delta);E,P=barrier(d,alpha*min(area,self.areas[tid])/self.vval[ids[c]],dh)
    force[c]+=P*delta/d;energy+=E;counts[1]+=1
   for key in sorted(edges):
    obj=self.X[list(key)];v=obj[1]-obj[0]
    for s in range(3):
     a,b=s,(s+1)%3;delta,t,_=segments(skin[a],skin[b],*obj);d=np.linalg.norm(delta)
     if d>=dh:continue
     uvec=skin[b]-skin[a];rest=X[ids[b]]-X[ids[a]];eps=.001*(rest@rest)*(v@v);z=np.cross(uvec,v)@np.cross(uvec,v)/eps
     m=z*(2-z) if z<1 else 1.;dm=2*(1-z) if z<1 else 0.
     E,P=barrier(d,alpha*min(area,self.earea[key])/self.eval[tuple(sorted((int(ids[a]),int(ids[b]))))],dh)
     gradz=2*((v@v)*uvec-(uvec@v)*v)/eps
     force[a]+=(1-t)*m*P*delta/d+E*dm*gradz;force[b]+=t*m*P*delta/d-E*dm*gradz
     energy+=m*E;counts[2]+=1
   np.add.at(nodal,ids,force@R)
  wrench=np.r_[nodal.sum(0),.001*np.cross(positions,nodal).sum(0)]
  return dict(force=nodal,energy=energy,wrench=wrench,counts=counts)

class PureReference(ExactReference):
 """Independent fixed-area pure-normal primitives and unlagged Coulomb residual.
 Frozen-barycentric energy is only an inner-solver device; final witness rebuilds
 all closest geometry and normal loads at the saved displacement.
 """
 def evaluate(self,X,u,pose,previous,prior,anchor,coeff=(.5,.5,.35),dh=.005,mu=.3,eps_f=.05,projected_face_gap=False):
  R=pose[:9].reshape(3,3);R0=prior[:9].reshape(3,3)
  positions=X+u;local=(positions-pose[9:])@R.T
  old=(X+previous-prior[9:])@R0.T-anchor
  nodal=np.zeros_like(X);energy=0.;counts=[0,0,0];face_forces=[]
  def offset(point,triangle,nearest,weights):
   if projected_face_gap and np.all(weights>0):
    n=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
    return n*((point-triangle[0])@n/(n@n))
   return point-nearest

  def normal_and_friction(force,bary,delta,d,w,m=1.,dm=0.,gz=None,s=None):
   nonlocal energy
   E,P=barrier(d,w,dh);n=delta/d;load=m*P
   force+=bary[:,None]*load*n
   if gz is not None:
    force[s]+=E*dm*gz;force[(s+1)%3]-=E*dm*gz
   energy+=m*E
   if mu:
    slip=bary@skin-bary@before;slip-=n*(n@slip);length=np.linalg.norm(slip)
    phi=2/eps_f-length/eps_f**2 if length<eps_f else 1/length
    f0=length**2/eps_f-length**3/(3*eps_f**2) if length<eps_f else length-eps_f/3
    force-=bary[:,None]*(mu*load*phi)*slip
    energy+=mu*load*f0
  for ids in self.faces:
   skin=local[ids];before=old[ids]
   area=.5*np.linalg.norm(np.cross(X[ids[1]]-X[ids[0]],X[ids[2]]-X[ids[0]]));force=np.zeros((3,3))
   guard=2048*np.finfo(float).eps*(1+np.max(np.abs(skin)))
   candidates=np.flatnonzero((self.hi>=skin.min(0)-dh-guard).all(1)&(self.lo<=skin.max(0)+dh+guard).all(1))
   vertices=set();edges=set();fv=set()
   for tid in candidates:
    obj=self.object[tid];t=self.T[tid]
    for c in range(3):
     q,_=closest(obj[c],skin)
     if np.linalg.norm(obj[c]-q)<dh:vertices.add(int(t[c]))
     q,_=closest(skin[c],obj)
     if np.linalg.norm(skin[c]-q)<dh:fv.add((int(tid),c))
     for s in range(3):
      delta,_,_=segments(skin[s],skin[(s+1)%3],obj[c],obj[(c+1)%3])
      if np.linalg.norm(delta)<dh:edges.add(tuple(sorted((int(t[c]),int(t[(c+1)%3])))))
   if max(len(vertices),len(edges),len(fv))>512:raise OverflowError('pure normal primitive capacity 512')
   active_count=0
   for v in sorted(vertices):
    q,bary=closest(self.X[v],skin);delta=-offset(self.X[v],skin,q,bary);d=np.linalg.norm(delta)
    normal_and_friction(force,bary,delta,d,coeff[1]*min(area,self.varea[v]));counts[0]+=1;active_count+=1
   for tid,c in sorted(fv):
    q,w=closest(skin[c],self.object[tid]);delta=offset(skin[c],self.object[tid],q,w);d=np.linalg.norm(delta);bary=np.eye(3)[c]
    normal_and_friction(force,bary,delta,d,coeff[0]*area/3);counts[1]+=1;active_count+=1
   for key in sorted(edges):
    obj=self.X[list(key)];v=obj[1]-obj[0]
    for s in range(3):
     a,b=s,(s+1)%3;delta,t,_=segments(skin[a],skin[b],*obj);d=np.linalg.norm(delta)
     if d>=dh:continue
     uvec=skin[b]-skin[a];rest=X[ids[b]]-X[ids[a]];eps=.001*(rest@rest)*(v@v);cp=np.cross(uvec,v);z=cp@cp/eps
     m=z*(3-3*z+z*z) if z<1 else 1.;dm=3*(1-z)**2 if z<1 else 0.
     gz=2*((v@v)*uvec-(uvec@v)*v)/eps
     bary=np.zeros(3);bary[a]=1-t;bary[b]=t
     w=coeff[2]*min(area/3,self.earea[key])/self.eval[tuple(sorted((int(ids[a]),int(ids[b]))))]
     normal_and_friction(force,bary,delta,d,w,m,dm,gz,s);counts[2]+=1;active_count+=1
   if mu and active_count>256:raise OverflowError('pure frozen primitive friction capacity 256')
   world_force=force@R;face_forces.append(world_force);np.add.at(nodal,ids,world_force)
  return dict(force=nodal,face_force=np.asarray(face_forces),energy=energy,wrench=np.r_[nodal.sum(0),.001*np.cross(positions,nodal).sum(0)],counts=counts)
