#pragma once
// FP32 contact jets on a target-local chart. Swept certificates and the
// independent terminal residual continue to use the original FP64 geometry.
namespace sample32 {
struct Vec {float v[3]{};__device__ float& operator[](int i){return v[i];}__device__ float operator[](int i)const{return v[i];}};
struct Jet {float d{};Vec n{};float H[9]{};};
__device__ inline Jet plane(int axis,float d,float sign){Jet g{};g.d=d;g.n[axis]=sign;return g;}
__device__ inline Jet radial(Vec v,int dims,float offset){
 Jet g{};float l=sqrtf(fmaf(v[0],v[0],fmaf(v[1],v[1],v[2]*v[2])));g.d=l-offset;
 if(!(l>0.f)){g.n[0]=1;return g;}
 for(int j=0;j<3;++j)g.n[j]=v[j]/l;
 for(int j=0;j<dims;++j)for(int k=0;k<dims;++k)g.H[3*j+k]=(float(j==k)-g.n[j]*g.n[k])/l;
 return g;
}
__device__ inline Jet product(const Jet* part,int count,float edge){
 int nearest=0;float sq=0;
 for(int i=0;i<count;++i){float x=fmaxf(0.f,part[i].d);sq=fmaf(x,x,sq);if(part[i].d>part[nearest].d)nearest=i;}
 if(!(sq>0.f)){Jet g=part[nearest];g.d-=edge;return g;}
 float len=sqrtf(sq);Jet g{};g.d=len-edge;
 for(int i=0;i<count;++i)if(part[i].d>0){float w=part[i].d/len;
  for(int j=0;j<3;++j){g.n[j]=fmaf(w,part[i].n[j],g.n[j]);
   for(int k=0;k<3;++k)g.H[3*j+k]+=w*part[i].H[3*j+k]+part[i].n[j]*part[i].n[k]/len;}}
 for(int j=0;j<3;++j)for(int k=0;k<3;++k)g.H[3*j+k]-=g.n[j]*g.n[k]/len;
 return g;
}
__device__ inline Jet distance(int kind,const double* s,Vec p,int feature){
 float radius=float(s[0]),half=float(s[1]),edge=float(s[2]);
 if(feature>=0){
  int axis=feature<36?(feature%12)/4:-1;bool interior=false;
  for(int j=0;j<3;++j){float ext=float(s[3+j])-edge;
   if(j==axis){interior=fabsf(p[j])<ext;p[j]-=fminf(ext,fmaxf(-ext,p[j]));}
   else{int bit=axis<0?j:(j+2-axis)%3;int mask=axis<0?feature-36:feature%4;p[j]-=(mask&(1<<bit))?ext:-ext;}
  }
  Jet g=radial(p,3,edge);
  if(interior)for(int j=0;j<3;++j)g.H[3*j+axis]=g.H[3*axis+j]=0.f;
  return g;
 }
 if(kind==tactile::Plane)return plane(2,p[2],1.f);
 if(kind==tactile::Sphere)return radial(p,3,radius);
 if(kind==tactile::Capsule || kind==tactile::CapsuleChain){
  p[2]-=fminf(half,fmaxf(-half,p[2]));return radial(p,p[2]==0.f?2:3,radius);}
 if(kind==tactile::Box){Jet parts[3];for(int j=0;j<3;++j)parts[j]=plane(j,fabsf(p[j])-float(s[3+j])+edge,p[j]>=0?1.f:-1.f);return product(parts,3,edge);}
 Vec xy=p;xy[2]=0.f;Jet parts[2]={radial(xy,2,radius-edge),plane(2,fabsf(p[2])-half+edge,p[2]>=0?1.f:-1.f)};
 return product(parts,2,edge);
}
__device__ inline int owner(const double* s,Vec x,bool prev,unsigned mask){
 int count=int(s[6]),idx=0;float best=INFINITY;
 mask&=count==32?~0u:(1u<<count)-1;
 while(mask){int id=__ffs(mask)-1;mask&=mask-1;const double* q=tactile::link_pose(s,id,prev);
  float y[3]={};
  for(int j=0;j<3;++j)for(int h=0;h<3;++h)y[j]=fmaf(float(q[3*j+h]),x[h]-float(q[9+h]),y[j]);
  y[2]-=fminf(float(s[1]),fmaxf(-float(s[1]),y[2]));float v=fmaf(y[0],y[0],fmaf(y[1],y[1],y[2]*y[2]));
  if(v+1.e-12f<best){idx=id;best=v;}}
 return idx;
}
}
