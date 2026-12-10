#pragma once
#include "ccd_candidates32.cuh"
#include "../contact/capsule_chain.cuh"
// Every arithmetic operation encloses the exact real result for the binary64
// inputs. Uncertain predicates never certify separation.
namespace ccd_interval32 {
struct I { float lo,hi; };
__device__ I value(double x){return {__double2float_rd(x),__double2float_ru(x)};}
__device__ I point(float x){return {x,x};}
__device__ I add(I a,I b){return {__fadd_rd(a.lo,b.lo),__fadd_ru(a.hi,b.hi)};}
__device__ I sub(I a,I b){return {__fsub_rd(a.lo,b.hi),__fsub_ru(a.hi,b.lo)};}
__device__ I mul(I a,I b){
 return {fminf(fminf(__fmul_rd(a.lo,b.lo),__fmul_rd(a.lo,b.hi)),fminf(__fmul_rd(a.hi,b.lo),__fmul_rd(a.hi,b.hi))),
         fmaxf(fmaxf(__fmul_ru(a.lo,b.lo),__fmul_ru(a.lo,b.hi)),fmaxf(__fmul_ru(a.hi,b.lo),__fmul_ru(a.hi,b.hi)))};
}
__device__ I det(const I* a,const I* b,const I* c){
 I sum=point(0.f);
 for(int j=0;j<3;++j)sum=add(sum,mul(a[j],sub(mul(b[(j+1)%3],c[(j+2)%3]),mul(b[(j+2)%3],c[(j+1)%3]))));
 return sum;
}
__global__ void tetrahedra(Layout a,const double* trial,int* safe){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=a.nt)return;
 I p[3][3],d[3][3];int base=a.tet[4*e];
 for(int j=0;j<3;++j)for(int k=0;k<3;++k){
  int v=a.tet[4*e+j+1],u=3*v+k,b=3*base+k;
  p[j][k]=add(sub(value(a.X[u]),value(a.X[b])),sub(value(a.u[u]),value(a.u[b])));
  d[j][k]=sub(sub(value(trial[u]),value(a.u[u])),sub(value(trial[b]),value(a.u[b])));
 }
 I c0=det(p[0],p[1],p[2]);
 I c1=add(add(det(d[0],p[1],p[2]),det(p[0],d[1],p[2])),det(p[0],p[1],d[2]));
 I c2=add(add(det(d[0],d[1],p[2]),det(d[0],p[1],d[2])),det(p[0],d[1],d[2]));
 I c3=det(d[0],d[1],d[2]);
 // A cubic is positive on [0,1] if all its Bernstein controls are positive.
 const I third={__fdiv_rd(1.f,3.f),__fdiv_ru(1.f,3.f)};
 I b1=add(c0,mul(c1,third)),b2=add(c0,mul(add(mul(point(2.f),c1),c2),third));
 I b3=add(add(c0,c1),add(c2,c3));
 safe[e]=c0.lo>0.f && b1.lo>0.f && b2.lo>0.f && b3.lo>0.f;
}
__device__ float support_lower(Layout a,const I local[6][3],const float* n){
  float n2=0.f;
  int kind=a.kind==tactile::CapsuleChain?tactile::Capsule:a.kind;
  for(int j=0;j<3;++j)n2=__fadd_ru(n2,__fmul_ru(n[j],n[j]));
  I support=point(0.f),round=point(0.f);
  if(kind==tactile::Box){
   for(int j=0;j<3;++j)support=add(support,mul(sub(value(a.shape[3+j]),value(a.shape[2])),point(fabsf(n[j]))));
   round=value(a.shape[2]);
  }else if(kind==tactile::Capsule){
   support=mul(value(a.shape[1]),point(fabsf(n[2])));round=value(a.shape[0]);
  }else if(kind==tactile::Sphere)round=value(a.shape[0]);
  else if(kind==tactile::Cylinder){
   float xy=__fadd_ru(__fmul_ru(n[0],n[0]),__fmul_ru(n[1],n[1]));
   support=add(mul(sub(value(a.shape[0]),value(a.shape[2])),point(__fsqrt_ru(xy))),
               mul(sub(value(a.shape[1]),value(a.shape[2])),point(fabsf(n[2]))));
   round=value(a.shape[2]);
  }else return 0.f;
  support=add(support,mul(round,point(__fsqrt_ru(n2))));
  float lower=INFINITY,upper=-INFINITY;
  for(int t=0;t<6;++t){
   I projection=point(0.f);
   for(int j=0;j<3;++j)projection=add(projection,mul(local[t][j],point(n[j])));
   lower=fminf(lower,projection.lo);upper=fmaxf(upper,projection.hi);
  }
  float gap=__fsub_rd(fmaxf(lower,-upper),support.hi);
  if(gap>0.f && n2>0.f && isfinite(n2))return __fdiv_rd(gap,__fsqrt_ru(n2));
 return 0.f;
}
__device__ float box_lower(Layout a,int f,const double* trial,float fraction=1.f,const double* frame=nullptr){
 if(!frame)frame=a.pose;
 I local[6][3];
 for(int t=0;t<6;++t){
  int v=a.tri[3*f+t%3];
  for(int j=0;j<3;++j){
   I x=point(0.f);
   for(int k=0;k<3;++k){
    I displacement=value(a.u[3*v+k]);
    if(t>=3)displacement=add(displacement,mul(point(fraction),sub(value(trial[3*v+k]),displacement)));
    I world=sub(add(value(a.X[3*v+k]),displacement),value(frame[9+k]));
    x=add(x,mul(value(frame[3*j+k]),world));
   }
   local[t][j]=x;
  }
 }
 // Any FP32 direction is valid. Its support and vertex projections use
 // outward rounding, so choosing an approximate normal cannot cause a false proof.
 float best=0.f;
 for(int candidate=0;candidate<10;++candidate){
  float n[3]={};
  if(candidate<3)n[candidate]=1.f;
  else{
   int vertex=(candidate-3)%6;
   for(int j=0;j<3;++j){
    float center=.5f*local[vertex][j].lo+.5f*local[vertex][j].hi;
    int kind=a.kind==tactile::CapsuleChain?tactile::Capsule:a.kind;
    if(kind==tactile::Box){float core=float(a.shape[3+j])-float(a.shape[2]);n[j]=center-fminf(core,fmaxf(-core,center));}
    else if(kind==tactile::Capsule && j==2)n[j]=center-fminf(float(a.shape[1]),fmaxf(-float(a.shape[1]),center));
    else n[j]=center;
   }
  }
  best=fmaxf(best,support_lower(a,local,n));
  // Each positive support-plane bound independently certifies the whole
  // convex sweep. Searching other normals cannot strengthen the yes/no
  // certificate required by CCD; geometry still receives a valid lower bound.
  if(best>0.f)return best;
 }

 if(best>0.f)return best;
 V points[6],core{},v{};
 for(int j=0;j<3;++j){
  core[j]=a.kind==tactile::Box?float(a.shape[3+j])-float(a.shape[2]):0.f;
  for(int t=0;t<6;++t)points[t][j]=.5f*local[t][j].lo+.5f*local[t][j].hi;
  v[j]=points[0][j];
 }
 DistanceSimplex simplex{};
 for(int iter=0;iter<16;++iter){
  float n[3]={v[0],v[1],v[2]};
  float bound=support_lower(a,local,n);
  if(bound>0.f)return bound;
  int vertex=0;
  for(int t=1;t<6;++t)if(dot(points[t],v)<dot(points[vertex],v))vertex=t;
  V next=points[vertex];
  int kind=a.kind==tactile::CapsuleChain?tactile::Capsule:a.kind;
  if(kind==tactile::Box)for(int j=0;j<3;++j)next[j]-=copysignf(core[j],v[j]);
  else if(kind==tactile::Capsule)next[2]-=copysignf(float(a.shape[1]),v[2]);
  else if(kind==tactile::Cylinder){
   float length=sqrtf(fmaf(v[0],v[0],v[1]*v[1]));
   if(length>0.f)for(int j=0;j<2;++j)next[j]-=(float(a.shape[0])-float(a.shape[2]))*v[j]/length;
   next[2]-=copysignf(float(a.shape[1])-float(a.shape[2]),v[2]);
  }

  bool duplicate=false;
  for(int t=0;t<simplex.size;++t){V d=minus(next,simplex.p[t]);duplicate|=dot(d,d)<1.e-18f;}
  if(duplicate || simplex.size==4)break;
  simplex.p[simplex.size++]=next;
  if(project_distance(simplex))break;
  v=simplex.nearest;
 }
 return 0.f;
}
__global__ void faces(Layout a,const double* trial,int* safe){
 int f=blockIdx.x*blockDim.x+threadIdx.x;
 if(f>=a.nface)return;
 safe[f]=0;
 if(a.kind==tactile::Mesh || a.kind==tactile::Plane || a.kind==tactile::CapsuleChain)return;
 if(box_lower(a,f,trial)>0.f){safe[f]=__float_as_int(1.f);return;}

}
__global__ void prefix_roots(Layout a,const double* trial,int* safe){
 int f=blockIdx.x,lane=threadIdx.x;
 if(f>=a.nface || a.kind==tactile::Mesh || a.kind==tactile::Plane || a.kind==tactile::CapsuleChain || safe[f])return;
 int feasible=0;
 if(!lane)feasible=box_lower(a,f,trial,0.f)>0.f;
 if(!__shfl_sync(0xffffffff,feasible,0))return;
 float lo=0.f,hi=1.f;
 for(int bits=0;bits<22;bits+=5){
  int divisions=bits==20?4:32;
  float step=(hi-lo)/divisions,t=fmaf(float(lane+1),step,lo);
  bool proved=lane<divisions-1 && box_lower(a,f,trial,t)>0.f;
  unsigned mask=__ballot_sync(0xffffffff,proved);
  int run=__ffs(~mask)-1;
  lo=fmaf(step,float(run),lo);hi=lo+step;
 }
 if(!lane && lo>1.e-4f)safe[f]=__float_as_int(lo);
}

__global__ void chain_prefix_roots(Layout a,const double* trial,int* safe){
 int f=blockIdx.x,lane=threadIdx.x;if(f>=a.nface)return;
 // The archived articulated chain has at most 30 links. Evaluate
 // all complete-sweep support certificates concurrently in one warp.
 // Only the unresolved links need the more expensive prefix search.
 int count=int(a.shape[6]);
 if(count<1 || count>32){if(!lane)safe[f]=0;return;}
 bool unresolved=lane<count && !(box_lower(a,f,trial,1.f,tactile::link_pose(a.shape,lane))>0.f);
 unsigned pending=__ballot_sync(0xffffffff,unresolved);
 float prefix=1.f;
 while(pending){
  int link=__ffs(pending)-1;pending&=pending-1;
  const double* frame=tactile::link_pose(a.shape,link);
  int initial=0;
  if(!lane && a.interval_ccd_roots)initial=box_lower(a,f,trial,0.f,frame)>0.f;
  if(!__shfl_sync(0xffffffff,initial,0)){if(!lane)safe[f]=0;return;}
  float lo=0.f,hi=1.f;
  for(int bits=0;bits<22;bits+=5){
   int divisions=bits==20?4:32;
   float step=(hi-lo)/divisions,t=fmaf(float(lane+1),step,lo);
   bool proved=lane<divisions-1 && box_lower(a,f,trial,t,frame)>0.f;
   int run=__ffs(~__ballot_sync(0xffffffff,proved))-1;
   lo=fmaf(step,float(run),lo);hi=lo+step;
  }
  prefix=fminf(prefix,lo);
 }
 if(!lane)safe[f]=prefix>1.e-4f?__float_as_int(prefix):0;
}

}

namespace ccd_interval32 {
__global__ void geometry_lower(Layout a,const double* old,double* lower){
 int f=blockIdx.x*blockDim.x+threadIdx.x;
 if(f>=a.nface)return;
 lower[f]=box_lower(a,f,old);
}
}

namespace ccd_interval32 {
__global__ void chain_geometry_lower(Layout a,const double* old,double* lower){
 int face=blockIdx.x,lane=threadIdx.x;if(face>=a.nface)return;
 float bound=INFINITY;
 if(lane<int(a.shape[6]))bound=box_lower(a,face,old,1.f,tactile::link_pose(a.shape,lane));
 for(int k=16;k;k/=2)bound=fminf(bound,__shfl_down_sync(0xffffffff,bound,k));
 if(!lane){
  lower[face]=bound;
  if(a.link_masks){a.link_masks[2*face]=~0u;a.link_masks[2*face+1]=~0u;}
 }
}
}

namespace ccd_interval32 {
__global__ void count_faces(Layout a){
 int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
 float prefix=i<a.nface?__int_as_float(a.ccd_face_safe[i]):0.f;
 unsigned full=__ballot_sync(0xffffffff,i<a.nface && prefix>=1.f);
 unsigned part=__ballot_sync(0xffffffff,i<a.nface && prefix>0.f && prefix<1.f);
 unsigned tail=__ballot_sync(0xffffffff,i<a.nface && !(prefix>0.f));
 if(!lane){atomicAdd(a.ccd_counts+0,(unsigned long long)__popc(full));
  atomicAdd(a.ccd_counts+1,(unsigned long long)__popc(part));
  atomicAdd(a.ccd_counts+2,(unsigned long long)__popc(tail));}
}
__global__ void count_tetrahedra(Layout a){
 int i=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
 unsigned safe=__ballot_sync(0xffffffff,i<a.nt && a.ccd_tet_safe[i]);
 unsigned tail=__ballot_sync(0xffffffff,i<a.nt && !a.ccd_tet_safe[i]);
 if(!lane){atomicAdd(a.ccd_counts+3,(unsigned long long)__popc(safe));
  atomicAdd(a.ccd_counts+4,(unsigned long long)__popc(tail));}
}
}
