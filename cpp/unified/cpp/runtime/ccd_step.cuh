#pragma once
#include "../contact/primitives.cuh"
#include "../contact/mesh_context.cuh"
#include "../contact/box_certificate.cuh"
#include "../contact/box_feature_gap.cuh"
#include "../contact/capsule_chain.cuh"
// Locate the first nonpositive determinant on a straight displacement path.
// Between adjacent derivative roots the determinant cubic is monotone.
#include "../contact/swept_distance.cuh"
#include "ccd_interval32.cuh"
namespace step_ccd {
using namespace tactile;
__device__ inline double det(V a,V b,V c){return dot(a,cross_axis(b,c));}
__device__ inline void limit(double* alpha,double hit){
 if(!(hit>0.))hit=0.;
 atomicMin(reinterpret_cast<unsigned long long*>(alpha),__double_as_longlong(.8*hit));
}
__global__ void clear(double* out){*out=1.;}
__global__ void tet_roots(Layout a,const double* trial,double* alpha){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=a.nt)return;
 if(a.ccd_tet_safe && a.ccd_tet_safe[e])return;
 V p[3],d[3];int base=a.tet[4*e];
 for(int j=0;j<3;++j){
  int idx=a.tet[4*e+1+j];
  for(int k=0;k<3;++k){
   p[j][k]=(a.X[3*idx+k]-a.X[3*base+k])+(a.u[3*idx+k]-a.u[3*base+k]);
   d[j][k]=(trial[3*idx+k]-a.u[3*idx+k])-(trial[3*base+k]-a.u[3*base+k]);
  }
 }
 double c0=det(p[0],p[1],p[2]),c1=det(d[0],p[1],p[2])+det(p[0],d[1],p[2])+det(p[0],p[1],d[2]);
 double c2=det(d[0],d[1],p[2])+det(d[0],p[1],d[2])+det(p[0],d[1],d[2]),c3=det(d[0],d[1],d[2]);
 if(!(c0>0.) || !isfinite(c0+c1+c2+c3)){limit(alpha,0.);return;}
 if(c0>fabs(c1)+fabs(c2)+fabs(c3))return;
 double breaks[3]={1.,1.,1.};double disc=c2*c2-3.*c3*c1;
 if(c3!=0. && disc>=0.){
  double q=-c2-copysign(sqrt(disc),c2);
  double u=q/(3.*c3),v=q!=0.?c1/q:u;
  breaks[0]=fmin(1.,fmax(0.,fmin(u,v)));breaks[1]=fmin(1.,fmax(0.,fmax(u,v)));
 }else if(c3==0. && c2!=0.)breaks[0]=fmin(1.,fmax(0.,-.5*c1/c2));
 double lo=0.;
 for(double hi:breaks){
  if(!(((c3*hi+c2)*hi+c1)*hi+c0>0.)){
   for(int i=0;i<32;i++){double t=.5*(lo+hi);if(((c3*t+c2)*t+c1)*t+c0>0.)lo=t;else hi=t;}
   limit(alpha,lo);return;
  }
  lo=hi;
 }
}
__device__ inline bool positive_sweep(Shape shape,V* p,const V* delta,double t,int face=-1){
 for(int j=0;j<3;++j)p[3+j]=plus(p[j],scale(delta[j],t));
 if(shape.kind==Mesh && face>=0){
  const auto* c=reinterpret_cast<const mesh::DeviceContext*>(static_cast<unsigned long long>(shape.half));
  if(mesh::cached_sweep_lower(c,face,p)>0.)return true;
  if(mesh::cached_sweep_candidates_lower(c,face,p,6,true)>0.)return true;
 }
 if(shape.kind==Box){
  double b=fast_box_bound(shape,p);
  if(b!=0.)return b>0.;
  int result=swept_round_class(shape,p);if(result)return result>0;
  if(complete_box_lower(shape,p)>0.)return true;
 }
 if(shape.kind==Capsule){
  if(capsule_fast_lower(shape,p,6)>0.)return true;
  int result=swept_round_class(shape,p);if(result)return result>0;
  // A vertex inside the capsule proves that the hull intersects it.
  for(int i=0;i<6;++i){V d=p[i];d[2]-=fmin(shape.half,fmax(-shape.half,d[2]));if(dot(d,d)<=shape.radius*shape.radius)return false;}
 }
 return hull_gap(shape,p,6,1.e-9,64).lo>0.;
}
// Distances are conservative bounds on the entire current triangle, in mm.
__device__ bool beyond_trial(Layout a,int f,const double* trial,const double* distances){
 if(!distances)return false;
 float travel2=0.f;
 for(int j=0;j<3;++j){
  int k=3*a.tri[3*f+j];float sum=0.f;
  for(int axis=0;axis<3;++axis){
   // Outward rounding encloses both signed displacement differences.
   double x=trial[k+axis],y=a.u[k+axis];
   float hi=__fsub_ru(__double2float_ru(x),__double2float_rd(y));
   float lo=__fsub_rd(__double2float_rd(x),__double2float_ru(y));
   float bound=fmaxf(fabsf(hi),fabsf(lo));
   sum=__fadd_ru(sum,__fmul_ru(bound,bound));
  }
  if(!isfinite(sum))return false;
  travel2=fmaxf(travel2,sum);
 }
 float limit=__fadd_ru(__double2float_ru(a.dh_mm),__fmul_ru(2.f,__fsqrt_ru(travel2)));
 return __double2float_rd(distances[f])>__fadd_ru(limit,1.000001e-9f);
}
__device__ bool interval_face_limit(Layout a,int face,double* alpha){
 if(!a.ccd_face_safe || !a.ccd_face_safe[face])return false;
 float prefix=__int_as_float(a.ccd_face_safe[face]);
 if(prefix<1.f){
  // The positive separating-plane proof covers every intermediate time.
  double bound=double(__fmul_rd(.8f,prefix));
  atomicMin((unsigned long long*)alpha,__double_as_longlong(bound));
 }
 return true;
}
__global__ void face_roots(Layout a,const double* trial,double* alpha,const double* distances){
 int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=a.nface)return;
 if(interval_face_limit(a,f,alpha))return;
 if(beyond_trial(a,f,trial,distances))return;
 Shape shape{a.kind,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
 const int count=a.kind==CapsuleChain?int(a.shape[6]):1;
 if(a.kind==CapsuleChain)shape.kind=Capsule;
 for(int link=0;link<count;++link){
  const double* frame=a.kind==CapsuleChain?link_pose(a.shape,link):a.pose;
  V p[6],delta[3];
  for(int j=0;j<3;++j){
   int v=a.tri[3*f+j];V x{},dx{};
   for(int k=0;k<3;++k){x[k]=a.X[3*v+k]+a.u[3*v+k];dx[k]=trial[3*v+k]-a.u[3*v+k];}
   p[j]=link_local(frame,x);delta[j]=link_vector(frame,dx);
  }
  if(a.kind==Plane){
   for(int j=0;j<3;++j)if(!(p[j][2]+delta[j][2]>0.))limit(alpha,p[j][2]/(-delta[j][2]));
   continue;
  }
  if(a.kind==Box){double exact=0.;
   if(flat_box_hit(shape,p,delta,exact)){if(exact<=1.)limit(alpha,exact);continue;}
  }
  if(positive_sweep(shape,p,delta,1.,f))continue;
  double lo=0.,hi=1.;
  for(int i=0;i<22;++i){double t=.5*(lo+hi);if(positive_sweep(shape,p,delta,t,f))lo=t;else hi=t;}
  limit(alpha,lo);
 }
}
// For a ball-contained sweep, distribute exact triangle certificates across
// lanes instead of repeating the whole candidate list for every time probe.
// distances>0 is the caller's independent exterior proof at the frozen t=0.
__device__ bool mesh_local_roots(Layout a,int f,V* p,const V* dx,double hi,double* alpha,const double* distances){
 const int lane=threadIdx.x;const auto*c=reinterpret_cast<const mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 mesh::Vec points[6];for(int j=0;j<3;j++)for(int k=0;k<3;k++){points[j][k]=p[j][k];points[j+3][k]=p[j][k]+hi*dx[j][k];}
 int covered=0;
 if(!lane && c && f<c->face_count && distances && distances[f]>0.){const auto&b=c->faces[f];covered=b.count>=0 && b.count<=c->candidate_capacity && mesh::candidate_ball_contains(b,points,6);}
 covered=__shfl_sync(~0u,covered,0);if(!covered)return false;
 double hit=INFINITY;const auto&b=c->faces[f];
 for(int k=lane;k<b.count;k+=32){int tid=c->candidates[size_t(f)*c->candidate_capacity+k];
  if(tid<0||tid>=c->mesh.nf){hit=0.;continue;}auto t=c->mesh.triangles[tid];mesh::Vec tri[3]={c->mesh.vertices[t.v[0]],c->mesh.vertices[t.v[1]],c->mesh.vertices[t.v[2]]};
  for(int j=0;j<3;j++)for(int d=0;d<3;d++)points[j+3][d]=p[j][d]+hi*dx[j][d];
  auto gap=mesh::hull_triangle(points,6,tri,96,1.e-300,true);if(gap.valid&&gap.lower>0.)continue;
  double lo=0.,upper=hi;
  for(int bit=0;bit<22;bit++){double x=.5*(lo+upper);for(int j=0;j<3;j++)for(int d=0;d<3;d++)points[j+3][d]=p[j][d]+x*dx[j][d];auto g=mesh::hull_triangle(points,6,tri,96,1.e-300,true);if(g.valid&&g.lower>0.)lo=x;else upper=x;}
  hit=fmin(hit,lo);
 }
 for(int offset=16;offset;offset/=2)hit=fmin(hit,__shfl_down_sync(~0u,hit,offset));
 if(!lane&&hit<INFINITY)limit(alpha,hit);return true;
}
// Mesh sweeps: complete local candidates first, BVH only on an unproved query.
__global__ void mesh_roots(Layout a,const double* trial,double* alpha,const double* distances){
 int f=blockIdx.x,lane=threadIdx.x;if(f>=a.nface)return;
 if(interval_face_limit(a,f,alpha)||beyond_trial(a,f,trial,distances))return;
 Shape shape{Mesh,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};V p[6],dx[3];
 for(int j=0;j<3;j++){int node=a.tri[3*f+j];V x{},d{};for(int k=0;k<3;k++){x[k]=a.X[3*node+k]+a.u[3*node+k];d[k]=trial[3*node+k]-a.u[3*node+k];}p[j]=link_local(a.pose,x);dx[j]=link_vector(a.pose,d);}
 // Pure IPC solves each face on its own interval. A concurrent minimum
 // is an output only: clipping a 22-bit search changes its rounding grid.
 double hi=1.;
 if(!a.mesh_pure_ipc){
  if(!lane)hi=fmin(1.,1.25*__longlong_as_double(atomicAdd((unsigned long long*)alpha,0ULL)));
  hi=__shfl_sync(~0u,hi,0);
 }
 if(mesh_local_roots(a,f,p,dx,hi,alpha,distances))return;
 int done=0;if(!lane)done=positive_sweep(shape,p,dx,hi,f);if(__shfl_sync(~0u,done,0))return;
 double lo=0.;
 for(int b=0;b<22;b+=5){
  if(!a.mesh_pure_ipc){
   double bound=1.;
   if(!lane)bound=fmin(1.,1.25*__longlong_as_double(atomicAdd((unsigned long long*)alpha,0ULL)));
   bound=__shfl_sync(~0u,bound,0);
   if(bound<=lo)return;
   hi=fmin(hi,bound);
  }
  if(mesh_local_roots(a,f,p,dx,hi,alpha,distances))return;
  int div=b==20?4:32;double step=(hi-lo)/div;bool safe=lane<div-1 && positive_sweep(shape,p,dx,lo+(lane+1)*step,f);int run=__ffs(~__ballot_sync(~0u,safe))-1;lo+=step*run;hi=lo+step;}
 if(!lane)limit(alpha,lo);
}
// Each face gets one warp. Prefixes are nested swept convex hulls.
__global__ void box_roots(Layout a,const double* trial,double* alpha,const double* distances){
 const int f=blockIdx.x,lane=threadIdx.x;
 if(f>=a.nface)return;
 if(interval_face_limit(a,f,alpha))return;
 if(beyond_trial(a,f,trial,distances))return;
 Shape box{Box,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
 V p[6],dx[3];
 for(int i=0;i<3;++i){
  int node=a.tri[3*f+i];V pos{},vel{};
  for(int k=0;k<3;++k){pos[k]=a.X[3*node+k]+a.u[3*node+k];vel[k]=trial[3*node+k]-a.u[3*node+k];}
  p[i]=link_local(a.pose,pos);dx[i]=link_vector(a.pose,vel);
 }
 // limit() stores 0.8 times first contact. Prune only after proving the
 // longer prefix alpha/0.8 safe, to preserve the existing safety margin.
 double hi=1.;
 if(!lane)hi=fmin(1.,1.25*__longlong_as_double(atomicAdd((unsigned long long*)alpha,0ULL)));
 hi=__shfl_sync(~0u,hi,0);
 bool separated=false;
 if(lane<3){
  auto g=sdf<DistanceNormal>(box,p[lane]);double bound=INFINITY;
  for(int j=0;j<3;++j)bound=fmin(bound,g.d+dot(g.n,minus(p[j],p[lane]))+fmin(0.,hi*dot(g.n,dx[j])));
  separated=bound>1.e-8;
 }
 if(__any_sync(~0u,separated))return;
 int done=0;
 if(!lane){
  double t=0.;
  if(flat_box_hit(box,p,dx,t)){if(t<=hi)limit(alpha,t);done=1;}
  else done=positive_sweep(box,p,dx,hi);
 }
 if(__shfl_sync(~0u,done,0))return;
 double lo=0.;
 for(int b=0;b<22;b+=5){
  int div=b==20?4:32;double step=(hi-lo)/div;
  bool safe=lane<div-1 && positive_sweep(box,p,dx,lo+(lane+1)*step);
  int run=__ffs(~__ballot_sync(~0u,safe))-1;lo+=step*run;hi=lo+step;
 }
 if(!lane)limit(alpha,lo);
}
// One entry per undecided face, even when every face reaches the rounded edge.
__device__ inline void box_path(Layout a,int face,const double* trial,V* p,V* dx){
 for(int j=0;j<3;++j){
  const int node=a.tri[3*face+j];V x{},du{};
  for(int k=0;k<3;++k){x[k]=a.X[3*node+k]+a.u[3*node+k];du[k]=trial[3*node+k]-a.u[3*node+k];}
  p[j]=link_local(a.pose,x);dx[j]=link_vector(a.pose,du);
 }
}
__global__ __launch_bounds__(128,11) void box_filter(Layout a,const double* trial,double* alpha,const double* gaps,int* queue){
 const int f=blockIdx.x*blockDim.x+threadIdx.x;
 if(f>=a.nface)return;
 if(interval_face_limit(a,f,alpha))return;
 if(beyond_trial(a,f,trial,gaps))return;
 Shape box{Box,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
 V p[3],dx[3];box_path(a,f,trial,p,dx);
 double hit=0.;
 if(flat_box_hit(box,p,dx,hit)){if(hit<=1.)limit(alpha,hit);return;}
 // Prove separation on the complete sweep, independently of other faces.
 for(int i=0;i<3;++i){
  auto g=sdf<DistanceNormal>(box,p[i]);bool separated=true;
  for(int j=0;j<3;++j)
   separated&=g.d+dot(g.n,minus(p[j],p[i]))+fmin(0.,dot(g.n,dx[j]))>1.e-8;
  if(separated)return;
 }
 queue[1+atomicAdd(queue,1)]=f;
}
__global__ __launch_bounds__(128,4) void box_finish(Layout a,const double* trial,double* alpha,const int* queue){
 const int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 for(int i=warp;i<queue[0];i+=gridDim.x*blockDim.x/32){
  Shape box{Box,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
  V p[6],dx[3];box_path(a,queue[1+i],trial,p,dx);
  double hi=1.;
  if(!lane)hi=fmin(1.,1.25*__longlong_as_double(atomicAdd((unsigned long long*)alpha,0ULL)));
  hi=__shfl_sync(~0u,hi,0);
  int safe_prefix=0;
  if(!lane)safe_prefix=positive_sweep(box,p,dx,hi);
  if(__shfl_sync(~0u,safe_prefix,0))continue;
  double lo=0.;
  for(int bits=0;bits<22;bits+=5){
   int div=bits==20?4:32;double stride=(hi-lo)/div;
   bool safe=lane<div-1 && positive_sweep(box,p,dx,lo+(lane+1)*stride);
   int count=__ffs(~__ballot_sync(~0u,safe))-1;
   lo+=count*stride;hi=lo+stride;
  }
  if(!lane)limit(alpha,lo);
 }
}
// The current nearest-link mask alone is not a valid CCD mask: a farther
// link can enter the sweep. Build a separate conservative mask for this trial.
template<bool parallel_roots>
__global__ void chain_roots(Layout a,const double* trial,double* alpha,const double* distances){
 int face=blockIdx.x,lane=threadIdx.x;if(face>=a.nface)return;
 if(interval_face_limit(a,face,alpha))return;
 if(beyond_trial(a,face,trial,distances))return;
 int count=int(a.shape[6]);V x[3],dx[3],mid{};double travel=0.,radius=0.;
 for(int j=0;j<3;++j){
  int node=a.tri[3*face+j];
  for(int k=0;k<3;++k){x[j][k]=a.X[3*node+k]+a.u[3*node+k];dx[j][k]=trial[3*node+k]-a.u[3*node+k];}
  mid=plus(mid,scale(x[j],1./3.));travel=fmax(travel,norm(dx[j]));
 }
 for(auto v:x)radius=fmax(radius,norm(minus(v,mid)));
 Shape cap{Capsule,a.shape[0],a.shape[1],0.,{}};
 bool hit=false;
 if(lane<count){
  V p=link_local(link_pose(a.shape,lane),mid);
  hit=!(sdf<DistanceNormal>(cap,p).d>radius+travel+1.e-8);
 }
 unsigned swept=__ballot_sync(~0u,hit);
 if constexpr(parallel_roots){
  // All lanes witness different prefixes of the same swept hull. Advance only
  // through the first consecutive run of proven-separated prefixes.
  while(swept){
   const int link=__ffs(swept)-1;swept&=swept-1;
   V points[6],ds[3];const double* frame=link_pose(a.shape,link);
   for(int i=0;i<3;++i){points[i]=link_local(frame,x[i]);ds[i]=link_vector(frame,dx[i]);}
   int full=0;
   if(lane==0)full=positive_sweep(cap,points,ds,1.);
   if(__shfl_sync(~0u,full,0))continue;
   double lo=0.,hi=1.;
   for(int bits=0;bits<22;bits+=5){
    const int divisions=bits==20?4:32;
    const double step=(hi-lo)/divisions;
    const bool safe=lane<divisions-1 && positive_sweep(cap,points,ds,lo+(lane+1)*step);
    unsigned valid=__ballot_sync(~0u,safe);
    int first_unknown=__ffs(~valid)-1;
    lo+=step*first_unknown;hi=lo+step;
   }
   if(lane==0)limit(alpha,lo);
  }
  return;
 }
 if(!(swept&(1u<<lane)))return;
 V points[6],ds[3];const double* frame=link_pose(a.shape,lane);
 for(int j=0;j<3;++j){points[j]=link_local(frame,x[j]);ds[j]=link_vector(frame,dx[j]);}
 // A stronger distance certificate than the bounding sphere. With convex
 // capsule SDF, each positive support-plane bound covers the whole triangle.
 bool separated=false;
 for(int j=0;j<3;++j){
  auto g=sdf<DistanceNormal>(cap,points[j]);double lower=g.d;
  for(int k=0;k<3;++k)lower=fmin(lower,g.d+dot(g.n,minus(points[k],points[j])));
  if(lower>travel+1.e-8){separated=true;break;}
 }
 if(separated || positive_sweep(cap,points,ds,1.))return;
 double lo=0.,hi=1.;
 for(int k=0;k<22;++k){double t=.5*(lo+hi);if(positive_sweep(cap,points,ds,t))lo=t;else hi=t;}
 limit(alpha,lo);
}
// An affine plane reaches its minimum on a triangle at a vertex.
__global__ void plane_roots(Layout a,const double* trial,double* alpha){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.surface_count)return;
 int node=a.surface_vertices[i];double gap=0.,delta=0.;
 for(int j=0;j<3;++j){
  int k=3*node+j;double normal=a.pose[6+j];
  gap=fma(normal,a.X[k]+a.u[k]-a.pose[9+j],gap);
  delta=fma(normal,trial[k]-a.u[k],delta);
 }
 if(!(gap>0.) || !isfinite(delta)){limit(alpha,0.);return;}
 if(!(gap+delta>0.))limit(alpha,gap/(-delta));
}
inline void contact(Layout a,const double* full_trial,double* alpha,cudaStream_t s,const double* distances=nullptr,int* queue=nullptr){
 if(a.ccd_face_safe){
  ccd_interval32::faces<<<(a.nface+127)/128,128,0,s>>>(a,full_trial,a.ccd_face_safe);
  if(a.kind==CapsuleChain)ccd_interval32::chain_prefix_roots<<<a.nface,32,0,s>>>(a,full_trial,a.ccd_face_safe);
  else if(a.interval_ccd_roots)ccd_interval32::prefix_roots<<<a.nface,32,0,s>>>(a,full_trial,a.ccd_face_safe);
  if(a.ccd_counts && a.kind!=Plane)ccd_interval32::count_faces<<<(a.nface+127)/128,128,0,s>>>(a);
 }
 if(a.kind==Box && queue){
  cudaMemsetAsync(queue,0,sizeof(int),s);
  box_filter<<<(a.nface+127)/128,128,0,s>>>(a,full_trial,alpha,distances,queue);
  box_finish<<<std::min(28,(a.nface+3)/4),128,0,s>>>(a,full_trial,alpha,queue);
 }else if(a.kind==CapsuleChain && a.chain_candidates){
  if(a.parallel_chain_roots)chain_roots<true><<<a.nface,32,0,s>>>(a,full_trial,alpha,distances);
  else chain_roots<false><<<a.nface,32,0,s>>>(a,full_trial,alpha,distances);
 }
 else if(a.kind==Box && std::getenv("TACTILE_BOX_WARP"))box_roots<<<a.nface,32,0,s>>>(a,full_trial,alpha,distances);
 else if(a.kind==Mesh)mesh_roots<<<a.nface,32,0,s>>>(a,full_trial,alpha,distances);
 else if(a.kind==Plane && a.surface_count)plane_roots<<<(a.surface_count+127)/128,128,0,s>>>(a,full_trial,alpha);
 else face_roots<<<(a.nface+63)/64,64,0,s>>>(a,full_trial,alpha,distances);
}
inline void evaluate(Layout a,const double* full_trial,double* alpha,cudaStream_t s,const double* distances=nullptr){
 clear<<<1,1,0,s>>>(alpha);
 if(a.ccd_tet_safe)ccd_interval32::tetrahedra<<<(a.nt+127)/128,128,0,s>>>(a,full_trial,a.ccd_tet_safe);
 if(a.ccd_counts)ccd_interval32::count_tetrahedra<<<(a.nt+127)/128,128,0,s>>>(a);
 tet_roots<<<(a.nt+127)/128,128,0,s>>>(a,full_trial,alpha);
 contact(a,full_trial,alpha,s,distances);
}

}
