#include "cpp/contact/mesh_pure_ipc.cuh"
#include <cstdio>
#include <climits>
#include "cpp/runtime/assembly_layout.cuh"
#include "cpp/contact/primitives.cuh"
#include "cpp/contact/friction_potential.cuh"
#include "cpp/contact/box_certificate.cuh"
#include "cpp/contact/capsule_chain.cuh"
#include "cpp/contact/fan_numeric32.cuh"
#include "cpp/contact/box_closest.cuh"
#include "cpp/contact/feature_family.cuh"
#include "cpp/contact/box_feature_gap.cuh"
#include "cpp/contact/sample32.cuh"
#include "cpp/contact/mesh_context.cuh"
#include "cpp/contact/mesh_exact_eval.cuh"
#include "cpp/contact/mesh_exact_first.cuh"
using namespace tactile;
// Geometry and the independent equilibrium witness retain their certification
// precision. Every derivative used as a search direction is formed in FP32.
template<class Output,class Gap,class Vec>
__device__ inline void contact_tangent32(Output* out,const double* pose,const Gap& g,
 Vec normal,Vec nf,Vec slip,Vec t,double ns,double phi,double psi,const Barrier& b,
 double load,double mu,bool active,bool friction_only,bool lag){
 if(!active && (mu==0. || load==0.)){
  for(int i=0;i<9;++i)out[i]=0.;
  return;
 }
 float H[9]={};
 if(!lag && active){
  for(int a=0;a<3;++a)for(int h=0;h<3;++h)
   for(int j=0;j<3;++j)for(int l=0;l<3;++l)
    H[3*a+h]=fmaf(float(pose[3*j+a])*float(g.H[3*j+l]),float(pose[3*l+h]),H[3*a+h]);
 }
 const float ph=float(phi),ps=float(psi),fr=float(mu),pressure=float(load),kn=float(b.kn);
 for(int j=0;j<3;++j){
  float hdot=0.f,tdot=0.f,v[3];
  if(!lag)for(int i=0;i<3;++i)hdot=fmaf(H[3*i+j],float(slip[i]),hdot);
  for(int i=0;i<3;++i){
   v[i]=float(i==j)-float(nf[i])*float(nf[j]);
   if(!lag)v[i]-=H[3*i+j]*float(ns)+float(nf[i])*hdot;
   tdot=fmaf(float(t[i]),v[i],tdot);
  }
  for(int a=0;a<3;++a){
   float val=0.f;
   if(active && !friction_only){
    val=kn*float(normal[a])*float(normal[j]);
    if(!lag)val-=float(b.pressure)*H[3*a+j];
   }
   if(!lag && active)val-=fr*(float(t[a])*ph)*kn*float(normal[j]);
   val+=fr*pressure*(v[a]*ph-float(t[a])*tdot*ps);
   out[3*a+j]=val;
  }
 }
}
// Surface quadrature in mm. Frame axes are rows of R, target-local from pad.
template<typename T> struct ContactPressure {T energy,load,stiffness;};
template<typename T> __device__ ContactPressure<T> local_barrier(T d,T area,T dh){
 if(!(d>T(0)))return {T(INFINITY),T(INFINITY),T(INFINITY)};
 if(d>=dh)return {};
 T t=d/dh,y=t-T(1),g=log(t),w=T(1000)*area;
 return {-w*dh*dh*y*y*g,w*dh*(T(2)*y*g+y*y/t),-w*(T(2)*g+T(4)*y/t-y*y/(t*t))};
}
template<typename T> __device__ void local_friction(T t2,T eps,bool persistent,T& energy,T& phi,T& psi){
 if(persistent){
  T x=sqrt(t2);
  if(x<eps){
   T inv=T(1)/eps;
   energy=t2*inv*(T(1)-x*inv/T(3));phi=(T(2)-x*inv)*inv;
   psi=x>T(1.e-30)?inv*inv/x:T(0);return;
  }
  phi=T(1)/x;psi=phi*phi*phi;energy=x-eps/T(3);return;
 }
 T ell=sqrt(t2+eps*eps);phi=T(1)/ell;psi=phi*phi*phi;energy=t2/(ell+eps);
}
template<typename Real=double>
__device__ void evaluate_sample(int k,int nq,int order,const int* tri,const double* X,const double* w,const double* area,const double* q,const double* old,const double* pose,const double* oldpose,int kind,const double* shape,double* force,double* tangent,double* scalars,double* point,double* friction,double* normals,const double* frozen,int lag,double mu,double eps,const double* anchor,double edge_threshold=.001,const unsigned* masks=nullptr,double dh=.005,const Jet* supplied_gap=nullptr,const Jet* supplied_search_gap=nullptr){
 if(k>=nq)return;int f=k/order,qp=k;
 Shape s{kind,shape[0],shape[1],shape[2],{{shape[3],shape[4],shape[5]}}};
 V pos{},before{},x{},xp{};
 for(int a=0;a<3;a++){int id=tri[3*f+a];for(int j=0;j<3;j++){double l=w[4*qp+a],ref=X[3*id+j];pos[j]+=l*(ref+q[3*id+j]);before[j]+=l*(ref+old[3*id+j]);}}
 if(kind==CapsuleChain){
  const int owner=chain_owner(shape,pos,false,masks?masks[2*f]:~0u);
  site_owners(shape)[k]=owner;
  pose=link_pose(shape,owner);oldpose=link_pose(shape,owner,true);s.kind=Capsule;
  // The reversible material slip is stored in the previous pad frame.
  // Its world-space continuity also covers transfers to the adjacent link.
  if(anchor && abs(chain_owner(shape,before,true,masks?masks[2*f+1]:~0u)-owner)<=1){
   for(int corner=0;corner<3;corner++)for(int j=0;j<3;j++)
    before[j]-=w[4*qp+corner]*anchor[3*tri[3*f+corner]+j];
  }
  anchor=nullptr;
 }
 for(int a=0;a<3;a++)for(int j=0;j<3;j++){x[a]+=pose[3*a+j]*(pos[j]-pose[9+j]);xp[a]+=oldpose[3*a+j]*(before[j]-oldpose[9+j]);}
 if(anchor){
  for(int corner=0;corner<3;corner++)for(int j=0;j<3;j++)
   xp[j]-=w[4*qp+corner]*anchor[3*tri[3*f+corner]+j];
 }
 if(kind==Plane && !(xp[2]>0. && xp[2]<dh))mu=0.;
 // At the closest feature normal IPC follows the true geometric minimum.
 // Its matching friction sample stays at a fixed material coordinate inside
 // each lagged solve, so its incremental work is integrable.
 int extra=k%order-(order-2*box_supports-box_aux);
 bool normal_only=kind==Box && extra>=0 && extra<box_supports;
 bool friction_only=kind==Box && extra>=box_supports && extra<2*box_supports;
 if(normal_only)mu=0.;
 auto g=supplied_gap?*supplied_gap:(normal_only||friction_only)?material_gap(s,x,extra%box_supports):sdf(s,x);double weight=w[qp*4+3];
 // Preserve witness coordinates, distance and current normals for the next
 // pressure relaxation. Outside support only a frozen friction load can act.
 if((kind==Box || (kind==Mesh && !reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(shape[1]))->linear_scan)) && g.d>=dh && (!lag || frozen[4*k+3]==0.)){
  for(int i=0;i<3;++i){
   double normal=0.;
   for(int j=0;j<3;++j)normal+=pose[3*j+i]*g.n[j];
   normals[4*k+i]=normal;
   point[3*k+i]=pos[i];force[3*k+i]=0.;friction[3*k+i]=0.;
  }
  normals[4*k+3]=0.;scalars[3*k]=g.d;scalars[3*k+1]=0.;scalars[3*k+2]=0.;
  for(int i=0;i<9;++i)tangent[9*k+i]=0.;
  return;
 }
 int primitive=extra>=0?extra%box_supports:box_supports;
 if((normal_only||friction_only) && primitive<box_edges){
  int v0=tri[3*f+primitive/12],v1=tri[3*f+(primitive/12+1)%3];V e{},e0{};
  for(int j=0;j<3;j++){
   e0[j]=X[3*v1+j]-X[3*v0+j];
   for(int i=0;i<3;i++)e[i]+=pose[3*i+j]*(e0[j]+q[3*v1+j]-q[3*v0+j]);
  }
  double derivative;weight*=edge_mollifier(e,(primitive%12)/4,dot(e0,e0),derivative,edge_threshold);
 }
 // Subtract reference-frame coordinates before narrowing to retain small gaps
 // and inter-frame increments during deep compression.
 const auto b=local_barrier(Real(g.d),Real(area[f])*Real(weight),Real(dh));
 scalars[3*k]=g.d;scalars[3*k+1]=friction_only?Real(0):b.energy;scalars[3*k+2]=b.load;
 V normal{},nf{},slip{},t{};
 Real ns=0,load=lag?Real(frozen[4*k+3]):b.load;
 for(int a=0;a<3;++a){
  Real n=0,ds=0;
  for(int j=0;j<3;++j){
   n+=Real(pose[3*j+a])*Real(g.n[j]);ds+=Real(pose[3*j+a])*Real(x[j]-xp[j]);
  }
  point[3*k+a]=pos[a];normals[4*k+a]=normal[a]=n;slip[a]=ds;
  nf[a]=lag?Real(frozen[4*k+a]):n;ns+=Real(nf[a])*ds;
 }
 normals[4*k+3]=b.load;Real t2=0;
 for(int a=0;a<3;++a){Real ts=Real(slip[a])-Real(nf[a])*ns;t[a]=ts;t2+=ts*ts;}
 Real energy,phi,psi;local_friction(t2,Real(eps),anchor || kind==CapsuleChain,energy,phi,psi);
 bool active=g.d>0 && g.d<dh;if(!active && !lag)load=0;
 if(lag)scalars[3*k+1]=Real(scalars[3*k+1])+Real(mu)*load*energy;
 for(int a=0;a<3;++a){
  Real ft=-load*Real(mu)*phi*Real(t[a]);friction[3*k+a]=ft;
  force[3*k+a]=(active && !friction_only?b.load*Real(normal[a]):Real(0))+ft;
 }
 Barrier jet{double(b.energy),double(b.load),double(b.stiffness)};
 contact_tangent32(tangent+9*k,pose,supplied_search_gap?*supplied_search_gap:g,normal,nf,slip,t,ns,phi,psi,jet,load,mu,active,friction_only,lag!=0);

}

// Static material quadrature; independent target features occupy separate
// slots. One complete candidate list is built per skin face, never per sample.
constexpr int MeshListOverflow = 3;
__device__ inline void latch_capacity(const tactile::mesh::DeviceContext* c,int face,int reason){
 if(c->first_overflow)atomicMin(c->first_overflow,(static_cast<unsigned long long>(face)<<8)|reason);
}
extern "C" __global__ void mesh_build_caches(Layout a){
 using namespace tactile::mesh;
 int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=a.nface)return;
 auto* context=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 if(face==0 && context->pure_large_count)*context->pure_large_count=0;
  Vec posed[3]{};
  for(int c=0;c<3;++c){
   int node=a.tri[3*face+c];
   for(int j=0;j<3;++j)for(int axis=0;axis<3;++axis)
    posed[c][j]+=a.pose[3*j+axis]*(a.X[3*node+axis]+a.u[3*node+axis]-a.pose[9+axis]);
  }
  auto cached=build_face_cache(context->mesh,posed,a.dh_mm,context->candidates+size_t(face)*context->candidate_capacity,context->vertex_body ? context->candidate_capacity : min(context->candidate_capacity,FaceCandidates),context->faces+face);
  if(cached.overflow)latch_capacity(context,face,2);
  // A rejected line-search trial must not clear a contact-list overflow.
  if(!context->pure_ipc && context->failure[face]==MeshListOverflow){
   cached.valid=false;
   cached.overflow=true;
  }
  context->faces[face]=cached;
  context->failure[face]=cached.overflow && !context->pure_ipc?MeshListOverflow:(cached.valid?0:1);

}
extern "C" __global__ void mesh_samples_certified(Layout a,const double* frozen){
 using namespace tactile::mesh;
 int face=blockIdx.x;if(face>=a.nface)return;
 auto* context=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 __shared__ FaceCache cached;__shared__ int pair_total,pair_max,pair_overflow;
 if(!threadIdx.x){
  cached=context->faces[face];pair_total=pair_max=0;
  pair_overflow=cached.overflow?1:0;
 }
 __syncthreads();
 int base=a.order/PairSlots;
 for(int site=threadIdx.x;site<base;site+=blockDim.x){
  int first=face*a.order+site*PairSlots;Vec point{};
  for(int c=0;c<3;++c)for(int j=0;j<3;++j)
   point[j]+=a.weights[4*first+c]*cached.face[c][j];
  ContactPair contacts[PairSlots];
  double b0=a.weights[4*first],b1=a.weights[4*first+1],b2=a.weights[4*first+2];
  bool bary_ok=b0>=0. && b1>=0. && b2>=0. && fabs((b0+b1+b2)-1.)<=1.e-12;
  // Mesh-only provenance: point was just formed from these current face vertices.
  // Invalid barycentrics fall back to the original geometric projection check.
  auto pairs=(bary_ok && !context->linear_scan && cached.valid)?
   contact_pairs(context->mesh,point,context->candidates+size_t(face)*context->candidate_capacity,cached.count,cached.dh,contacts,PairSlots):
   cached_pairs(context->mesh,cached,context->candidates+size_t(face)*context->candidate_capacity,point,contacts,PairSlots);
  if(!pairs.valid)atomicExch(context->failure+face,2);
  atomicAdd(&pair_total,pairs.count);atomicMax(&pair_max,pairs.count);if(pairs.overflow){latch_capacity(context,face,1);atomicAdd(&pair_overflow,1);}
  for(int slot=0;slot<PairSlots;++slot){
   int k=first+slot;tactile::Jet gap{};
   if(!pairs.valid){gap.d=-INFINITY;}
   else if(slot<pairs.count){
    auto g=contacts[slot].gap;gap.d=g.d;
    for(int j=0;j<3;++j)gap.n[j]=g.n[j];
    for(int j=0;j<9;++j)gap.H[j]=g.H[j];
   }else gap.d=a.dh_mm;
   tactile::Jet search_gap=gap;
   // Feature-correct virtual curvature cap: keep face H=0 and preserve the
   // edge projector I-ee^T-nn^T. Only the search tangent changes; d,n,
   // physical force, friction residual and CCD use the original surface.
   if(context->cap_curvature && gap.d>0. && gap.d<a.dh_mm)
    for(int j=0;j<9;++j)search_gap.H[j]*=gap.d/a.dh_mm;
   evaluate_sample(k,a.nface*a.order,a.order,a.tri,a.X,a.weights,a.area,a.u,a.previous,a.pose,a.previous_pose,
    a.kind,a.shape,a.force,a.hessian,a.scalars,a.point,a.friction,a.normals,frozen,frozen!=nullptr,
    a.mu,a.friction_eps_mm,a.anchor_offset,a.edge_threshold,nullptr,a.dh_mm,&gap,&search_gap);
   if(a.force32)for(int j=0;j<3;++j)a.force32[3*k+j]=float(a.force[3*k+j]);
   if(a.hessian32)for(int j=0;j<9;++j)a.hessian32[9*k+j]=float(a.hessian[9*k+j]);
  }
 }
 __syncthreads();if(!threadIdx.x){context->pair_stats[3*face]=pair_total;context->pair_stats[3*face+1]=pair_max;context->pair_stats[3*face+2]=pair_overflow;
  if(pair_overflow && !context->pure_ipc)context->failure[face]=MeshListOverflow;
 }
}
struct FaceKinematics32 {float point[9],previous[9],anchor[9];};
template<bool physical_only=false>
__device__ __forceinline__ void evaluate_contact32(const Layout& a,int k,const double* frozen,const FaceKinematics32* cache=nullptr,float* physical=nullptr){
 using sample32::Vec;
 int f=k/a.order,slot=k%a.order-(a.order-91);
 bool normal=a.kind==Box && slot>=0 && slot<44,friction=a.kind==Box && slot>=44 && slot<88;
 int feat=(normal || friction)?slot%44:-1;
 float wt[3],area=float(a.area[f]),dh=float(a.dh_mm),weight=float(a.weights[4*k+3]);
 Vec p{},old{},anchor{};
 for(int c=0;c<3;++c){
  wt[c]=float(a.weights[4*k+c]);int v=a.tri[3*f+c];
  for(int j=0;j<3;++j){
   if(cache){
    p[j]=fmaf(wt[c],cache->point[3*c+j],p[j]);old[j]=fmaf(wt[c],cache->previous[3*c+j],old[j]);
    if(a.anchor_offset)anchor[j]=fmaf(wt[c],cache->anchor[3*c+j],anchor[j]);
   }else{
    float X=float(a.X[3*v+j]);p[j]=fmaf(wt[c],X+float(a.u[3*v+j]),p[j]);
    old[j]=fmaf(wt[c],X+float(a.previous[3*v+j]),old[j]);
    if(a.anchor_offset)anchor[j]=fmaf(wt[c],float(a.anchor_offset[3*v+j]),anchor[j]);
   }
  }
 }
 const double* pose=a.pose;const double* last=a.previous_pose;
 if(a.kind==CapsuleChain){
  int link=sample32::owner(a.shape,p,false,a.link_masks?a.link_masks[2*f]:~0u);
  site_owners(a.shape)[k]=link;
  pose=link_pose(a.shape,link);last=link_pose(a.shape,link,true);
  if(a.anchor_offset && abs(sample32::owner(a.shape,old,true,a.link_masks?a.link_masks[2*f+1]:~0u)-link)<=1)
   for(int j=0;j<3;++j)old[j]-=anchor[j];
 }
 Vec x{},xp{};
 for(int i=0;i<3;++i){
  for(int j=0;j<3;++j){
   x[i]=fmaf(float(pose[3*i+j]),p[j]-float(pose[9+j]),x[i]);
   xp[i]=fmaf(float(last[3*i+j]),old[j]-float(last[9+j]),xp[i]);}
  if(a.kind!=CapsuleChain && a.anchor_offset)xp[i]-=anchor[i];
 }
 auto g=sample32::distance(a.kind,a.shape,x,feat);
 if constexpr(physical_only){
  if(!(g.d<dh) || weight==0.f){for(int j=0;j<9;++j)physical[9*k+j]=0.f;return;}
 }
 if(a.skip_air_points && g.d>=dh && !frozen){
  // Keep point/normal witnesses valid for a later pressure freeze. The
  // barrier and every one of its derivatives vanish outside its support.
  for(int j=0;j<3;++j){
   float value=0.f;
   for(int i=0;i<3;++i)value=fmaf(float(pose[3*i+j]),g.n[i],value);
   a.normals[4*k+j]=value;a.point[3*k+j]=p[j];
   a.force32[3*k+j]=0.f;a.friction[3*k+j]=0.;
  }
  for(int j=0;j<9;++j)a.hessian32[9*k+j]=0.f;
  a.scalars[3*k]=g.d;a.scalars[3*k+1]=a.scalars[3*k+2]=0.;a.normals[4*k+3]=0.;
  return;
 }
 if(feat>=0 && feat<36){Vec e{};int v=a.tri[3*f+feat/12],w=a.tri[3*f+(feat/12+1)%3];float rest2=0,cross2=0;
  for(int j=0;j<3;++j){float r=float(a.X[3*w+j])-float(a.X[3*v+j]);rest2=fmaf(r,r,rest2);
   for(int i=0;i<3;++i)e[i]=fmaf(float(pose[3*i+j]),r+float(a.u[3*w+j])-float(a.u[3*v+j]),e[i]);}
  for(int j=0;j<3;++j)if(j!=(feat%12)/4)cross2=fmaf(e[j],e[j],cross2);
  float threshold=float(a.edge_threshold)*rest2;if(cross2<threshold){float t=cross2/threshold;weight*=t*(2.f-t);}
 }
 auto b=local_barrier(g.d,area*weight,dh);
 float mu=normal?0.f:float(a.mu);
 Vec n{},nf{},slip{},t{};float ns=0,t2=0;
 for(int i=0;i<3;++i){
  for(int j=0;j<3;++j){n[i]=fmaf(float(pose[3*j+i]),g.n[j],n[i]);slip[i]=fmaf(float(pose[3*j+i]),x[j]-xp[j],slip[i]);}
  nf[i]=frozen?float(frozen[4*k+i]):n[i];ns=fmaf(nf[i],slip[i],ns);
  if constexpr(!physical_only){a.normals[4*k+i]=n[i];a.point[3*k+i]=p[i];}
 }
 for(int i=0;i<3;++i){t[i]=fmaf(-nf[i],ns,slip[i]);t2=fmaf(t[i],t[i],t2);}
 float value,phi,psi;local_friction(t2,float(a.friction_eps_mm),a.anchor_offset||a.kind==CapsuleChain,value,phi,psi);
 bool active=g.d>0 && g.d<dh;
 float load=frozen?float(frozen[4*k+3]):active?b.load:0.f;
 if constexpr(physical_only){
  // Pull back the convex slip potential with fixed pressure and normal.
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
   const float tangent=phi*(float(i==j)-nf[i]*nf[j])-psi*t[i]*t[j];
   physical[9*k+3*i+j]=(friction?0.f:b.stiffness*n[i]*n[j])+mu*load*tangent;
  }
  return;
 }
 a.normals[4*k+3]=b.load;a.scalars[3*k]=g.d;a.scalars[3*k+1]=(friction?0.f:b.energy)+(frozen?mu*load*value:0.f);a.scalars[3*k+2]=b.load;
 for(int j=0;j<3;++j){float ft=-mu*load*phi*t[j];a.friction[3*k+j]=ft;a.force32[3*k+j]=(active&&!friction?b.load*n[j]:0.f)+ft;}
 Barrier jet{b.energy,b.load,b.stiffness};
 contact_tangent32(a.hessian32+9*k,pose,g,n,nf,slip,t,ns,phi,psi,jet,load,mu,active,friction,frozen!=nullptr);
}
extern "C" __global__ void samples(int nq,int order,const int* tri,const double* X,const double* w,const double* area,const double* q,const double* old,const double* pose,const double* oldpose,int kind,const double* shape,double* force,double* tangent,double* scalars,double* point,double* friction,double* normals,const double* frozen,int lag,double mu,double eps,const double* anchor){
 evaluate_sample(blockIdx.x*blockDim.x+threadIdx.x,nq,order,tri,X,w,area,q,old,pose,oldpose,kind,shape,force,tangent,scalars,point,friction,normals,frozen,lag,mu,eps,anchor);
}
// Pack the pose-dependent rigid contributions once per solve. Subtracting
// world translations here keeps micrometre gaps representable in local FP32.
// Split a double state into a truncated FP32 high word and an FP32 tail.
// Linear combinations below use FP32; a two-part displacement difference
// preserves sub-ulp changes on top of millimetres of compression.
__device__ float plane_displacement_increment(double x,double y){
 auto tail=[](double v){
  unsigned long long bits=__double_as_longlong(v);
  unsigned low=unsigned(bits)&0x1fffffffu;
  int exponent=int((bits>>52)&0x7ff);
  if(exponent<897)return 0.f;
  float rem=ldexpf(float(low),exponent-1075);
  return bits>>63?-rem:rem;
 };
 return (__double2float_rz(x)-__double2float_rz(y))+(tail(x)-tail(y));
}
extern "C" __global__ void plane_reference_pose(Layout a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.surface_count)return;
 int v=a.surface_vertices[i];float* ref=a.plane_samples+28*i+23;
 for(int axis=0;axis<3;++axis){
  double now=0.,before=0.;
  for(int j=0;j<3;++j){
   double x=a.X[3*v+j]+a.previous[3*v+j];
   now+=a.pose[3*axis+j]*(x-a.pose[9+j]);
   before+=a.previous_pose[3*axis+j]*(x-a.previous_pose[9+j]);
  }
  ref[axis]=float(now-before);
  if(axis==2){ref[3]=float(now);ref[4]=float(before);}
 }
}
__device__ inline void plane_vertex_physics(Layout a,const double* frozen){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.surface_count)return;
 int v=a.surface_vertices[i];float* dst=a.plane_samples+28*i;const float* ref=dst+23;
 float gap=ref[3],old=ref[4],delta[3],n[3],t[3],du[3];
 for(int k=0;k<3;++k)du[k]=plane_displacement_increment(a.u[3*v+k],a.previous[3*v+k]);
 for(int j=0;j<3;++j){
  n[j]=float(a.pose[6+j]);gap=fmaf(n[j],du[j],gap);
  float ds=ref[j];for(int k=0;k<3;++k)ds=fmaf(float(a.pose[3*j+k]),du[k],ds);
  delta[j]=ds;
 }
 float mu=old>0.f && old<float(a.dh_mm)?float(a.mu):0.f;
 auto b=local_barrier(gap,1.f,float(a.dh_mm));float t2=0.f;
 // In plane-local coordinates the tangential displacement has zero z.
 for(int j=0;j<3;++j){t[j]=fmaf(float(a.pose[j]),delta[0],float(a.pose[3+j])*delta[1]);t2=fmaf(t[j],t[j],t2);}
 float energy,phi,psi;local_friction(t2,float(a.friction_eps_mm),false,energy,phi,psi);
 for(int j=0;j<3;++j){
  float friction_load=frozen?float(frozen[4*i+3]):b.load;
  float ft=-friction_load*mu*phi*t[j];dst[j]=fmaf(b.load,n[j],ft);dst[15+j]=ft;
  for(int k=0;k<3;++k)dst[3+3*j+k]=b.stiffness*(n[j]-(frozen?0.f:a.plane_coupling)*mu*phi*t[j])*n[k]
       +mu*friction_load*((float(j==k)-n[j]*n[k])*phi-t[j]*t[k]*psi);
 }
 dst[12]=gap;dst[13]=b.energy+(frozen?mu*float(frozen[4*i+3])*energy:0.f);dst[14]=b.load;
}
extern "C" __global__ void plane_vertex_sample(Layout a){plane_vertex_physics(a,nullptr);}
extern "C" __global__ void plane_lagged_sample(Layout a,const double* frozen){plane_vertex_physics(a,frozen);}
extern "C" __global__ void plane_face_outputs(Layout a){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=3*a.nface)return;
 int v=a.tri[k];const float* src=a.plane_samples+28*a.surface_index[k];
 float w=float(a.area[k/3])/3.f;
 for(int j=0;j<3;++j){
  a.force[3*k+j]=w*src[j];a.friction[3*k+j]=w*src[15+j];
  a.point[3*k+j]=a.X[3*v+j]+a.u[3*v+j];
  a.normals[4*k+j]=float(a.pose[6+j]);
 }
 for(int j=0;j<9;++j)a.hessian[9*k+j]=w*src[3+j];
 a.scalars[3*k]=src[12];a.scalars[3*k+1]=w*src[13];
 a.scalars[3*k+2]=a.normals[4*k+3]=w*src[14];
}
extern "C" __global__ void classify_chain_faces(Layout a,const double* bounds,int* inactive){
 int f=blockIdx.x*128+threadIdx.x;if(f<a.nface)inactive[f]=bounds[f]>a.dh_mm+1.e-9;
}
extern "C" __global__ void classify_box_faces(Layout a,int* inactive){
 const int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=a.nface)return;
 bool history=false;
 if(a.anchor_offset)for(int v=0;v<3;++v)for(int i=0;i<3;++i)
  history|=a.anchor_offset[3*a.tri[3*face+v]+i]!=0.;
 inactive[face]=!history && a.certified_gaps[face]>a.dh_mm;
}
// Only the captured FP32 trial reads this layout. Independent certificates
// and frozen-load subproblems use the fully materialized physical samples.
extern "C" __global__ void physical_contact_sites(Layout a,float* sites){
 int f=blockIdx.x;
 if(a.inactive_faces && a.inactive_faces[f])return;
 for(int j=threadIdx.x;j<a.order;j+=blockDim.x){
  int feature=j-(a.order-91);
  if(a.feature_bits && feature>=0 && feature<88 && !(a.feature_bits[f]&(1ull<<(feature%44))))continue;
  evaluate_contact32<true>(a,f*a.order+j,nullptr,nullptr,sites);
 }
}
extern "C" __global__ void compact_samples32(Layout a,const double* frozen){
 const int face=blockIdx.x;if(a.inactive_faces && a.inactive_faces[face])return;
 __shared__ FaceKinematics32 cache;
 if(threadIdx.x<9){
  int corner=threadIdx.x/3,j=threadIdx.x%3,idx=3*a.tri[3*face+corner]+j;
  float x=float(a.X[idx]);cache.point[threadIdx.x]=x+float(a.u[idx]);
  cache.previous[threadIdx.x]=x+float(a.previous[idx]);
  cache.anchor[threadIdx.x]=a.anchor_offset?float(a.anchor_offset[idx]):0.f;
 }
 __syncthreads();
 for(int j=threadIdx.x;j<a.order;j+=blockDim.x){
  int slot=j-(a.order-91);
  if(!frozen && a.feature_bits && slot>=0 && slot<88 && !(a.feature_bits[face]&(1ull<<(slot%44))))continue;
  evaluate_contact32(a,face*a.order+j,frozen,&cache);
 }
}
extern "C" __global__ void box_samples_certified(Layout a,const double* frozen){
 const int face=blockIdx.x;
 const bool inactive=a.inactive_faces && a.inactive_faces[face];
 for(int j=threadIdx.x;j<a.order;j+=blockDim.x){
  const int k=face*a.order+j;
  int extra=j-(a.order-2*box_supports-box_aux);
  bool feature=extra>=0 && extra<2*box_supports;
  bool discard=a.feature_bits && feature && !frozen && !(a.feature_bits[face]&(1ull<<(extra%box_supports)));
  if((inactive || discard) && a.skip_air_writes && a.fast_witness && !frozen)continue;
  if((inactive || discard) && a.fast_witness && a.element_offsets && !frozen){
   // A subsequent derivative must see no active gap; pressure relaxation and
   // its potential may still inspect the scalar and normal-load markers.
   // Nodal gather and tangent reduction mask these sites. Publication uses
   // the independently assembled terminal witness, including wrench and Hall.
   a.scalars[3*k]=a.dh_mm;a.scalars[3*k+1]=0.;a.scalars[3*k+2]=0.;
   a.normals[4*k+3]=0.;
   continue;
  }
  if(inactive || discard){
   // No traction on the entire sweep. These buffers are also read at commit.
   for(int i=0;i<3;++i)a.force[3*k+i]=a.point[3*k+i]=a.friction[3*k+i]=0.;
   for(int i=0;i<9;++i)a.hessian[9*k+i]=0.;
   for(int i=0;i<4;++i)a.normals[4*k+i]=0.;
   a.scalars[3*k]=inactive?a.certified_gaps[face]:a.dh_mm;
   a.scalars[3*k+1]=a.scalars[3*k+2]=0.;
  }else{
   if(a.fast_witness && a.force32 && (!frozen || a.graph_lag32)){evaluate_contact32(a,k,frozen);}
   else if(a.fast_witness){
    evaluate_sample<float>(k,a.nface*a.order,a.order,a.tri,a.X,a.weights,a.area,a.u,
    a.previous,a.pose,a.previous_pose,a.kind,a.shape,a.force,a.hessian,a.scalars,
    a.point,a.friction,a.normals,frozen,frozen!=nullptr,a.mu,a.friction_eps_mm,a.kind==Plane?nullptr:a.anchor_offset,a.edge_threshold,a.link_masks,a.dh_mm);
   }else{
    evaluate_sample(k,a.nface*a.order,a.order,a.tri,a.X,a.weights,a.area,a.u,
    a.previous,a.pose,a.previous_pose,a.kind,a.shape,a.force,a.hessian,a.scalars,
    a.point,a.friction,a.normals,frozen,frozen!=nullptr,a.mu,a.friction_eps_mm,a.kind==Plane?nullptr:a.anchor_offset,a.edge_threshold,a.link_masks,a.dh_mm);
   }
  }
 }
}
// The distance to a finite segment is 1-Lipschitz. A segment whose centre
// distance exceeds the best by two triangle radii cannot own any quadrature
// site on this face. Old and trial configurations have independent masks.
extern "C" __global__ void chain_face_bounds(Layout a,const double* old,double* gaps,bool prefiltered){
 if(prefiltered && gaps[blockIdx.x]>0.)return;
 const int f=blockIdx.x,lane=threadIdx.x;
 const int links=int(a.shape[6]);
 double lower=INFINITY;
 V vertex[3],previous[3];
 for(int i=0;i<3;++i){
  const int v=a.tri[3*f+i];
  for(int j=0;j<3;++j){
   vertex[i][j]=a.X[3*v+j]+a.u[3*v+j];
   previous[i][j]=a.X[3*v+j]+a.previous[3*v+j];
  }
 }
 for(int prior=0;prior<2;++prior){
  const V* pts=prior?previous:vertex;
  V center=scale(plus(plus(pts[0],pts[1]),pts[2]),1./3.);
  double radius=0.;
  for(int i=0;i<3;++i)radius=fmax(radius,norm(minus(pts[i],center)));
  double dist=INFINITY;
  if(lane<links){
   V local=link_local(link_pose(a.shape,lane,prior!=0),center);
   local[2]-=fmin(a.shape[1],fmax(-a.shape[1],local[2]));
   dist=norm(local);
  }
  double best=dist;
  for(int k=16;k>0;k>>=1)best=fmin(best,__shfl_xor_sync(0xffffffff,best,k));
  const unsigned mask=__ballot_sync(0xffffffff,lane<links && dist<=best+2.*radius+1.e-6);
  if(!lane)a.link_masks[2*f+prior]=mask;
 }
 if(lane<links){
  V points[6];V lo{{INFINITY,INFINITY,INFINITY}},hi{{-INFINITY,-INFINITY,-INFINITY}};
  bool valid=true;
  for(int j=0;j<6;++j){
   const int v=a.tri[3*f+j%3];V x=vertex[j%3];
   if(j<3)for(int k=0;k<3;++k)x[k]=a.X[3*v+k]+old[3*v+k];
   points[j]=link_local(link_pose(a.shape,lane),x);
   for(int k=0;k<3;++k){double z=points[j][k];valid&=isfinite(z);lo[k]=fmin(lo[k],z);hi[k]=fmax(hi[k],z);}
  }
  Shape cap{Capsule,a.shape[0],a.shape[1],0.,{}};
  double axis=-INFINITY;
  for(int k=0;k<3;++k)axis=fmax(axis,fmax(lo[k],-hi[k])-cap.radius-(k==2?cap.half:0.));
  if(!valid)lower=-INFINITY;
  else if(axis>1.e-9)lower=axis-1.e-10;
  else{
   lower=capsule_fast_lower(cap,points,6);
   // For a near-contact face retain the historical full-accuracy gap certificate.
   if(!(lower>a.dh_mm))lower=hull_gap(cap,points,6,1.e-9,64).lo;
  }
 }
 for(int k=16;k;k>>=1)lower=fmin(lower,__shfl_xor_sync(0xffffffff,lower,k));
 if(!lane)gaps[f]=lower;
}
extern "C" __global__ void geometry_bounds(int count,const int*tri,const double*X,const double*q,const double*old,const double*pose,int kind,const double*shape,double*lb,bool prefiltered=false){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=count)return;if(prefiltered && lb[t]>0.)return;Shape s{kind,shape[0],shape[1],shape[2],{{shape[3],shape[4],shape[5]}}};V points[6]={};
 if(kind==CapsuleChain){
  s.kind=Capsule;double lower=INFINITY;
  for(int link=0;link<int(shape[6]);++link){
   const double* frame=link_pose(shape,link);
   double lo[3]={INFINITY,INFINITY,INFINITY},hi[3]={-INFINITY,-INFINITY,-INFINITY};
   for(int j=0;j<6;++j){
    int v=tri[3*t+j%3];V p{};
    for(int c=0;c<3;++c)p[c]=X[3*v+c]+(j<3?old:q)[3*v+c];
    points[j]=link_local(frame,p);
    for(int c=0;c<3;++c){double val=points[j][c];if(!isfinite(val)){lb[t]=-INFINITY;return;}
     lo[c]=fmin(lo[c],val);hi[c]=fmax(hi[c],val);}
   }
   double axis=-INFINITY;
   for(int c=0;c<3;++c)axis=fmax(axis,fmax(lo[c],-hi[c])-s.radius-(c==2?s.half:0.));
   double g=axis>1.e-9?axis-1.e-10:hull_gap(s,points,6,1.e-9,64).lo;
   lower=fmin(lower,g);
  }
  lb[t]=lower;return;
 }
 for(int j=0;j<6;j++){int id=tri[3*t+j%3];for(int i=0;i<3;i++)for(int a=0;a<3;a++)points[j][i]+=pose[3*i+a]*(X[3*id+a]+(j<3?old:q)[3*id+a]-pose[9+a]);}
 if(kind==Mesh){
  const auto* c=reinterpret_cast<const mesh::DeviceContext*>(static_cast<unsigned long long>(s.half));
  double proof=mesh::cached_sweep_lower(c,t,points);
  if(!(proof>0.))proof=mesh::cached_sweep_candidates_lower(c,t,points);
  if(proof>0.){lb[t]=proof;return;}
 }
 // The plane distance is affine on the swept hull. Its minimum is attained
 // at one of the six end vertices, including during a Newton trial.
 if(kind==Plane){
  double gap=INFINITY;
  for(int v=0;v<6;v++){
   if(!isfinite(points[v][2])){lb[t]=-INFINITY;return;}
   gap=fmin(gap,points[v][2]);
  }
  lb[t]=gap;return;
 }
 if(kind==Box){
  for(int v=0;v<6;v++)for(int axis=0;axis<3;axis++)if(!isfinite(points[v][axis])){lb[t]=-INFINITY;return;}
  const double candidate=fast_box_bound(s,points);
  if(candidate!=0.){lb[t]=candidate;return;}
  double proof=complete_box_lower(s,points);if(proof>0){lb[t]=proof;return;}
 }
 lb[t]=hull_gap(s,points,6,1e-9,64).lo;
}
// Objective Kelvin-Voigt dissipation using the last committed right Cauchy-Green tensor.
// P_v = eta/dt F(C-C_old); dP includes strain and geometric terms.
template<bool Jacobian> __device__ __forceinline__ void viscous_element(int n,const int*T,const double*G,const double*vol,const double*X,const double*old,const int*mat,double eta_dt,double*r,double*K,double*ve){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=n)return;
 if(mat[e]!=0 || eta_dt==0.){
  ve[e]=0.;for(int k=0;k<12;++k)r[12*e+k]=0.;
  if constexpr(Jacobian)for(int k=0;k<144;++k)K[144*e+k]=0.;
  return;
 }
 double F[9]={},B[9]={},C[9]={},FF[9]={},P[9]={};
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){F[3*i+j]=B[3*i+j]=(i==j);for(int a=0;a<4;a++){int id=T[4*e+a];F[3*i+j]+=X[3*id+i]*G[12*e+3*a+j];B[3*i+j]+=old[3*id+i]*G[12*e+3*a+j];}}
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int p=0;p<3;p++){C[3*i+j]+=F[3*p+i]*F[3*p+j]-B[3*p+i]*B[3*p+j];if constexpr(Jacobian)FF[3*i+j]+=F[3*i+p]*F[3*j+p];}
 for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int p=0;p<3;p++)P[3*i+j]+=F[3*i+p]*C[3*p+j];
 double a0=(mat[e]==0?eta_dt:0)*vol[e];double ss=0;for(int a=0;a<9;a++)ss+=C[a]*C[a];ve[e]=.25*a0*ss;for(int a=0;a<4;a++)for(int i=0;i<3;i++){double v=0;for(int j=0;j<3;j++)v+=P[3*i+j]*G[12*e+a*3+j];r[12*e+3*a+i]=a0*v;
 if constexpr(Jacobian)for(int b=0;b<4;b++)for(int h=0;h<3;h++){v=0;for(int j=0;j<3;j++)for(int l=0;l<3;l++)
 v+=G[12*e+3*a+j]*G[12*e+3*b+l]*((i==h?C[3*l+j]:0)+F[3*i+l]*F[3*h+j]+(j==l?FF[3*i+h]:0));K[144*e+(a*4+b)*9+3*i+h]=a0*v;}}
}
extern "C" __global__ void viscosity(int n,const int*T,const double*G,const double*vol,const double*X,const double*old,const int*mat,double eta_dt,double*r,double*K,int jac,double*ve){
 if(jac)viscous_element<true>(n,T,G,vol,X,old,mat,eta_dt,r,K,ve);
 else viscous_element<false>(n,T,G,vol,X,old,mat,eta_dt,r,K,ve);
}
extern "C" __global__ void viscous_residual(int n,const int*T,const double*G,const double*vol,const double*X,const double*old,const int*mat,double eta_dt,double*r,double*K,double*ve){viscous_element<false>(n,T,G,vol,X,old,mat,eta_dt,r,K,ve);}
// Locate a material quadrature vertex close to the local minimum of signed distance.
// Redistribute the face's area by a three-way barycentric fan around that vertex.
template<class S,class Vector> __device__ Vector minimize_fan_numeric(const S& s,const Vector* p){
 using Real=decltype(dot(p[0],p[0]));
  Vector best={{Real(1.)/3,Real(1.)/3,Real(1.)/3}}, x=scale(plus(plus(p[0],p[1]),p[2]),Real(1.)/3);Real d=distance_normal(s,x).d;
  for(int a=0;a<3;a++){int b=(a+1)%3;Vector v=minus(p[b],p[a]);
   Real t=shape_line_min(s,p[a],v,32);Vector y=plus(p[a],scale(v,t));Real gap=distance_normal(s,y).d;
   if(gap<d){x=y;d=gap;best=Vector{};best[a]=1-t;best[b]=t;}
  }
  for(int k=0;k<32;k++){auto g=distance_normal(s,x);int a=0;for(int b=1;b<3;b++)if(dot(g.n,p[b])<dot(g.n,p[a]))a=b;
   Vector v=minus(p[a],x);if(dot(g.n,v)>-Real(1e-11))break;
   Real t=shape_line_min(s,x,v,24);best=scale(best,1-t);best[a]+=t;x=plus(x,scale(v,t));
  }
  if(s.kind==Box && d<Real(.05))best=closest_box_bary(s,p,best);
 return best;
}
__device__ V minimize_fan(const Shape& s,const V* p){return minimize_fan_numeric(s,p);}
__device__ void write_fan(int face,int nr,int kind,const double* rule,double* dst,const double* center,int lane,int width,bool low){
int count=3*nr+(kind==Box?2*box_supports+box_aux:0);
 // A supplemental feature uses the vertex weight of one material subtriangle.
 for(int k=lane;k<count;k+=width){
  double* out=dst+4*(size_t(face)*count+k);
  if(kind==Box && k>=count-box_aux){
   for(int j=0;j<3;j++)out[j]=(k==count-box_aux+j);
   out[3]=0.;continue;
  }
  if(k>=3*nr){
   for(int j=0;j<3;j++)out[j]=center[j];
   out[3]=rule[3];continue;
  }
  int a=k/nr,b=(a+1)%3,c=(a+2)%3;const double* w=rule+4*(k%nr);
  if(low){
   // Positive vertex rule on four equal subtriangles. Preserve feature weights.
   int idx=k%nr;
   constexpr double weights[6][4]={{0,0,1,1./12},{0,.5,.5,.25},{0,1,0,1./12},
    {.5,0,.5,.25},{.5,.5,0,.25},{1,0,0,1./12}};
   if(idx>=6){for(int j=0;j<3;++j)out[j]=center[j];out[3]=0.;continue;}
   const double* v=weights[idx];
   for(int j=0;j<3;++j)out[j]=center[j]*v[0]+(j==b?v[1]:0)+(j==c?v[2]:0);
   out[3]=center[a]*v[3];continue;
  }
  for(int j=0;j<3;j++)out[j]=center[j]*w[0]+(j==b?w[1]:0)+(j==c?w[2]:0);
  out[3]=center[a]*w[3];
 }
}
// Precompute the original posed triangle once. A far face may enter contact
// during a Newton step. On first possible entry its rule is materialized from
// exactly this seed, preserving the baseline contact quadrature and history.
enum {FanState=0,FanPoints=1,FanShape=10,FanCenter=17,FanWords=20};
__device__ Shape fan_shape(int kind,const double* shape){
 return {kind==CapsuleChain?Capsule:kind,shape[0],shape[1],shape[2],{{shape[3],shape[4],shape[5]}}};
}
// Conservative classification in box-local coordinates. A triangle can only
// use the low rule if at most one axis reaches the rounded edge neighbourhood.
__device__ bool flat_box_face(const double* slot,double band){
 if(!slot || band==0.)return false;
 if(band==-1.)return true; // all faces retain the low fan with high-order feature slots
 const bool invert=band<0.;if(invert)band=-band-2.;
 int near_axes=0;
 for(int axis=0;axis<3;++axis){
  double coord=0.;
  for(int vertex=0;vertex<3;++vertex)coord=fmax(coord,fabs(slot[FanPoints+3*vertex+axis]));
  near_axes+=coord>=slot[FanShape+3+axis]-slot[FanShape+2]-band;
 }
 return invert?near_axes>1:near_axes<=1;
}
extern "C" __global__ __launch_bounds__(128) void fan_rule_cache(int nf,int nr,const int* tri,const double* X,const double* q,const double* pose,int kind,const double* shape,const double* rule,double* dst,double* cache,double dh,double band){
 const int warp=threadIdx.x/32,lane=threadIdx.x%32;
 int face=blockIdx.x*(blockDim.x/32)+warp;if(face>=nf)return;
 __shared__ double centers[4][3];double* center=centers[warp];
 if(!lane){
  if(kind==CapsuleChain){
   V mid{};for(int c=0;c<3;++c)for(int j=0;j<3;++j){int v=tri[3*face+j];mid[c]+=(X[3*v+c]+q[3*v+c])/3.;}
   pose=link_pose(shape,chain_owner(shape,mid));
  }
  Shape obj=fan_shape(kind,shape);V p[3]={};
  for(int a=0;a<3;++a){int id=tri[3*face+a];for(int j=0;j<3;++j)for(int k=0;k<3;++k)p[a][j]+=pose[3*j+k]*(X[id*3+k]+q[id*3+k]-pose[9+k]);}
  V b{{1./3,1./3,1./3}};
  if(cache){
   double* slot=cache+FanWords*face;bool same=slot[FanState]==1.;
   for(int i=0;i<9;++i){double v=p[i/3][i%3];same&=slot[FanPoints+i]==v;slot[FanPoints+i]=v;}
   for(int i=0;i<6;++i){same&=slot[FanShape+i]==shape[i];slot[FanShape+i]=shape[i];}
   same&=slot[FanShape+6]==obj.kind;slot[FanShape+6]=obj.kind;
   if(same){for(int j=0;j<3;++j)b[j]=slot[FanCenter+j];}
   else{
    V mid=scale(plus(plus(p[0],p[1]),p[2]),1./3.);
    double radius=0.;for(int i=0;i<3;++i)radius=fmax(radius,norm(minus(p[i],mid)));
    bool far=sdf<DistanceNormal>(obj,mid).d>radius+dh+1.e-9;
    slot[FanState]=far?0.:1.;if(!far)b=minimize_fan(obj,p);
   }
   for(int j=0;j<3;++j)slot[FanCenter+j]=b[j];
  }else b=minimize_fan(obj,p);
  for(int j=0;j<3;++j)center[j]=b[j];
 }
 __syncwarp();write_fan(face,nr,kind,rule,dst,center,lane,32,kind==Box && nr>=6 && flat_box_face(cache?cache+FanWords*face:nullptr,band));
}
extern "C" __global__ void realize_fan(Layout a,const double* swept,bool frozen){
 int face=blockIdx.x;double* slot=a.fan_seed_cache+FanWords*face;
 // Stage shared decision before any lane can modify the persistent flag.
 __shared__ int needed;__shared__ double center[3];
 if(!threadIdx.x)needed=slot[FanState]==0. && (frozen || !(swept[face]>a.dh_mm+1.e-9));
 __syncthreads();if(!needed)return;
 if(!threadIdx.x){
  V p[3];for(int i=0;i<9;++i)p[i/3][i%3]=slot[FanPoints+i];
  V b=minimize_fan(fan_shape(a.kind,slot+FanShape),p);
  for(int j=0;j<3;++j)center[j]=slot[FanCenter+j]=b[j];slot[FanState]=1.;
 }
 __syncthreads();write_fan(face,a.fan_nrule,a.kind,a.fan_base,const_cast<double*>(a.weights),center,threadIdx.x,blockDim.x,a.kind==Box && a.fan_nrule>=6 && flat_box_face(slot,a.fan_edge_band));
}
// Each finite feature has its own normal slot and a material friction slot.
// Skip the expensive feature calculation only when the entire face is
// certified outside barrier support by the Lipschitz bound on signed distance.
extern "C" __global__ void refresh_box_point(int n,int order,const int* tri,const double* X,const double* u,const double* pose,const double* shape,double* weights,bool fixed_friction){
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 int face=index/box_supports,id=index%box_supports;
 if(face>=n)return;
 Shape s{Box,0,0,shape[2],{{shape[3],shape[4],shape[5]}}};
 V p[3]{},mid{};
 for(int k=0;k<3;k++){
  int node=tri[3*face+k];
  for(int j=0;j<3;j++)for(int h=0;h<3;h++)
   p[k][j]+=pose[3*j+h]*(X[3*node+h]+u[3*node+h]-pose[9+h]);
  mid=plus(mid,scale(p[k],1./3.));
 }
 double radius=0.;
 for(int k=0;k<3;k++)radius=fmax(radius,norm(minus(p[k],mid)));
 if(sdf<DistanceNormal>(s,mid).d>radius+.005)return;
 {
  const V b=material_support(s,p,id);
  double* site=weights+4*(size_t(face+1)*order-2*box_supports-box_aux+id);
  for(int j=0;j<3;j++){
   site[j]=b[j];
   if(!fixed_friction)site[4*box_supports+j]=b[j];
  }
 }
}

// One block shares each triangle across its 44 possible finite features.
__device__ void refresh_face_impl(int n,int order,const int* tri,const double* X,
 const double* u,const double* pose,const double* shape,double* weights,bool fixed_friction,double dh=.005,unsigned long long* mask=nullptr){
 const int face=blockIdx.x,id=threadIdx.x;
 if(face>=n)return;
 Shape box{Box,0,0,shape[2],{{shape[3],shape[4],shape[5]}}};
 __shared__ V vertices[3];
 __shared__ bool active;
 if(id<3){
  const int node=tri[3*face+id];V position{};
  for(int j=0;j<3;++j)for(int h=0;h<3;++h)
   position[j]+=pose[3*j+h]*(X[3*node+h]+u[3*node+h]-pose[9+h]);
  vertices[id]=position;
 }
 __syncthreads();
 if(id==0){
  V center{};
  for(int k=0;k<3;++k)center=plus(center,scale(vertices[k],1./3.));
  double radius=0.;
  for(int k=0;k<3;++k)radius=fmax(radius,norm(minus(vertices[k],center)));
  active=!(sdf<DistanceNormal>(box,center).d>radius+dh);
 }
 __syncthreads();
 if(mask){
  // Lower distance between the triangle AABB and the finite core feature.
  // A separating gap clears both of its quadrature slots for this evaluation.
  bool hit=active && id<box_supports;
  if(hit && !fixed_friction){
   int axis=-1;V core=id<box_edges?core_line(box,id,axis):box_corner(box,id-box_edges);
   double distance2=0.;
   for(int j=0;j<3;++j){
    double low=fmin(vertices[0][j],fmin(vertices[1][j],vertices[2][j]));
    double high=fmax(vertices[0][j],fmax(vertices[1][j],vertices[2][j]));
    double a=j==axis?-(box.ext[j]-box.edge):core[j],b=j==axis?-a:core[j];
    double gap=fmax(0.,fmax(a-high,low-b));distance2=fma(gap,gap,distance2);
   }
   double radius=box.edge+dh+1.e-9;hit=distance2<=radius*radius;
  }
  unsigned word=__ballot_sync(~0u,hit);
  __shared__ unsigned low_word;
  if(id==0)low_word=word;__syncthreads();
  if(id==32)mask[face]=low_word|(static_cast<unsigned long long>(word)<<32);
  if(!hit)return;
 }else if(!active || id>=box_supports)return;
 V bary=material_support(box,vertices,id);
 double* site=weights+4*(size_t(face+1)*order-2*box_supports-box_aux+id);
 for(int j=0;j<3;++j){
  site[j]=bary[j];
  if(!fixed_friction)site[4*box_supports+j]=bary[j];
 }
}

extern "C" __global__ void refresh_box_face(int n,int order,const int* tri,const double* X,
 const double* u,const double* pose,const double* shape,double* weights,bool fixed_friction){refresh_face_impl(n,order,tri,X,u,pose,shape,weights,fixed_friction);}
extern "C" __global__ void refresh_active_box_faces(Layout a){
 if(a.inactive_faces && a.inactive_faces[blockIdx.x]){if(threadIdx.x==0 && a.feature_bits)a.feature_bits[blockIdx.x]=0;return;}
 refresh_face_impl(a.nface,a.order,a.tri,a.X,a.u,a.pose,a.shape,const_cast<double*>(a.weights),a.lagged,a.dh_mm,a.feature_bits);
}
// Each parallel-edge mollifier also exerts a work-conjugate pair at the
// material edge endpoints. Dedicated zero-measure vertex slots send that pair
// through the identical nodal and rigid-body wrench reductions.
template<class Output>
__device__ void orientation_impl(int count,int order,const int* tri,
 const double* X,const double* q,const double* pose,const double* weights,const double* area,
 const double* scalar,Output* force,double edge_threshold=.001,double dh=.005,const unsigned long long* feature_bits=nullptr){
 int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=3*count)return;
 int face=idx/3,vertex=idx%3,start=(face+1)*order-2*box_supports-box_aux;
 V reaction{};
 for(int id=0;id<box_edges;id++){
  if(feature_bits && !(feature_bits[face]&(1ull<<id)))continue;
  int i=id/12,j=(i+1)%3;if(vertex!=i && vertex!=j)continue;
  int k=start+id;double gap=scalar[3*k];if(!(gap>0.) || gap>=dh)continue;
  int a=tri[3*face+i],b=tri[3*face+j],axis=(id%12)/4;V e{},rest{};
  for(int h=0;h<3;h++){rest[h]=X[3*b+h]-X[3*a+h];
   for(int l=0;l<3;l++)e[l]+=pose[3*l+h]*(rest[h]+q[3*b+h]-q[3*a+h]);}
  double dm;edge_mollifier(e,axis,dot(rest,rest),dm,edge_threshold);if(dm==0.)continue;
  double sign=vertex==i?1.:-1.,energy=barrier(gap,area[face]*weights[4*k+3],dh).energy;
  for(int l=0;l<3;l++)if(l!=axis)reaction[l]+=2.*sign*energy*dm*e[l];
 }
 int k=(face+1)*order-box_aux+vertex;
 for(int j=0;j<3;j++)for(int i=0;i<3;i++)force[3*k+j]+=pose[3*i+j]*reaction[i];
}

extern "C" __global__ void edge_orientation_forces(int count,int order,const int* tri,
 const double* X,const double* q,const double* pose,const double* weights,const double* area,
 const double* scalar,double* force){orientation_impl(count,order,tri,X,q,pose,weights,area,scalar,force);}
__device__ inline void orientation32(const Layout& a,int face,int vertex){
 const int start=(face+1)*a.order-91;float reaction[3]{};
 for(int id=0;id<36;++id){
  int i=id/12,j=(i+1)%3;if(vertex!=i && vertex!=j)continue;
  if(a.feature_bits && !(a.feature_bits[face]&(1ull<<id)))continue;
  int k=start+id;float gap=float(a.scalars[3*k]);if(!(gap>0.f) || gap>=float(a.dh_mm))continue;
  int v=a.tri[3*face+i],w=a.tri[3*face+j],axis=(id%12)/4;
  float e[3]{},rest2=0.f,cross2=0.f;
  for(int h=0;h<3;++h){
   float r=float(a.X[3*w+h])-float(a.X[3*v+h]);rest2=fmaf(r,r,rest2);
   float dx=r+float(a.u[3*w+h])-float(a.u[3*v+h]);
   for(int l=0;l<3;++l)e[l]=fmaf(float(a.pose[3*l+h]),dx,e[l]);
  }
  for(int l=0;l<3;++l)if(l!=axis)cross2=fmaf(e[l],e[l],cross2);
  float limit=float(a.edge_threshold)*rest2;if(!(cross2<limit))continue;
  float derivative=2.f*(1.f-cross2/limit)/limit;
  float energy=local_barrier(gap,float(a.area[face])*float(a.weights[4*k+3]),float(a.dh_mm)).energy;
  for(int l=0;l<3;++l)if(l!=axis)reaction[l]=fmaf((vertex==i?2.f:-2.f)*energy*derivative,e[l],reaction[l]);
 }
 int k=(face+1)*a.order-3+vertex;
 for(int j=0;j<3;++j)for(int i=0;i<3;++i)a.force32[3*k+j]=fmaf(float(a.pose[3*i+j]),reaction[i],a.force32[3*k+j]);
}
extern "C" __global__ void active_orientation32(Layout a){
 int index=blockIdx.x*blockDim.x+threadIdx.x,face=index/3;
 if(face>=a.nface || (a.inactive_faces && a.inactive_faces[face]))return;
 orientation32(a,face,index%3);
}
extern "C" __global__ void active_orientation(Layout a){
 int face=(blockIdx.x*blockDim.x+threadIdx.x)/3;
 if(face>=a.nface || (a.inactive_faces && a.inactive_faces[face]))return;
 if(a.fast_witness && a.force32 && (!a.lagged || a.graph_lag32))orientation32(a,face,(blockIdx.x*blockDim.x+threadIdx.x)%3);
 else orientation_impl(a.nface,a.order,a.tri,a.X,a.u,a.pose,a.weights,a.area,a.scalars,a.force,a.edge_threshold,a.dh_mm,a.lagged?nullptr:a.feature_bits);
}

// Fully materialize every fan from its original posed triangle in FP32.
// This uses the same minimizer as the FP64 reference and needs no lazy
// geometry recomputation during a Newton trial.
__device__ void write_fan32(int face,int nr,int kind,const double* rule,double* dst,
 const float* center,int lane,bool low){
 int count=3*nr+(kind==Box?2*box_supports+box_aux:0);
 for(int k=lane;k<count;k+=32){
  double* out=dst+4*(size_t(face)*count+k);
  if(kind==Box && k>=count-box_aux){
   for(int j=0;j<3;++j)out[j]=float(k==count-box_aux+j);
   out[3]=0.f;continue;
  }
  if(k>=3*nr){
   for(int j=0;j<3;++j)out[j]=center[j];
   out[3]=float(rule[3]);continue;
  }
  int a=k/nr,b=(a+1)%3,c=(a+2)%3;float w[4];
  if(low){
   constexpr float vertex[6][4]={{0,0,1,1.f/12},{0,.5f,.5f,.25f},{0,1,0,1.f/12},
    {.5f,0,.5f,.25f},{.5f,.5f,0,.25f},{1,0,0,1.f/12}};
   int index=k%nr;
   if(index>=6){for(int j=0;j<3;++j)out[j]=center[j];out[3]=0.f;continue;}
   for(int j=0;j<4;++j)w[j]=vertex[index][j];
  }else for(int j=0;j<4;++j)w[j]=float(rule[4*(k%nr)+j]);
  for(int j=0;j<3;++j)out[j]=fmaf(center[j],w[0],(j==b?w[1]:0.f)+(j==c?w[2]:0.f));
  out[3]=center[a]*w[3];
 }
}
__device__ bool flat_box_face32(const double* slot,float band){
 if(!slot || band==0.f)return false;
 if(band==-1.f)return true;
 bool invert=band<0.f;if(invert)band=-band-2.f;
 int near=0;
 for(int j=0;j<3;++j){
  float coord=0.f;
  for(int vertex=0;vertex<3;++vertex)coord=fmaxf(coord,fabsf(float(slot[FanPoints+3*vertex+j])));
  near+=coord>=float(slot[FanShape+3+j])-float(slot[FanShape+2])-band;
 }
 return invert?near>1:near<=1;
}
extern "C" __global__ void fan_rule_cache32(int nf,int nr,const int* tri,const double* X,
 const double* q,const double* pose,int kind,const double* shape,const double* rule,
 double* dst,double* cache,double dh,double band){
 int warp=threadIdx.x/32,lane=threadIdx.x%32;
 int face=blockIdx.x*4+warp;if(face>=nf)return;
 __shared__ float centers[4][3];
 if(!lane){
  if(kind==CapsuleChain){
   sample32::Vec mid{};
   for(int c=0;c<3;++c)for(int j=0;j<3;++j){
    int v=tri[3*face+j];mid[c]+=(float(X[3*v+c])+float(q[3*v+c]))/3.f;
   }
   pose=link_pose(shape,sample32::owner(shape,mid,false,~0u));
  }
  Shape32 obj{kind==CapsuleChain?Capsule:kind,float(shape[0]),float(shape[1]),float(shape[2]),
   {{float(shape[3]),float(shape[4]),float(shape[5])}}};
  V32 points[3]={};
  for(int a=0;a<3;++a){
   int id=tri[3*face+a];
   for(int j=0;j<3;++j)for(int k=0;k<3;++k)
    points[a][j]=fmaf(float(pose[3*j+k]),float(X[3*id+k])+float(q[3*id+k])-float(pose[9+k]),points[a][j]);
  }
  float* center=centers[warp];V32 bary{};
  double* slot=cache?cache+FanWords*face:nullptr;bool same=slot && float(slot[FanState])==1.f;
  if(slot){
   for(int i=0;i<9;++i){float v=points[i/3][i%3];same&=float(slot[FanPoints+i])==v;slot[FanPoints+i]=v;}
   for(int i=0;i<6;++i){float v=float(shape[i]);same&=float(slot[FanShape+i])==v;slot[FanShape+i]=v;}
   same&=int(slot[FanShape+6])==obj.kind;slot[FanShape+6]=obj.kind;
  }
  if(same)for(int j=0;j<3;++j)bary[j]=float(slot[FanCenter+j]);
  else bary=minimize_fan_numeric(obj,points);
  for(int j=0;j<3;++j){center[j]=bary[j];if(slot)slot[FanCenter+j]=bary[j];}
  if(slot)slot[FanState]=1.f;
 }
 __syncwarp();
 bool low=kind==Box && nr>=6 && flat_box_face32(cache?cache+FanWords*face:nullptr,float(band));
 write_fan32(face,nr,kind,rule,dst,centers[warp],lane,low);
}

extern "C" __global__ void refresh_active_box_faces32(Layout a){
 int face=blockIdx.x,id=threadIdx.x;
 if(a.inactive_faces && a.inactive_faces[face]){
  if(!id && a.feature_bits)a.feature_bits[face]=0;
  return;
 }
 __shared__ V32 vertices[3];
 if(id<3){
  int node=a.tri[3*face+id];V32 position{};
  for(int j=0;j<3;++j)for(int k=0;k<3;++k)
   position[j]=fmaf(float(a.pose[3*j+k]),float(a.X[3*node+k])+float(a.u[3*node+k])-float(a.pose[9+k]),position[j]);
  vertices[id]=position;
 }
 __syncthreads();
 if(!id && a.feature_bits)a.feature_bits[face]=(1ull<<box_supports)-1;
 if(id>=box_supports)return;
 Shape32 box{Box,0.f,0.f,float(a.shape[2]),{{float(a.shape[3]),float(a.shape[4]),float(a.shape[5])}}};
 V32 bary=material_support(box,vertices,id);
 double* site=const_cast<double*>(a.weights)+4*(size_t(face+1)*a.order-2*box_supports-box_aux+id);
 for(int j=0;j<3;++j){
  site[j]=bary[j];
  if(!a.lagged)site[4*box_supports+j]=bary[j];
 }
}

#include "cpp/contact/mesh_pure_search.cuh"
// Pure residual: deterministic shared hash/sort, one warp per skin face.
template<int Slots> __device__ bool pure_hash_insert(unsigned long long* table,unsigned long long key,int&slot){
 unsigned i=unsigned((key^(key>>33))*0xff51afd7ed558ccdull)&(Slots-1);
 for(int probe=0;probe<Slots;probe++,i=(i+1)&(Slots-1)){
  auto old=atomicCAS(table+i,~0ull,key);if(old==~0ull||old==key){slot=int(i);return true;}
 }return false;
}
template<int Slots> __device__ void pure_residual_warp(Layout a,int f){
 using namespace tactile::mesh;int lane=threadIdx.x;if(f>=a.nface)return;
 auto*c=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 if constexpr(Slots==512){if(!c->pure_large_faces[f])return;}
 if constexpr(Slots==64){if(!lane)c->pure_large_faces[f]=0;}
 __shared__ unsigned long long vertex[Slots],edge[Slots],fv[Slots];__shared__ double edgearea[Slots];__shared__ int bad,nv,ne,nfv;
 auto cache=c->faces[f];
 if(lane==0){bad=0;nv=ne=nfv=0;}__syncwarp();
 for(int i=lane;i<Slots;i+=32){vertex[i]=edge[i]=fv[i]=~0ull;edgearea[i]=INFINITY;}
 for(int i=lane;i<9;i+=32)c->prim_nodal[9*f+i]=0.;
 if(lane<6)c->prim_wrench[6*f+lane]=0.;if(!lane)c->prim_energy[f]=0.;
 __syncwarp();
 if(*c->prim_fatal_face!=INT_MAX||!cache.valid||cache.overflow){
  if(!lane){if(cache.overflow){atomicMin(c->prim_fatal_face,f);c->failure[f]=3;}c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}
  return;
 }
 if(cache.count==0 && (!a.mesh_pure_lag || c->prim_fric_count[f]==0)){
  if(!lane){c->pure_counts[3*f]=c->pure_counts[3*f+1]=c->pure_counts[3*f+2]=0;}return;
 }
 const Vec*skin=cache.face;
 for(int i=lane;i<cache.count;i+=32){
  int tid=c->candidates[size_t(f)*c->candidate_capacity+i];auto t=c->mesh.triangles[tid];Vec obj[3]={c->mesh.vertices[t.v[0]],c->mesh.vertices[t.v[1]],c->mesh.vertices[t.v[2]]};
  for(int j=0;j<3;j++){
   int slot=0;auto q=closest_triangle(obj[j],skin[0],skin[1],skin[2]);
   if(q.squared<a.dh_mm*a.dh_mm&&!pure_hash_insert<Slots>(vertex,(unsigned long long)t.v[j],slot))atomicExch(&bad,1);
   q=closest_triangle(skin[j],obj[0],obj[1],obj[2]);
   if(q.squared<a.dh_mm*a.dh_mm&&!pure_hash_insert<Slots>(fv,3ull*tid+j,slot))atomicExch(&bad,1);
   bool near=false;for(int k=0;k<3;k++)near|=exact::segment_squared(skin[k],skin[(k+1)%3],obj[j],obj[(j+1)%3])<a.dh_mm*a.dh_mm;
   if(near){
    if(!pure_hash_insert<Slots>(edge,exact::edge_key(t.v[j],t.v[(j+1)%3]),slot))atomicExch(&bad,1);
    else atomicMin((unsigned long long*)(edgearea+slot),__double_as_longlong(c->edge_area[c->mesh.edge_key[3*tid+j]]));
   }
  }
 }
 __syncwarp();
 if(bad){if constexpr(Slots==64){if(!lane){c->pure_large_faces[f]=1;atomicAdd(c->pure_large_count,1);}return;}if(!lane){latch_capacity(c,f,3);atomicMin(c->prim_fatal_face,f);c->failure[f]=3;c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;printf("pure IPC shared-key overflow face=%d\n",f);}return;}
 // Compact occupied hash slots before sorting; air/small faces never sort512.
 int cv=0,ce=0,cf=0;
 for(int base=0;base<Slots;base+=32){
  auto v=vertex[base+lane],e=edge[base+lane],q=fv[base+lane];double ar=edgearea[base+lane];
  unsigned mv=__ballot_sync(0xffffffff,v!=~0ull),me=__ballot_sync(0xffffffff,e!=~0ull),mf=__ballot_sync(0xffffffff,q!=~0ull);
  unsigned below=lane?((1u<<lane)-1u):0u;
  if(v!=~0ull)vertex[cv+__popc(mv&below)]=v;
  if(e!=~0ull){int at=ce+__popc(me&below);edge[at]=e;edgearea[at]=ar;}
  if(q!=~0ull)fv[cf+__popc(mf&below)]=q;
  __syncwarp();cv+=__popc(mv);ce+=__popc(me);cf+=__popc(mf);
 }
 int limit=1;while(limit<max(cv,max(ce,cf)))limit*=2;
 for(int i=lane;i<limit;i+=32){if(i>=cv)vertex[i]=~0ull;if(i>=ce){edge[i]=~0ull;edgearea[i]=INFINITY;}if(i>=cf)fv[i]=~0ull;}__syncwarp();
 for(int k=2;k<=limit;k*=2)for(int j=k/2;j;j/=2){
  for(int i=lane;i<limit;i+=32){int q=i^j;if(q>i){bool asc=(i&k)==0;
   if((vertex[i]>vertex[q])==asc){auto t=vertex[i];vertex[i]=vertex[q];vertex[q]=t;}
   if((fv[i]>fv[q])==asc){auto t=fv[i];fv[i]=fv[q];fv[q]=t;}
   if((edge[i]>edge[q])==asc){auto t=edge[i];edge[i]=edge[q];edge[q]=t;double ar=edgearea[i];edgearea[i]=edgearea[q];edgearea[q]=ar;}
  }}__syncwarp();
 }
 if(!lane){nv=cv;ne=ce;nfv=cf;c->pure_counts[3*f]=nv;c->pure_counts[3*f+1]=ne;c->pure_counts[3*f+2]=nfv;}
 __syncwarp();
 for(int i=lane;i<nv;i+=32)c->pure_vertices[size_t(f)*512+i]=int(vertex[i]);
 for(int i=lane;i<ne;i+=32){c->pure_edges[size_t(f)*512+i]=edge[i];c->pure_edge_areas[size_t(f)*512+i]=edgearea[i];}
 for(int i=lane;i<nfv;i+=32)c->pure_fvkeys[size_t(f)*512+i]=fv[i];__syncwarp();
 pure::Keys keys{c->pure_vertices+size_t(f)*512,c->pure_edges+size_t(f)*512,c->pure_fvkeys+size_t(f)*512,nv,ne,nfv};keys.edge_area=c->pure_edge_areas+size_t(f)*512;
 Vec rest[3],pos[3];for(int k=0;k<3;k++)for(int j=0;j<3;j++){int v=a.tri[3*f+k];rest[k][j]=a.X[3*v+j];pos[k][j]=rest[k][j]+a.u[3*v+j];}
 auto r=pure::evaluate(*c,f,rest,a.area[f],a.dh_mm,a.mu,a.friction_eps_mm,a.X,a.previous,a.previous_pose,a.anchor_offset,a.tri+3*f,a.mesh_pure_lag,false,false,&keys,lane,32);
 if(!r.valid){if(r.overflow)latch_capacity(c,f,4);atomicExch(&bad,r.overflow?3:4);}
 __syncwarp();
 if(bad){if(!lane){if(bad==3)atomicMin(c->prim_fatal_face,f);c->failure[f]=bad;c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 double force[9]{},energy=0.;
 for(int t=0;t<32;t++){
  double e=__shfl_sync(0xffffffff,r.energy,t);if(!lane)energy+=e;
  for(int j=0;j<9;j++){double v=__shfl_sync(0xffffffff,r.force[j],t);if(!lane)force[j]+=v;}
 }
 if(!lane){
  c->prim_energy[f]=energy;
  for(int k=0;k<3;k++){Vec w{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)w[i]+=a.pose[3*j+i]*force[3*k+j];Vec torque=cross(pos[k],w);for(int i=0;i<3;i++){c->prim_nodal[9*f+3*k+i]=w[i];c->prim_wrench[6*f+i]+=w[i];c->prim_wrench[6*f+3+i]+=torque[i];}}
 }
}
extern "C" __global__ void mesh_pure_primitives_residual(Layout a){pure_residual_warp<64>(a,blockIdx.x);}
extern "C" __global__ void mesh_pure_primitives_residual_overflow(Layout a){
 auto*c=reinterpret_cast<tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 if(!*c->pure_large_count)return;
 for(int f=blockIdx.x;f<a.nface;f+=gridDim.x)pure_residual_warp<512>(a,f);
}
template<bool CurvedVF> __device__ void pure_fast_hessian(Layout a){
 using namespace tactile::mesh;int f=blockIdx.x,lane=threadIdx.x;if(f>=a.nface)return;
 auto*c=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 for(int i=lane;i<81;i+=32)c->prim_hess[81*f+i]=0.f;__syncwarp();
 if(*c->prim_fatal_face!=INT_MAX||!c->faces[f].valid){if(!lane){c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 pure::Keys keys{c->pure_vertices+size_t(f)*512,c->pure_edges+size_t(f)*512,c->pure_fvkeys+size_t(f)*512,c->pure_counts[3*f],c->pure_counts[3*f+1],c->pure_counts[3*f+2]};keys.edge_area=c->pure_edge_areas+size_t(f)*512;
 Vec rest[3];for(int k=0;k<3;k++)for(int j=0;j<3;j++)rest[k][j]=a.X[3*a.tri[3*f+k]+j];
 auto r=pure::search_hessian<CurvedVF>(*c,f,rest,keys,a.area[f],a.dh_mm,a.mu,a.friction_eps_mm,a.mesh_pure_lag,lane,32);
 __shared__ float H[32][81];for(int i=0;i<81;i++)H[lane][i]=r.h[i];__syncwarp();
 for(int l=lane;l<81;l+=32){int ab=l/9,comp=l%9,k=ab/3,h=ab%3,i=comp/3,j=comp%3;double total=0.;
  for(int p=0;p<3;p++)for(int q=0;q<3;q++){float sum=0;for(int t=0;t<32;t++)sum+=H[t][9*(3*k+p)+3*h+q];total+=a.pose[3*p+i]*sum*a.pose[3*q+j];}c->prim_hess[81*f+l]=float(total);
 }
}
extern "C" __global__ void mesh_pure_fast_eval(Layout a){pure_fast_hessian<false>(a);}
extern "C" __global__ void mesh_pure_curved_eval(Layout a){pure_fast_hessian<true>(a);}

// A full warp cooperates on each face, retaining sorted deterministic keys.
// Every lane owns private derivatives; fixed shared-memory reduction has no atomics.
__device__ void pure_face(Layout a,int f,bool hessian,bool freeze,double omega=1.){
 using namespace tactile::mesh;
 auto*c=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 if(!hessian){for(int i=0;i<9;i++)c->prim_nodal[9*f+i]=0.;for(int i=0;i<6;i++)c->prim_wrench[6*f+i]=0.;c->prim_energy[f]=0.;}
 else for(int i=0;i<81;i++)c->prim_hess[81*f+i]=0.f;
 if(*c->prim_fatal_face!=INT_MAX){c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;return;}
 Vec rest[3],pos[3];for(int k=0;k<3;k++)for(int j=0;j<3;j++){int v=a.tri[3*f+k];rest[k][j]=a.X[3*v+j];pos[k][j]=rest[k][j]+a.u[3*v+j];}
 pure::Keys saved{c->pure_vertices+size_t(f)*512,c->pure_edges+size_t(f)*512,c->pure_fvkeys+size_t(f)*512,c->pure_counts[3*f],c->pure_counts[3*f+1],c->pure_counts[3*f+2]};saved.edge_area=c->pure_edge_areas+size_t(f)*512;
 auto result=pure::evaluate(*c,f,rest,a.area[f],a.dh_mm,a.mu,a.friction_eps_mm,a.X,a.previous,a.previous_pose,a.anchor_offset,a.tri+3*f,a.mesh_pure_lag,hessian,freeze,freeze?&saved:nullptr,0,1,omega);
 if(!result.valid){
  c->failure[f]=result.overflow?3:4;if(result.overflow){latch_capacity(c,f,4);atomicMin(c->prim_fatal_face,f);}
  c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;printf("pure IPC fatal face=%d reason=%d\n",f,c->failure[f]);return;
 }
 if(freeze)return;
 if(hessian){
  for(int l=0;l<81;l++){int ab=l/9,comp=l%9,k=ab/3,h=ab%3,i=comp/3,j=comp%3;double sum=0.;for(int p=0;p<3;p++)for(int q=0;q<3;q++)sum+=a.pose[3*p+i]*result.hessian[9*(3*k+p)+3*h+q]*a.pose[3*q+j];c->prim_hess[81*f+l]=float(sum);}
 }else{
  c->prim_energy[f]=result.energy;
  for(int k=0;k<3;k++){Vec force{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)force[i]+=a.pose[3*j+i]*result.force[3*k+j];Vec torque=cross(pos[k],force);for(int i=0;i<3;i++){c->prim_nodal[9*f+3*k+i]=force[i];c->prim_wrench[6*f+i]+=force[i];c->prim_wrench[6*f+3+i]+=torque[i];}}
 }
}
__device__ void pure_hessian_face(Layout a,int f){
 using namespace tactile::mesh;int lane=threadIdx.x;
 auto*c=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 __shared__ double sumH[32][81];__shared__ int invalid[32];
 pure::Keys keys{c->pure_vertices+size_t(f)*PureMaxPerFace,c->pure_edges+size_t(f)*PureMaxPerFace,c->pure_fvkeys+size_t(f)*PureMaxPerFace,c->pure_counts[3*f],c->pure_counts[3*f+1],c->pure_counts[3*f+2]};keys.edge_area=c->pure_edge_areas+size_t(f)*PureMaxPerFace;
 if(*c->prim_fatal_face!=INT_MAX||!c->faces[f].valid){if(lane==0){c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 Vec rest[3];for(int k=0;k<3;k++)for(int j=0;j<3;j++)rest[k][j]=a.X[3*a.tri[3*f+k]+j];
 auto r=pure::evaluate(*c,f,rest,a.area[f],a.dh_mm,a.mu,a.friction_eps_mm,a.X,a.previous,a.previous_pose,a.anchor_offset,a.tri+3*f,a.mesh_pure_lag,true,false,&keys,lane,32);
 invalid[lane]=!r.valid;for(int i=0;i<81;i++)sumH[lane][i]=r.hessian[i];__syncthreads();
 bool bad=false;for(int i=0;i<32;i++)bad|=invalid[i];
 if(bad){if(!lane){c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 for(int l=lane;l<81;l+=32){int ab=l/9,comp=l%9,k=ab/3,h=ab%3,i=comp/3,j=comp%3;double total=0.;
  for(int p=0;p<3;p++)for(int q=0;q<3;q++){double z=0.;for(int t=0;t<32;t++)z+=sumH[t][9*(3*k+p)+3*h+q];total+=a.pose[3*p+i]*z*a.pose[3*q+j];}
  c->prim_hess[81*f+l]=float(total);
 }
}
extern "C" __global__ void freeze_primitive_friction(Layout a,double omega){int f=blockIdx.x*blockDim.x+threadIdx.x;if(f<a.nface)pure_face(a,f,false,true,omega);}
extern "C" __global__ void mesh_exact_primitives_eval(Layout a){
 using namespace tactile::mesh;int f=blockIdx.x,lane=threadIdx.x;if(f>=a.nface)return;
 if(a.mesh_pure_ipc){pure_hessian_face(a,f);return;}
 auto*c=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));if(!c->exact_ipc)return;
 int fatal=*c->prim_fatal_face;if(fatal!=INT_MAX){if(!lane){c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;if(f==fatal)c->failure[f]=3;}return;}
 __shared__ FaceCache cache;__shared__ exact::ActiveKeys keys;
 __shared__ double hess[32][81],totalH[81];__shared__ int invalid[32];__shared__ bool reuse;
 if(!lane){cache=c->faces[f];reuse=cache.valid&&!cache.overflow&&c->prim_hess_valid[f]!=0;if(reuse){for(int k=0;k<9;k++)reuse&=c->prim_hess_stamp[19*f+k]==cache.face[k/3][k%3];for(int k=0;k<9;k++)reuse&=c->prim_hess_stamp[19*f+9+k]==a.pose[k];reuse&=c->prim_hess_stamp[19*f+18]==a.dh_mm;}}
 __syncthreads();if(reuse)return;
 for(int i=lane;i<81;i+=32)c->prim_hess[81*f+i]=0.f;
 __syncthreads();
 if(cache.overflow){if(!lane){atomicMin(c->prim_fatal_face,f);c->failure[f]=3;printf("exact IPC fatal cache overflow face=%d\n",f);c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 if(!cache.valid||cache.count==0){if(!lane){c->prim_hess_valid[f]=cache.valid;for(int k=0;k<9;k++)c->prim_hess_stamp[19*f+k]=cache.face[k/3][k%3];for(int k=0;k<9;k++)c->prim_hess_stamp[19*f+9+k]=a.pose[k];c->prim_hess_stamp[19*f+18]=a.dh_mm;}return;}
 if(!lane)keys=exact::active_keys(c->mesh,cache.face,c->candidates+size_t(f)*c->candidate_capacity,cache.count,a.dh_mm);
 __syncthreads();
 if(keys.overflow){if(!lane){latch_capacity(c,f,5);atomicMin(c->prim_fatal_face,f);c->failure[f]=3;c->pair_stats[3*f+2]+=1;printf("exact IPC fatal primitive overflow face=%d\n",f);c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 Vec rest[3],pos[3];for(int k=0;k<3;k++)for(int j=0;j<3;j++){int v=a.tri[3*f+k];rest[k][j]=a.X[3*v+j];pos[k][j]=rest[k][j]+a.u[3*v+j];}
 exact::FaceResult value;const int all[3]={0,1,2};
 for(int k=lane;k<keys.nv;k+=32){int v=keys.vertices[k];exact::accumulate(value,exact::vf(cache.face,c->mesh.vertices[v],c->exact_weight*fmin(a.area[f],c->vertex_area[v]),a.dh_mm),all);}
 for(int k=lane;k<keys.nfv;k+=32){int tid=int(keys.fvkeys[k]/3),corner=int(keys.fvkeys[k]%3);auto t=c->mesh.triangles[tid];Vec object[3]={c->mesh.vertices[t.v[0]],c->mesh.vertices[t.v[1]],c->mesh.vertices[t.v[2]]};int index[1]={corner};exact::accumulate(value,exact::fv(cache.face[corner],object,c->exact_weight*fmin(a.area[f],c->triangle_area[tid])/c->skin_vertex_valence[3*f+corner],a.dh_mm),index);}
 for(int k=lane;k<3*keys.ne;k+=32){
  auto key=keys.edges[k/3];int s=k%3;Vec object[2]={c->mesh.vertices[int(key>>32)],c->mesh.vertices[int(unsigned(key))]};
  if(!(exact::segment_squared(cache.face[s],cache.face[(s+1)%3],object[0],object[1])<a.dh_mm*a.dh_mm))continue;
  double area=INFINITY;for(int i=0;i<cache.count;i++){int tid=c->candidates[size_t(f)*c->candidate_capacity+i];auto t=c->mesh.triangles[tid];for(int j=0;j<3;j++)if(exact::edge_key(t.v[j],t.v[(j+1)%3])==key)area=fmin(area,c->edge_area[c->mesh.edge_key[3*tid+j]]);}
  Vec edge[2]={cache.face[s],cache.face[(s+1)%3]},d=sub(rest[(s+1)%3],rest[s]);int index[2]={s,(s+1)%3};exact::accumulate(value,exact::ee(edge,object,dot(d,d),c->exact_weight*fmin(a.area[f],area)/c->skin_edge_valence[3*f+s],a.dh_mm),index);
 }
 invalid[lane]=!value.valid;for(int i=0;i<81;i++)hess[lane][i]=value.hessian[i];
 __syncthreads();
 bool bad=false;for(int i=0;i<32;i++)bad|=invalid[i];
 if(bad){if(!lane){c->failure[f]=4;printf("exact IPC fatal derivative face=%d\n",f);c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;}return;}
 for(int i=lane;i<81;i+=32){double sum=0.;for(int t=0;t<32;t++)sum+=hess[t][i];totalH[i]=sum;}
 __syncthreads();
 for(int l=lane;l<81;l+=32){int pair=l/9,comp=l%9,k=pair/3,h=pair%3,i=comp/3,j=comp%3;double sum=0.;for(int p=0;p<3;p++)for(int q=0;q<3;q++)sum+=a.pose[3*p+i]*totalH[9*(3*k+p)+3*h+q]*a.pose[3*q+j];c->prim_hess[81*f+l]=float(sum);}
 if(!lane){for(int k=0;k<9;k++)c->prim_hess_stamp[19*f+k]=cache.face[k/3][k%3];for(int k=0;k<9;k++)c->prim_hess_stamp[19*f+9+k]=a.pose[k];c->prim_hess_stamp[19*f+18]=a.dh_mm;c->prim_hess_valid[f]=1;}

}

// Residual/energy evaluations do not compute a Hessian that no consumer reads.
// assemble_tangent recomputes the complete projected Hessian at its own state.
extern "C" __global__ void mesh_exact_primitives_residual(Layout a){
 using namespace tactile::mesh;int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=a.nface)return;if(a.mesh_pure_ipc){pure_face(a,f,false,false);return;}auto*c=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 for(int i=0;i<9;i++)c->prim_nodal[9*f+i]=0.;for(int i=0;i<6;i++)c->prim_wrench[6*f+i]=0.;c->prim_energy[f]=0.;auto cache=c->faces[f];
 int fatal=*c->prim_fatal_face;if(fatal!=INT_MAX){c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;if(f==fatal)c->failure[f]=3;return;}
 if(cache.overflow){atomicMin(c->prim_fatal_face,f);c->failure[f]=3;c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;printf("exact IPC fatal cache overflow face=%d\n",f);return;}if(!cache.valid||!cache.count)return;
 Vec rest[3],pos[3];for(int k=0;k<3;k++)for(int j=0;j<3;j++){int v=a.tri[3*f+k];rest[k][j]=a.X[3*v+j];pos[k][j]=rest[k][j]+a.u[3*v+j];}
 auto result=exact::first_evaluate(c->mesh,cache.face,rest,a.area[f],c->skin_vertex_valence+3*f,c->skin_edge_valence+3*f,c->candidates+size_t(f)*c->candidate_capacity,cache.count,c->triangle_area,c->vertex_area,c->edge_area,c->exact_weight,a.dh_mm);
 if(!result.valid){c->failure[f]=result.overflow?3:4;if(result.overflow){latch_capacity(c,f,5);atomicMin(c->prim_fatal_face,f);c->pair_stats[3*f+2]+=1;}c->prim_energy[f]=INFINITY;c->prim_nodal[9*f]=NAN;printf("exact IPC fatal face=%d reason=%d\n",f,c->failure[f]);return;}
 c->prim_energy[f]=result.energy;for(int k=0;k<3;k++){Vec force{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)force[i]+=a.pose[3*j+i]*result.force[3*k+j];Vec torque=cross(pos[k],force);for(int i=0;i<3;i++){c->prim_nodal[9*f+3*k+i]=force[i];c->prim_wrench[6*f+i]+=force[i];c->prim_wrench[6*f+3+i]+=torque[i];}}
}
