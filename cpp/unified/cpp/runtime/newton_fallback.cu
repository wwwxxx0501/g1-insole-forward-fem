// Native nonlinear iteration. Setup owns the immutable graph, sparse pattern and
// buffers. This offline path deliberately synchronizes each physical test.
#include <cuda_runtime.h>
#include <cudss.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <mutex>
#include "assembly_layout.cuh"
extern "C" void face_psd_preconditioner(Layout,const void*,float*,float*,float*,cudaStream_t);
extern "C" void project_normal_elastic(Layout,const void*,const int*,const int*,float*,cudaStream_t);
extern "C" cudaError_t equilibrium_witness(const Layout*,const int*,cudaStream_t);
extern "C" cudaError_t assemble_tangent(const Layout*,const void*,cudaStream_t);
extern "C" __global__ void fan_rule_cache32(int,int,const int*,const double*,const double*,const double*,int,const double*,const double*,double*,double*,double,double);
extern "C" __global__ void fan_rule_cache(int,int,const int*,const double*,const double*,const double*,int,const double*,const double*,double*,double*,double,double);
extern "C" __global__ void geometry_bounds(int,const int*,const double*,const double*,const double*,const double*,int,const double*,double*,bool);
#include "offline_layout.cuh"
#include "step_times.cuh"
#include "pure_options.h"
#include "search_scratch.cuh"
#include "ccd_step.cuh"
#include "plane_coordinates.cuh"
extern "C" __global__ void plane_reference_pose(Layout);
extern "C" __global__ void realize_fan(Layout,const double*,bool);
static void prepare_plane(const Layout& a,cudaStream_t s){
 if(a.kind==1 && a.fast_witness && a.surface_count)plane_reference_pose<<<(a.surface_count+127)/128,128,0,s>>>(a);
}
__global__ void csr_values(int nnz,const int* order,const float* K,float* A){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nnz)A[i]=K[order[i]];
}
__global__ void negative_rhs(int n,const double*r,float*b){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)b[i]=-float(r[i]);
}
// Freeze the diagonal weighting for all trials of the same search direction.
__global__ void residual_weights(int n,const int* ip,const int* col,const float* A,float* weight){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float diag=0.f;
 for(int j=ip[i];j<ip[i+1];++j)if(col[j]==i){diag=fabsf(A[j]);break;}
 weight[i]=1.f/fmaxf(diag,1.e-5f);
}
__global__ void weighted_norm(int n,const double* r,const float* weight,double* out){
 __shared__ double sums[128];int t=threadIdx.x;double z=0.;
 for(int k=t;k<n;k+=128)z=fma(r[k],double(weight[k])*r[k],z);
 sums[t]=z;__syncthreads();
 for(int w=64;w;w/=2){if(t<w)sums[t]+=sums[t+w];__syncthreads();}
 if(t==0)out[0]=sums[0];
}
// Guaranteed descent for the frozen contact potential when the projected
// Newton tangent is indefinite or its direction exhausts the line search.
__global__ void scaled_gradient(int n,const int* ip,const int* col,const float* A,
                                const double* r,float* d){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float scale=0.f;
 for(int k=ip[i];k<ip[i+1];k++)if(col[k]==i){scale=fabsf(A[k]);break;}
 d[i]=-float(r[i])/fmaxf(1.e-6f,scale);
}
__global__ void relax_normal_loads(int n,const double* target,double omega,double* frozen){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;
 double n2=0.;
 for(int j=0;j<3;j++){
  double v=(1.-omega)*frozen[4*k+j]+omega*target[4*k+j];frozen[4*k+j]=v;n2+=v*v;
 }
 for(int j=0;j<3;j++)frozen[4*k+j]=n2>1.e-20?frozen[4*k+j]/sqrt(n2):target[4*k+j];
 frozen[4*k+3]=fmax(0.,(1.-omega)*frozen[4*k+3]+omega*target[4*k+3]);
}
__global__ void trial_step(int n,const int* free_id,const double*o,const float*x,double a,double*q){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int j=3*free_id[i/3]+i%3;q[j]=o[j]+a*double(x[i]);}
}
// Single block deterministic FP64 diagnostics. Invalid inputs map to a failing margin.
// Only the readback specialization uses additional storage. Newton's
// four-wide scratch (also used by seed scoring) and reduction order stay fixed.
template<typename R=double,bool Extrema=false> __global__ void report_state(int nf,int nt,int ns,const double*r,const double*J,const double*d,double*out,const double*vol=nullptr,int width=6){
 __shared__ R s[4][128];int t=threadIdx.x;int first=blockIdx.x*128+t;int stride=gridDim.x*128;R mx=0,q=0,j=INFINITY,g=INFINITY;
 for(int i=first;i<nf;i+=stride){R v=0;for(int a=0;a<3;a++)v=fma(R(r[i*3+a]),R(r[i*3+a]),v);if(!isfinite(v))v=INFINITY;q+=v;mx=fmax(mx,v);}
 R high=-INFINITY,ratio=-INFINITY;
 for(int i=first;i<nt;i+=stride){
  j=fmin(j,R(isfinite(J[i])?J[i]:-INFINITY));
  if constexpr(Extrema){
   high=fmax(high,isfinite(J[i])?J[i]:INFINITY);
   if(i%width==0){
    double v=0.,vj=0.,peak=-INFINITY;
    for(int k=i;k<i+width;k++){v+=vol[k];vj+=vol[k]*J[k];peak=fmax(peak,J[k]);}
    ratio=fmax(ratio,peak/(vj/v));
   }
  }
 }
 for(int i=first;i<ns;i+=stride)g=fmin(g,R(isfinite(d[i])?d[i]:-INFINITY));
 s[0][t]=mx;s[1][t]=q;s[2][t]=j;s[3][t]=g;__syncthreads();
 for(int k=64;k;k/=2){if(t<k){s[0][t]=fmax(s[0][t],s[0][t+k]);s[1][t]+=s[1][t+k];s[2][t]=fmin(s[2][t],s[2][t+k]);s[3][t]=fmin(s[3][t],s[3][t+k]);}__syncthreads();}
 if constexpr(Extrema){
  if(!t)out[3*blockIdx.x]=s[2][0];
  s[0][t]=high;s[1][t]=ratio;__syncthreads();
  for(int k=64;k;k/=2){
   if(t<k){s[0][t]=fmax(s[0][t],s[0][t+k]);s[1][t]=fmax(s[1][t],s[1][t+k]);}
   __syncthreads();
  }
  if(!t){out[3*blockIdx.x+1]=s[0][0];out[3*blockIdx.x+2]=s[1][0];}
 }else if(!t){double* z=out+4*blockIdx.x;z[0]=s[0][0];z[1]=s[1][0];z[2]=s[2][0];z[3]=s[3][0];}
}
// Accepted u can differ from the last trial, and fast witnesses store FP32
// determinants. Recompute from the committed displacement in private FP64.
__global__ void committed_det(Layout a,const double* u,double* J){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=a.nt)return;
 double f[9];
 for(int k=0;k<9;k++){
  double x=k/3==k%3;
  for(int b=0;b<4;b++)x+=u[3*a.tet[4*e+b]+k/3]*a.G[12*e+3*b+k%3];
  f[k]=x;
 }
 J[e]=f[0]*(f[4]*f[8]-f[5]*f[7])+f[1]*(f[5]*f[6]-f[3]*f[8])+f[2]*(f[3]*f[7]-f[4]*f[6]);
}
__global__ void finish_extrema(const double* rows,double* out){
 int k=threadIdx.x;
 double x=rows[k];
 for(int i=1;i<128;i++)x=k?fmax(x,rows[3*i+k]):fmin(x,rows[3*i+k]);
 out[k]=x;
}
extern "C" int queue_jacobians(Layout a,const double* u,double* work,double* result,cudaStream_t stream,int width){
 double* rows=work+a.nt;
 committed_det<<<(a.nt+127)/128,128,0,stream>>>(a,u,work);
 report_state<double,true><<<128,128,0,stream>>>(0,a.nt,0,nullptr,work,nullptr,rows,a.V,width);
 finish_extrema<<<1,3,0,stream>>>(rows,result);
 return cudaGetLastError()!=cudaSuccess;
}
extern "C" int read_jacobians(Layout a,const double* u,double* work,double* host,cudaStream_t stream,int width){
 if(queue_jacobians(a,u,work,work,stream,width))return 1;
 return cudaMemcpyAsync(host,work,3*sizeof(double),cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
        cudaStreamSynchronize(stream)!=cudaSuccess;
}
template<typename R=double> __global__ void check_linear(int n,const int* ip,const int* col,const float*A,const float*b,const float*x,double*out){
 __shared__ R s[3][128];int t=threadIdx.x;int first=blockIdx.x*128+t;int stride=gridDim.x*128;R d=0,q=0,m=0;
 for(int i=first;i<n;i+=stride){R z=-b[i];for(int j=ip[i];j<ip[i+1];++j)z=fma(R(A[j]),R(x[col[j]]),z);
 d+=z*z;q+=R(b[i])*R(b[i]);m=fmax(m,fabs(R(x[i])));}
 s[0][t]=d;s[1][t]=q;s[2][t]=m;__syncthreads();
 for(int k=64;k;k/=2){if(t<k){s[0][t]+=s[0][t+k];s[1][t]+=s[1][t+k];s[2][t]=fmax(s[2][t],s[2][t+k]);}__syncthreads();}
 if(!t){double* z=out+4*blockIdx.x;z[0]=s[0][0];z[1]=s[1][0];z[2]=s[2][0];}
}

// The MG path already owns a 3x3 BSR matrix. Use its full rows directly.
template<typename R=double> __global__ void check_linear_blocks(int n,const int* ip,const int* col,const float*A,const float*b,const float*x,double*out){
 __shared__ R s[3][128];int t=threadIdx.x;int first=blockIdx.x*128+t;int stride=gridDim.x*128;R d=0,q=0,m=0;
 for(int i=first;i<n;i+=stride){int row=i/3,axis=i%3;R z=-b[i];
 for(int j=ip[row];j<ip[row+1];++j){
  const float* v=A+9*j+3*axis;const float* u=x+3*col[j];
  for(int k=0;k<3;++k)z=fma(R(v[k]),R(u[k]),z);
 }
 d+=z*z;q+=R(b[i])*R(b[i]);m=fmax(m,fabs(R(x[i])));}
 s[0][t]=d;s[1][t]=q;s[2][t]=m;__syncthreads();
 for(int k=64;k;k/=2){if(t<k){s[0][t]+=s[0][t+k];s[1][t]+=s[1][t+k];s[2][t]=fmax(s[2][t],s[2][t+k]);}__syncthreads();}
 if(!t){double* z=out+4*blockIdx.x;z[0]=s[0][0];z[1]=s[1][0];z[2]=s[2][0];}
}

// One warp finishes a fixed-order FP64 reduction on the independent block results.
template<bool Linear>
__global__ void finish_checks(int count,const double* partial,double* result){
 const int lane=threadIdx.x;
 double a=0.,b=0.,c=Linear?0.:INFINITY,d=INFINITY;
 for(int i=lane;i<count;i+=32){
  const double* row=partial+4*i;
  if constexpr (Linear){a+=row[0];c=fmax(c,row[2]);}
  else {a=fmax(a,row[0]);c=fmin(c,row[2]);d=fmin(d,row[3]);}
  b+=row[1];
 }
 for(int k=16;k;k>>=1){
  double aa=__shfl_down_sync(0xffffffff,a,k),cc=__shfl_down_sync(0xffffffff,c,k);
  if constexpr (Linear){a+=aa;c=fmax(c,cc);}
  else {a=fmax(a,aa);c=fmin(c,cc);d=fmin(d,__shfl_down_sync(0xffffffff,d,k));}
  b+=__shfl_down_sync(0xffffffff,b,k);
 }
 if(lane==0){
  if constexpr (Linear){result[0]=sqrt(a/fmax(b,1.e-300));result[1]=c;}
  else {result[0]=sqrt(a);result[1]=b;result[2]=c;result[3]=d;}
 }
}
// On a rejected FP32 direction reuse its exact factors. Store the original direction
// only on this exceptional path, restoring the original RHS before independent checking.
__global__ void refine_rhs(int n,const int* ip,const int* col,const float* A,const double* residual,const float* x,float* out) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 double d=-residual[i];
 for(int j=ip[i];j<ip[i+1];++j)d=fma(-double(A[j]),double(x[col[j]]),d);
 out[i]=float(d);
}
__global__ void accumulate_correction(int n,const float* previous,float* correction){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)correction[i]=float(double(previous[i])+double(correction[i]));
}
// Compute only the normal coordinate for planar swept bounds. No convex-hull
// scratch is needed for either endpoint of an affine triangle.
__global__ void planar_bounds(int n,const int* tri,const double* X,const double* q,const double* old,const double* pose,double* out){
 int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=n)return;
 double lower=INFINITY;
 for(int k=0;k<3;++k){
  int v=3*tri[3*face+k];double d=0.,prior=0.;
  for(int j=0;j<3;++j){
   d=fma(pose[6+j],X[v+j]+q[v+j]-pose[9+j],d);
   prior=fma(pose[6+j],X[v+j]+old[v+j]-pose[9+j],prior);
  }
  if(!isfinite(d) || !isfinite(prior)){out[face]=-INFINITY;return;}
  lower=fmin(lower,fmin(d,prior));
 }
 out[face]=lower;
}
inline void face_bounds(Layout a,const double* q,const double* old,double* gaps,cudaStream_t s){
 if(a.kind==tactile::Plane)planar_bounds<<<(a.nface+127)/128,128,0,s>>>(a.nface,a.tri,a.X,q,old,a.pose,gaps);
 else {
  if(a.fast_witness && a.kind==tactile::Box){
   Layout chart=a;chart.u=q;
   ccd_interval32::geometry_lower<<<(a.nface+127)/128,128,0,s>>>(chart,old,gaps);
  }
  geometry_bounds<<<(a.nface+127)/128,128,0,s>>>(a.nface,a.tri,a.X,q,old,a.pose,a.kind,a.shape,gaps,a.fast_witness && a.kind==tactile::Box);
 }
}
extern "C" cudaError_t equilibrium_mode(const Layout*,const int*,cudaStream_t,const double*);
extern "C" __global__ void freeze_primitive_friction(Layout,double);
extern "C" __global__ void refresh_box_face(int,int,const int*,const double*,const double*,const double*,const double*,double*,bool);
__global__ void lagged_merit(Layout a,int n,const float* direction,double* stats){
 __shared__ double energy[128],slope[128];
 int t=threadIdx.x;double e=0.,g=0.;
 for(int i=t;i<a.np;i+=128)e+=a.e[i];
 for(int i=t;i<a.nt;i+=128)e+=a.v_energy[i];
 if(!a.mesh_pure_ipc)for(int i=t;i<a.nface*a.order;i+=128)e+=a.scalars[3*i+1];
 if(a.mesh_exact_ipc){auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));if(c->exact_ipc)for(int i=t;i<a.nface;i+=128)e+=c->prim_energy[i];}
 if(direction)for(int i=t;i<n;i+=128)g=fma(a.nodal[i],double(direction[i]),g);
 energy[t]=e;slope[t]=g;__syncthreads();
 for(int k=64;k;k/=2){if(t<k){energy[t]+=energy[t+k];slope[t]+=slope[t+k];}__syncthreads();}
 if(!t){stats[0]=energy[0];stats[1]=slope[0];}
}
// Restore feasibility of a transported FR3 starting guess before Newton.
// A pad-normal retreat adds zero tangential follower motion. The bottom stays fixed.
__global__ void retreat_tip(int nf,const int* ids,const double* X,double retreat,double* q){
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k<nf){int id=ids[k];double w=fmin(1.,fmax(0.,(X[3*id+2]-1.)/6.4));q[3*id+2]-=retreat*w;}
}
extern "C" __global__ void chain_face_bounds(Layout,const double*,double*,bool);
inline void chain_bounds(Layout a,const double* old,double* gaps,cudaStream_t stream){
 if(a.fast_witness)ccd_interval32::chain_geometry_lower<<<a.nface,32,0,stream>>>(a,old,gaps);
 chain_face_bounds<<<a.nface,32,0,stream>>>(a,old,gaps,a.fast_witness);
}
extern "C" __global__ void classify_chain_faces(Layout,const double*,int*);
extern "C" __global__ void classify_box_faces(Layout,int*);
extern "C" __global__ void refresh_active_box_faces(Layout);
extern "C" __global__ void refresh_active_box_faces32(Layout);
// Rigid feature transport builds a starting guess only. Prior displacement,
// bristles and viscoelastic history remain fixed; final physics is unchanged.
__global__ void pure_pose_seed(Layout a,double fraction,double*out,bool entire=false){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.nf)return;int node=a.free_id[i],top=a.column_top[node];
 auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 tactile::mesh::Vec local{};for(int j=0;j<3;j++)for(int k=0;k<3;k++)local[j]+=a.previous_pose[3*j+k]*(a.X[3*top+k]+a.previous[3*top+k]-a.previous_pose[9+k]);
 auto g=tactile::mesh::closest(c->mesh,local);if(!g.valid)return;
 double t=entire?0.:fmin(1.,fmax(0.,(g.d-a.dh_mm)/2.)),weight=(1.-t*t*(3.-2.*t))*fmin(1.,fmax(0.,a.X[3*node+2]/fmax(1.e-12,a.X[3*top+2])));
 for(int j=0;j<3;j++){
  double x=a.pose[9+j];for(int k=0;k<3;k++)x+=a.pose[3*k+j]*local[k];
  if(c->vertex_body && g.triangle>=0){
   int owner=c->vertex_body[c->mesh.triangles[g.triangle].v[0]];
   x=tactile::mesh::map_history(c->motion+12*owner,local)[j];
  }
  double goal=a.previous[3*node+j]+weight*(x-a.X[3*top+j]-a.previous[3*top+j]);
  out[3*node+j]=entire?goal:a.u[3*node+j]+fraction*(goal-a.u[3*node+j]);
 }
}
// Temporary diagonal springs regularize a numerical iterate. They are absent
// at the certified endpoint and never enter committed history or readout.
// The line search for a tethered Pure solve needs the same spring energy
// whose gradient and diagonal are added to its Newton system.
__global__ void proximal_energy(Layout a,const double* anchor,double k,double* stats){
 __shared__ double partial[128];
 double sum=0.;
 for(int i=threadIdx.x;i<3*a.nf;i+=blockDim.x){
  int j=3*a.free_id[i/3]+i%3;
  double dx=a.u[j]-anchor[j];
  sum+=dx*dx;
 }
 partial[threadIdx.x]=sum;__syncthreads();
 for(int stride=64;stride;stride/=2){
  if(threadIdx.x<stride)partial[threadIdx.x]+=partial[threadIdx.x+stride];
  __syncthreads();
 }
 if(!threadIdx.x)stats[0]+=.5*k*partial[0];
}
__global__ void proximal_residual(int nodes,const int* ids,const double* q,const double* anchor,double k,double* residual){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<3*nodes){int j=3*ids[i/3]+i%3;residual[i]+=k*(q[j]-anchor[j]);}
}
__global__ void proximal_diagonal(int n,const int* ip,const int* col,float* values,float k){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)for(int j=ip[i];j<ip[i+1];j++)if(col[j]==i){values[j]+=k;break;}
}
using SolveClock=std::chrono::steady_clock;
static int search_until(const Layout* input,const void* tangent,LinearMemory* mem,NewtonLog* log,cudaStream_t s,bool use_lagged,SolveClock::time_point deadline,tactile::StepTimes* times,SearchScratch& scratch,bool soc,const double* anchor=nullptr,double kappa=0.){
 ++scratch.passes;
 auto &m=*mem;Layout a=*input;if(a.mesh_pure_ipc)a.accepted_cache=true;const int n=3*a.nf;*log={};int error=0;
 const bool refresh32=a.mesh_pure_ipc && std::getenv("TACTILE_PURE_REFRESH32") && !std::strcmp(std::getenv("TACTILE_PURE_REFRESH32"),"1");
 int constrained_direction=0,stalled=0,outer=0,inner_rounds=0;scratch.last_search_rounds=0;double outer_max=INFINITY,omega=1.;
 auto fetch=[&](double* v,int k){++log->syncs;{tactile::PhaseSpan copy(times,s,tactile::Transfer);if(cudaMemcpyAsync(v,m.stats,sizeof(double)*k,cudaMemcpyDeviceToHost,s)!=cudaSuccess)return false;}return cudaStreamSynchronize(s)==cudaSuccess;};
 const int tiles=std::min(SearchScratch::check_blocks,(n+127)/128);
 auto timed_ccd=[&](Layout source,const double* trial){
  auto t=SolveClock::now();{tactile::PhaseSpan span(times,s,-1);step_ccd::evaluate(source,trial,m.stats,s,a.kind==tactile::Mesh?m.gaps:nullptr);}
  if(times)times->ccd_host_ms+=std::chrono::duration<double,std::milli>(SolveClock::now()-t).count();
 };
 auto lagged_sync=[&](){auto t=SolveClock::now();auto rc=cudaStreamSynchronize(s);if(times)times->lagged_sync_ms+=std::chrono::duration<double,std::milli>(SolveClock::now()-t).count();return rc;};

 auto linear_witness=[&](){
  if(a.fast_witness)check_linear<float><<<tiles,128,0,s>>>(n,m.ip,m.col,m.values,m.b,m.direct_x,scratch.partials);
  else check_linear<<<tiles,128,0,s>>>(n,m.ip,m.col,m.values,m.b,m.direct_x,scratch.partials);
  finish_checks<true><<<1,32,0,s>>>(tiles,scratch.partials,m.stats);
 };
 const size_t load_bytes=sizeof(double)*4*a.nface*a.order;
 const double* active_loads=nullptr;
 auto assess=[&](double* q,const double* old,double* v,bool same_residual=false){
  a.u=q;a.certified_gaps=(scratch.inactive_faces && a.prune_faces && !use_lagged && a.kind==2)?m.gaps:nullptr;a.lagged=active_loads!=nullptr;a.mesh_pure_lag=a.mesh_pure_ipc && active_loads;cudaError_t rc;
  {tactile::PhaseSpan phase(times,s,tactile::Geometry);
   a.link_masks=(a.kind==5 && a.chain_candidates)?scratch.link_masks:nullptr;
   if(a.link_masks)chain_bounds(a,old,m.gaps,s);
   else face_bounds(a,q,old,m.gaps,s);
   bool chain_mask=a.link_masks && !active_loads;
   a.inactive_faces=(a.certified_gaps || chain_mask)?scratch.inactive_faces:nullptr;
   if(a.fan_seed_cache && !a.fan_float)realize_fan<<<a.nface,128,0,s>>>(a,m.gaps,active_loads!=nullptr);
   if(chain_mask){classify_chain_faces<<<(a.nface+127)/128,128,0,s>>>(a,m.gaps,scratch.inactive_faces);a.certified_gaps=m.gaps;}
   else if(a.inactive_faces){
    classify_box_faces<<<(a.nface+127)/128,128,0,s>>>(a,scratch.inactive_faces);
    (a.feature_float?refresh_active_box_faces32:refresh_active_box_faces)<<<a.nface,64,0,s>>>(a);
   }else if(a.kind==2 && (a.dh_mm!=.005 || a.feature_bits))(a.feature_float?refresh_active_box_faces32:refresh_active_box_faces)<<<a.nface,64,0,s>>>(a);
   else if(a.kind==2)refresh_box_face<<<a.nface,64,0,s>>>(a.nface,a.order,a.tri,a.X,q,a.pose,a.shape,const_cast<double*>(a.weights),active_loads!=nullptr);
   rc=cudaPeekAtLastError();}
  if(rc!=cudaSuccess)return false;
  // Even at identical u, geometry_bounds can tighten the gap lower
  // bound using the last assessment's BVH certificate. Always refresh
  // geometry and reduce the full witness, including that new gap.
  if(!same_residual){
   {tactile::PhaseSpan phase(times,s,tactile::Residual);rc=equilibrium_mode(&a,m.face_free,s,active_loads);}
   if(rc!=cudaSuccess)return false;
   if(anchor && kappa>0.)proximal_residual<<<(n+127)/128,128,0,s>>>(a.nf,a.free_id,q,anchor,kappa,a.nodal);
  }
  {tactile::PhaseSpan phase(times,s,tactile::Witness);
   if(a.fast_witness)report_state<float><<<tiles,128,0,s>>>(a.nf,a.nt,a.nface,a.nodal,a.J,m.gaps,scratch.partials);
   else report_state<<<tiles,128,0,s>>>(a.nf,a.nt,a.nface,a.nodal,a.J,m.gaps,scratch.partials);
   finish_checks<false><<<1,32,0,s>>>(tiles,scratch.partials,m.stats);}
  return fetch(v,4);
 };
 auto phase=[&](int ph){
  auto& k=scratch.cached_lu;
  if(k.equilibrate && ph==CUDSS_PHASE_FACTORIZATION)
   lu_krylov::diagonal<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,k.old_diag,k.scale,true);
  tactile::PhaseSpan timer(times,s,ph==CUDSS_PHASE_FACTORIZATION?tactile::Factor:
        ph==CUDSS_PHASE_SOLVE?tactile::Backsolve:tactile::Analysis);
  // Pure IPC is host driven. Complete CSR/RHS writes before handing them
  // to cuDSS and finish each phase before reusing its factor workspace.
  // Share the cuDSS entry gate across the two host workers. Geometry,
  // assembly, line search and Hall work remain on independent streams.
  static std::mutex direct_gate;
  std::unique_lock<std::mutex> lock(direct_gate,std::defer_lock);
  if(a.mesh_pure_ipc)lock.lock();
  if(a.mesh_pure_ipc && lagged_sync()!=cudaSuccess)return false;
  auto rc=cudssExecute(m.handle,ph,m.config,m.data,m.matrix,m.xmat,m.bmat);
  if(a.mesh_pure_ipc && lagged_sync()!=cudaSuccess)return false;
  if(rc!=CUDSS_STATUS_SUCCESS)return false;
  if(a.mesh_pure_ipc && ph==CUDSS_PHASE_FACTORIZATION){
   int info=-1;size_t size=0;
   if(cudssDataGet(m.handle,m.data,CUDSS_DATA_INFO,&info,sizeof(info),&size)!=CUDSS_STATUS_SUCCESS ||
      size!=sizeof(info) || info!=0)return false;
  }
  return true;
 };
 double cached[4]{};bool reusable=false,have_factor=scratch.numeric_available;
 // Only reuse a full FP64 stationary evaluation from this iteration.
 // A cached line-search witness may describe a swept segment, so it must
 // still be certified at (comm,comm) before convergence is accepted.
 const char* reuse_env=std::getenv("TACTILE_PURE_REUSE_STATIONARY");
 const bool reuse_stationary=a.mesh_pure_ipc && !a.fast_witness &&
     (!reuse_env || std::strcmp(reuse_env,"0")!=0);
 const char* mapping=std::getenv("TACTILE_HOST_PLANE_TRIAL_K");
 const float host_k=mapping?std::atof(mapping):0.f;
 double previous_l2=0.;
 const int max_rounds=a.mesh_pure_ipc && use_lagged?12*(96+1):a.friction_continuation && a.nf>100000?(use_lagged?48:32):96;
 for(int it=0;it<max_rounds;++it){
  if(SolveClock::now()>=deadline){error=8;break;}
  double v[4];
  bool stationary=reuse_stationary && !reusable;
  if(reusable){std::copy_n(cached,4,v);a.u=m.comm;reusable=false;}
  else if(!assess(m.comm,m.comm,v)){error=1;break;}
  if(it==0 && !use_lagged && a.kind!=tactile::Plane && !(v[2]>0.)){
   cudaMemcpyAsync(m.comm,a.previous,3ull*m.nfull*sizeof(double),cudaMemcpyDeviceToDevice,s);
   if(!assess(m.comm,m.comm,v)){error=1;break;}
  }
  if(it==0 && !use_lagged && a.kind!=tactile::Plane && a.column_top && v[2]>0){
   for(int repair=0;repair<6 && !(v[3]>0);repair++){
    double retreat=std::min(.10,std::max(.00025,2.*(-v[3]+.0001))*double(1<<repair));
    retreat_tip<<<(a.nf+127)/128,128,0,s>>>(a.nf,a.free_id,a.X,retreat,m.comm);
    if(!assess(m.comm,m.comm,v)){error=1;break;}
   }
   if(error)break;
  }
  if(it==0 && tactile::pure_rigid_seed_enabled(a.mesh_pure_ipc) && a.column_top && (v[0]>a.stop_N || !(v[3]>0.))){
   bool chosen=false;
   const bool base_feasible=v[2]>0. && v[3]>0. && std::isfinite(v[0]) && std::isfinite(v[1]);
   // Distance blending can shear a triangle across a sharp feature even
   // when each transported vertex clears it. On an infeasible base only,
   // try a coherent rigid image of the previous surface as a last seed.
   for(int back=0;back<(base_feasible?4:5);back++){
    cudaMemcpyAsync(m.trial,m.comm,sizeof(double)*3*m.nfull,cudaMemcpyDeviceToDevice,s);
    a.u=m.comm;pure_pose_seed<<<(a.nf+127)/128,128,0,s>>>(a,std::ldexp(1.,-back),m.trial,back==4);
    // Repairing an invalid starting guess is not a Newton segment from that
    // invalid point. Certify the entire repaired face hull at its endpoint.
    // Feasible bases retain the full swept CCD certificate as before.
    if(base_feasible){timed_ccd(a,m.trial);double bound=0.;if(!fetch(&bound,1)){error=1;break;}if(bound<1.)continue;}
    double w[4];if(!assess(m.trial,m.trial,w)){error=1;break;}
    chosen=w[2]>0.&&w[3]>0.&&std::isfinite(w[0])&&std::isfinite(w[1])&&
        (!base_feasible || (w[1]<.9*v[1]&&w[0]<=1.25*v[0]));
    if(chosen){stationary=false;cudaMemcpyAsync(m.comm,m.trial,sizeof(double)*3*m.nfull,cudaMemcpyDeviceToDevice,s);std::copy_n(w,4,v);a.u=m.comm;break;}
    if(!assess(m.comm,m.comm,v)){error=1;break;}
   }
   if(std::getenv("TACTILE_PURE_TRACE"))std::fprintf(stderr,"POSE_SEED chosen=%d max=%g L2=%g\n",chosen,v[0],sqrt(v[1]));
   if(error)break;
  }
  // The public diagnostic ABI retains the last96 rows, while the scratch
  // counter records every assessment. Pure mode bounds each frozen inner
  // problem separately; legacy paths retain their original96-round budget.
  if(it>=96)std::move(log->rows+1,log->rows+96,log->rows);
  auto &row=log->rows[std::min(it,95)];row={v[0],sqrt(v[1]),v[2],v[3],0,0,0,0};
  ++scratch.assessments;
  log->nit=std::min(it+1,96);scratch.last_search_rounds=it+1;
  if(a.mesh_pure_ipc && std::getenv("TACTILE_PURE_TRACE"))std::fprintf(stderr,"PURE it=%d outer=%d lag=%d max=%.12g l2=%.12g J=%.12g d=%.12g\n",it,outer,active_loads!=nullptr,v[0],sqrt(v[1]),v[2],v[3]);
  if(!(v[2]>0)||!(v[3]>0)||!std::isfinite(v[1])){error=2;break;}
  const double inner=(a.mesh_pure_ipc && active_loads)?std::clamp(.1*outer_max,.5*a.stop_N,.05):(a.plane_merit && active_loads)?std::clamp(.05*outer_max,1.e-7,a.stop_N):a.stop_N;
  const double inner_l2=equilibrium_l2_squared(a.nf,inner,input->fast_witness);
  // Abandon the obsolete first frozen load after five real inner updates.
  // Next loop reassesses unlagged FP64 physics before a normal outer refresh.
  if(a.mesh_pure_ipc && active_loads && ((outer==1 && inner_rounds>=5 && v[3]<.75*a.dh_mm) || (refresh32 && outer>1 && outer<12 && inner_rounds>=32)) && v[0]>inner){
   if(outer>1)++scratch.pure_refresh32_count;
   active_loads=nullptr;a.fast_witness=false;reusable=false;continue;
  }
  if(a.fast_witness && !active_loads && v[0]<=inner && v[1]<=inner_l2){
   a.fast_witness=false;
   if(!assess(m.comm,m.comm,v)){error=1;break;}
   row.residual=v[0];row.l2=sqrt(v[1]);row.J=v[2];row.d=v[3];
   if(!(v[2]>0.) || !(v[3]>0.) || !std::isfinite(v[1])){error=2;break;}
  }
  if(a.mesh_pure_ipc && v[0]<=inner && v[1]<=inner_l2){
   if(!assess(m.comm,m.comm,v,stationary)){error=1;break;}
   row.residual=v[0];row.l2=sqrt(v[1]);row.J=v[2];row.d=v[3];
  }
  if(v[0]<=inner && v[1]<=inner_l2 && !(a.kind==1 && a.stop_N>1.e-4 && it==0 && v[0]>1.e-12)){
   if(!active_loads){log->status=0;return 0;}
   // The symmetric subproblem is solved. Rebuild the true contact law
   // at the same displacement before accepting the outer fixed point.
   active_loads=nullptr;a.fast_witness=false;
   if(!assess(m.comm,m.comm,v)){error=1;break;}
   row.residual=v[0];row.l2=sqrt(v[1]);row.J=v[2];row.d=v[3];
   if(!(v[2]>0)||!(v[3]>0)||!std::isfinite(v[1])){error=2;break;}
   if(v[0]<=a.stop_N && v[1]<=equilibrium_l2_squared(a.nf,a.stop_N,input->fast_witness) && v[2]>0. && v[3]>0.){log->status=0;return 0;}
  }
  if(use_lagged && !active_loads){
   if(a.mesh_pure_ipc){
    if(outer>=12){error=7;break;}
    // Frozen barycentrics, normals and load belong only to this inner potential.
    // Every successful return above is checked with unlagged, FP64 physics.
    a.u=m.comm;double relax=outer>0 && v[0]>.7*outer_max?.5:1.;freeze_primitive_friction<<<(a.nface+31)/32,32,0,s>>>(a,relax);
   }else if(outer==0){
    if(cudaMemcpyAsync(scratch.loads,a.normals,load_bytes,cudaMemcpyDeviceToDevice,s)!=cudaSuccess){error=1;break;}
   }else{
    if(v[0]>.85*outer_max)omega=fmax(.125,.5*omega);
    else if(v[0]<.45*outer_max)omega=fmin(1.,1.5*omega);
    relax_normal_loads<<<(a.nface*a.order+127)/128,128,0,s>>>(a.nface*a.order,a.normals,omega,scratch.loads);
   }
   ++outer;inner_rounds=0;outer_max=v[0];
   active_loads=scratch.loads;
   if(!assess(m.comm,m.comm,v)){error=1;break;}
  }
  if(a.mesh_pure_ipc && active_loads && inner_rounds++>=96){error=7;break;}
  {tactile::PhaseSpan phase(times,s,tactile::Tangent);if(assemble_tangent(&a,tangent,s)!=cudaSuccess){error=3;break;}}
  csr_values<<<(m.nnz+127)/128,128,0,s>>>(m.nnz,m.order,m.blocks,m.values);
  if(anchor && kappa>0.)proximal_diagonal<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,float(kappa));
  negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
  double lin[2]{INFINITY,INFINITY};
  const double l2=std::sqrt(v[1]);
  // Apply the same forcing sequence to the bounded host rescue and graph.
  // A changed frozen-load subproblem starts with its own current residual.
  const double cached_eta=v[0]<=10.*inner?.002:
      previous_l2>0.?std::clamp(.9*std::pow(l2/previous_l2,1.5),.002,.005):.005;
  previous_l2=l2;
  double allowed_defect=.005;
  bool use_direct=true;
  bool tried_mg=false;
  if(a.mesh_pure_ipc && a.nf>10000 && active_loads && scratch.mg_solve){
   tactile::PhaseSpan timer(times,s,tactile::Backsolve);tried_mg=true;++scratch.graph_calls;
   if(cudaGraphLaunch(scratch.mg_refresh,s)!=cudaSuccess || cudaGraphLaunch(scratch.mg_solve,s)!=cudaSuccess || cudaGraphLaunch(scratch.mg_unpack,s)!=cudaSuccess){error=4;break;}
   linear_witness();if(!fetch(lin,2)){error=1;break;}
   use_direct=!(lin[0]<=.005)||!std::isfinite(lin[1]);if(use_direct)++scratch.graph_fallbacks;
  }
  // Pure IPC tangents can have negative curvature even with positive J
  // and gap. cuDSS SPD factorization may stall before returning INFO.
  // Use the general solver and retain the same full-CSR defect check.
  if(use_direct && !a.mesh_pure_ipc && active_loads && scratch.lagged_spd.handle){
   // Cholesky is only a candidate for the symmetric frozen-load system.
   // Acceptance always uses the true full (both triangles) CSR residual.
   auto& sp=scratch.lagged_spd;++scratch.spd_attempts;
   csr_values<<<(sp.nnz+127)/128,128,0,s>>>(sp.nnz,sp.order,m.blocks,sp.values);
   cudaMemcpyAsync(sp.b,m.b,n*sizeof(float),cudaMemcpyDeviceToDevice,s);
   auto chol=[&](int ph){
    tactile::PhaseSpan timer(times,s,ph==CUDSS_PHASE_FACTORIZATION?tactile::Factor:ph==CUDSS_PHASE_SOLVE?tactile::Backsolve:tactile::Analysis);
    return cudssExecute(sp.handle,ph,sp.config,sp.data,sp.matrix,sp.xmat,sp.bmat)==CUDSS_STATUS_SUCCESS;
   };
   if(!sp.analyzed && chol(CUDSS_PHASE_ANALYSIS))sp.analyzed=1;
   int info=-1;size_t written=0;
   if(sp.analyzed && chol(CUDSS_PHASE_FACTORIZATION) &&
      lagged_sync()==cudaSuccess &&
      cudssDataGet(sp.handle,sp.data,CUDSS_DATA_INFO,&info,sizeof(info),&written)==CUDSS_STATUS_SUCCESS &&
      written==sizeof(info) && info==0 && chol(CUDSS_PHASE_SOLVE)){
    ++log->direct_solves;
    cudaMemcpyAsync(m.direct_x,sp.direct_x,n*sizeof(float),cudaMemcpyDeviceToDevice,s);
    linear_witness();if(!fetch(lin,2)){error=1;break;}
    if(lin[0]<=.005 && std::isfinite(lin[1])){use_direct=false;++scratch.spd_accepted;}
   }
  }
  if(use_direct && scratch.mg_solve && !tried_mg){
   tactile::PhaseSpan timer(times,s,tactile::Backsolve);
   ++scratch.graph_calls;
   if(cudaGraphLaunch(scratch.mg_refresh,s)!=cudaSuccess ||
      cudaGraphLaunch(scratch.mg_solve,s)!=cudaSuccess ||
      cudaGraphLaunch(scratch.mg_unpack,s)!=cudaSuccess){error=4;break;}
   linear_witness();
   if(!fetch(lin,2)){error=1;break;}
   use_direct=!(lin[0]<=.005) || !std::isfinite(lin[1]);
   if(use_direct)++scratch.graph_fallbacks;
  }
  if(use_direct){
   if(!m.analyzed){if(!phase(CUDSS_PHASE_ANALYSIS)){error=4;break;}m.analyzed=1;}
   bool use_cached=false;
   if(a.factor_reuse && have_factor && scratch.cached_lu.control){
    auto& k=scratch.cached_lu;
    if(k.equilibrate)lu_krylov::diagonal<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,k.old_diag,k.scale,false);
    lu_krylov::initialize<<<1,128,0,s>>>(n,m.b,k.x,k.control,nullptr,float(cached_eta));
    for(int iter=0;iter<lu_krylov::cap;++iter){
     if(k.equilibrate)lu_krylov::scale_rhs<<<(n+127)/128,128,0,s>>>(n,k.scale,m.b,k.saved_rhs);
     if(!phase(CUDSS_PHASE_SOLVE)){error=4;break;}
     if(k.equilibrate)lu_krylov::restore_rhs<<<(n+127)/128,128,0,s>>>(n,k.scale,m.direct_x,m.b,k.saved_rhs);
     ++log->direct_solves;
     lu_krylov::image<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,m.direct_x,k.az);
     lu_krylov::orthogonalize(n,m.b,m.direct_x,k,s);
     lu_krylov::State state{};
     if(cudaMemcpyAsync(&state,k.control,sizeof(state),cudaMemcpyDeviceToHost,s)!=cudaSuccess ||
        cudaStreamSynchronize(s)!=cudaSuccess){error=1;break;}
     ++log->syncs;if(!state.live)break;
    }
    if(error)break;
    negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
    cudaMemcpyAsync(m.direct_x,k.x,sizeof(float)*n,cudaMemcpyDeviceToDevice,s);
    linear_witness();
    if(!fetch(lin,2)){error=1;break;}
    use_cached=lin[0]<=cached_eta && std::isfinite(lin[1]);
    if(use_cached)allowed_defect=cached_eta;
   }
   if(!use_cached){
    if(!phase(CUDSS_PHASE_FACTORIZATION)||!phase(CUDSS_PHASE_SOLVE)){error=4;break;}
    have_factor=scratch.numeric_available=true;++log->direct_solves;
    linear_witness();
    if(!fetch(lin,2)){error=1;break;}
   }
  }
  row.defect=lin[0];
  for(int refinement=0; refinement<2 && std::isfinite(lin[0]) && lin[0]>allowed_defect; ++refinement){
   float* original=scratch.direction;
   if(cudaMemcpyAsync(original,m.direct_x,n*sizeof(float),cudaMemcpyDeviceToDevice,s)!=cudaSuccess){error=1;break;}
   refine_rhs<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,a.nodal,original,m.b);
   const bool solved=phase(CUDSS_PHASE_SOLVE);
   if(solved)accumulate_correction<<<(n+127)/128,128,0,s>>>(n,original,m.direct_x);
   negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
   if(!solved){error=4;break;}
   ++log->direct_solves;
   linear_witness();
   if(!fetch(lin,2)){error=1;break;}
   row.defect=lin[0];
  }
  if(error)break;
  if(!(lin[0]<=allowed_defect)||!std::isfinite(lin[1])){error=5;break;}
  double alpha=std::min(1.,.15/std::max(1e-30,lin[1]));bool accepted=false;
  if(cudaMemcpyAsync(m.trial,m.comm,sizeof(double)*3*m.nfull,cudaMemcpyDeviceToDevice,s)!=cudaSuccess){error=1;break;}
  for(int direction=0;direction<((active_loads||a.mesh_pure_ipc)?2:1) && !accepted;++direction){
  if(direction){
   if(!assess(m.comm,m.comm,v)){error=1;break;}
   scaled_gradient<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,a.nodal,m.direct_x);
   linear_witness();
   double grad[2];if(!fetch(grad,2) || !std::isfinite(grad[1])){error=1;break;}
   lin[1]=grad[1];alpha=std::min(1.,.15/std::max(1e-30,lin[1]));
  }
  const bool map_trial=host_k>0.f && a.kind==1 && a.surface_of_free && a.ccd_search && !active_loads;
  if(map_trial)alpha=1.;
  else if(a.ccd_search){
   trial_step<<<(n+127)/128,128,0,s>>>(n,a.free_id,m.comm,m.direct_x,1.,m.trial);
   Layout initial=a;initial.u=m.comm;
   timed_ccd(initial,m.trial);
   if(!fetch(&alpha,1) || !(alpha>0.)){error=6;break;}
  }
  double weighted_base=0.;
  if(a.plane_merit && !active_loads){
   residual_weights<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,scratch.merit_weights);
   weighted_norm<<<1,128,0,s>>>(n,a.nodal,scratch.merit_weights,m.stats);
   if(!fetch(&weighted_base,1)){error=1;break;}
  }
  double merit[2]{};
  if(active_loads || a.mesh_pure_ipc){
   lagged_merit<<<1,128,0,s>>>(a,n,m.direct_x,m.stats);
    if(anchor && kappa>0.)proximal_energy<<<1,128,0,s>>>(a,anchor,kappa,m.stats);
   if(!fetch(merit,2)||!std::isfinite(merit[0])){error=6;break;}
   if(!(merit[1]<0))continue;
  }
  ++scratch.linear_checks;scratch.last_defect=row.defect;
  scratch.peak_defect=std::max(scratch.peak_defect,row.defect);
  for(int ls=0;ls<20;ls++,alpha*=.5){
   ++scratch.rejected_trials;
   if(map_trial){
    Layout source=a;source.u=m.comm;
    graph_search::plane_host_trial<<<(a.nf+127)/128,128,0,s>>>(source,m.direct_x,float(alpha),m.trial,host_k);
    timed_ccd(source,m.trial);
    double bound=0.;if(!fetch(&bound,1)){error=1;break;}
    if(!(bound>=1.))continue;
   }else trial_step<<<(n+127)/128,128,0,s>>>(n,a.free_id,m.comm,m.direct_x,alpha,m.trial);
   double w[4];
   if(!assess(m.trial,m.comm,w)){error=1;break;}
   double progress_base=v[1],progress_trial=w[1];
   bool decrease=w[1]<(1-1.e-4*alpha)*v[1];
   if(a.plane_merit && !active_loads){
    double qtrial=0.;
    weighted_norm<<<1,128,0,s>>>(n,a.nodal,scratch.merit_weights,m.stats);
    if(!fetch(&qtrial,1)){error=1;break;}
    decrease=qtrial<(1.-1.e-4*alpha)*weighted_base && w[1]<=4.*v[1];
    progress_base=weighted_base;progress_trial=qtrial;
   }
   double accepted_du=alpha*lin[1];
   // Correct a feasible stalled box trial using the same numeric factors.
   // Recheck the *total* displacement from the committed state and its sweep.
   if(soc && !a.ccd_search && use_direct && !use_lagged && a.kind==2 && ls<2 && w[2]>0 && w[3]>0 && std::isfinite(w[1]) && !decrease){
    if(cudaMemcpyAsync(scratch.direction,m.direct_x,n*sizeof(float),cudaMemcpyDeviceToDevice,s)!=cudaSuccess){error=1;break;}
    negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
    if(phase(CUDSS_PHASE_SOLVE)){
     ++log->direct_solves;
     linear_witness();
     double correction[2];
     if(!fetch(correction,2)){error=1;break;}
     double room=.15-accepted_du;
     if(correction[0]<=.005 && std::isfinite(correction[1]) && correction[1]>0 && room>0){
      double scale=std::min(1.,room/correction[1]);
      trial_step<<<(n+127)/128,128,0,s>>>(n,a.free_id,m.trial,m.direct_x,scale,m.trial);
      if(!assess(m.trial,m.comm,w)){error=1;break;}
      decrease=w[1]<(1.-1.e-4*alpha)*v[1];
      accepted_du+=scale*correction[1];
     }
    }
    if(cudaMemcpyAsync(m.direct_x,scratch.direction,n*sizeof(float),cudaMemcpyDeviceToDevice,s)!=cudaSuccess){error=1;break;}
   }
   if(active_loads || a.mesh_pure_ipc){
    double trial[2];
    lagged_merit<<<1,128,0,s>>>(a,n,nullptr,m.stats);
    if(anchor && kappa>0.)proximal_energy<<<1,128,0,s>>>(a,anchor,kappa,m.stats);
    if(!fetch(trial,2)){error=1;break;}
    decrease=std::isfinite(trial[0]) && trial[0]<=merit[0]+1.e-4*alpha*merit[1];
    if(a.mesh_pure_ipc && ls<6 && ((w[3]<.65*v[3] && w[0]>1.5*std::max(v[0],.05)) || w[0]>4.*std::max(v[0],.1)))decrease=false;
   }
   if(w[2]>0 && w[3]>0 && decrease){
    if(!use_lagged){
     if(a.kind==1){
      bool above=w[0]>inner || w[1]>inner_l2;
      bool slow=progress_base>0. && progress_trial>(1.-1.e-3)*(1.-1.e-3)*progress_base;
      stalled=above && slow?stalled+1:0;
      // A repeatedly truncated coupled direction is unsuitable even when
      // its weighted merit still drops. Hand it to the existing lagged
      // tangent path (direction code 5), independently of stalled status 6.
      constrained_direction=above && a.mu>0. && ls>=7 && w[1]>.93*v[1]?constrained_direction+1:0;
     }else stalled=(ls>=7 && w[1]>.93*v[1])?stalled+1:0;
    }
    if(a.guarded_moving && !use_lagged && (ls>=3 || w[1]>.8*v[1]))a.moving_box_tangent=false;
    if(map_trial){
     cudaMemsetAsync(m.stats,0,sizeof(double),s);
     graph_search::max_move<<<tiles,128,0,s>>>(3*m.nfull,m.comm,m.trial,m.stats);
     if(!fetch(&accepted_du,1)){error=1;break;}
    }
    --scratch.rejected_trials;
    row.scale=alpha;row.du=accepted_du;row.backtracks=ls;
    if(cudaMemcpyAsync(m.comm,m.trial,sizeof(double)*3*m.nfull,cudaMemcpyDeviceToDevice,s)!=cudaSuccess){error=1;break;}
    std::copy_n(w,4,cached);reusable=a.accepted_cache && (w[0]>a.stop_N || w[1]>1e-4);
    accepted=true;break;
   }
  }
  if(error)break;
  }
  if(error)break;
  if(!accepted && a.guarded_moving && a.moving_box_tangent && !use_lagged){
   a.moving_box_tangent=false;reusable=false;continue;
  }
  if(!accepted||stalled>=((a.kind!=1 && a.early_lag)?1:3)){error=6;break;}
  if(constrained_direction>=3){error=5;break;}
 }
 log->status=error?error:7;return log->status;
}


__global__ void pick_seed(int n,double* first,const double* second,const double* scores){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 bool a=scores[2]>0. && scores[3]>0. && isfinite(scores[1]);
 bool b=scores[8]>=1. && scores[6]>0. && scores[7]>0. && isfinite(scores[5]);
 if(b && (!a || scores[5]<scores[1]))first[i]=second[i];
}
extern "C" int select_plane_seed(Layout a,LinearMemory& mem,SearchScratch& scratch,const double* other,double* scores,cudaStream_t s){
 prepare_plane(a,s);
 a.u=mem.comm;step_ccd::evaluate(a,other,scores+8,s);
 const int n=3*a.nf,tiles=std::min(SearchScratch::check_blocks,(n+127)/128);
 for(int j=0;j<2;++j){
  a.u=j?other:mem.comm;
  if(a.kind!=tactile::Plane && a.fan_base)
   (a.fan_float?fan_rule_cache32:fan_rule_cache)<<<(a.nface+3)/4,128,0,s>>>(a.nface,a.fan_nrule,a.tri,a.X,a.u,a.pose,a.kind,a.shape,a.fan_base,const_cast<double*>(a.weights),a.fan_seed_cache,a.dh_mm,a.fan_edge_band);
  face_bounds(a,a.u,a.u,mem.gaps,s);
  if(a.fan_seed_cache && !a.fan_float)realize_fan<<<a.nface,128,0,s>>>(a,mem.gaps,false);
  if(a.kind==tactile::Box)refresh_box_face<<<a.nface,64,0,s>>>(a.nface,a.order,a.tri,a.X,a.u,a.pose,a.shape,const_cast<double*>(a.weights),false);
  if(equilibrium_mode(&a,mem.face_free,s,nullptr)!=cudaSuccess)return -1;
  report_state<float><<<tiles,128,0,s>>>(a.nf,a.nt,a.nface,a.nodal,a.J,mem.gaps,scratch.partials);
  finish_checks<false><<<1,32,0,s>>>(tiles,scratch.partials,scores+4*j);
 }
 pick_seed<<<(3*mem.nfull+127)/128,128,0,s>>>(3*mem.nfull,mem.comm,other,scores);
 return int(cudaGetLastError());
}
#include "newton_graph.cuh"
extern "C" int native_nonlinear_workspace(const Layout* a,const void* t,LinearMemory* m,NewtonLog* log,cudaStream_t s,int ms,tactile::StepTimes* times,SearchScratch* scratch,bool soc){
 prepare_plane(*a,s);
 auto deadline=SolveClock::now()+std::chrono::milliseconds(std::max(0,ms));
 if(a->mesh_pure_ipc){
  Layout pure=*a;pure.fast_witness=false;pure.mesh_pure_lag=false;
  // Dedicated opt-in host path. Never capture/execute the old contact graph.
  auto started=SolveClock::now();int rc=search_until(&pure,t,m,log,s,a->mu>0.,deadline,times,*scratch,false);
  (a->mu>0.?scratch->lagged_rounds:scratch->coupled_rounds)+=scratch->last_search_rounds;
  if(times){int i=a->mu>0.?1:0;times->host_solve_ms[i]+=std::chrono::duration<double,std::milli>(SolveClock::now()-started).count();times->passes[i]++;times->rounds[i]+=scratch->last_search_rounds;times->linear_solves[i]+=log->direct_solves;}
  return rc;
 }
 bool eschew_duplicate=scratch->resume_after_graph;scratch->resume_after_graph=false;
 if(scratch->graph_enabled && !eschew_duplicate){
  int primary=run_primary_graph(*a,t,*m,*scratch,log,s);
  if(!primary)return 0;
  ++scratch->graph_recoveries;
 }
 Layout equation=*a;
 auto solve=[&](bool lagged){
  auto start=SolveClock::now();int status=search_until(&equation,t,m,log,s,lagged,deadline,times,*scratch,soc);
  (lagged?scratch->lagged_rounds:scratch->coupled_rounds)+=log->nit;
  if(times){int i=lagged?1:0;times->host_solve_ms[i]+=std::chrono::duration<double,std::milli>(SolveClock::now()-start).count();times->passes[i]++;times->rounds[i]+=log->nit;times->linear_solves[i]+=log->direct_solves;}
  return status;
 };
 auto recoverable=[](int rc){return rc==5 || rc==6 || rc==7;};
 auto equilibrium=[&](){
  int status=solve(false);
  // A feasible CCD-limited Newton step can make sustained progress yet exhaust
  // a trace-sized chunk. Continue the SAME coupled equation and frozen history,
  // never reset a good iterate or accept its residual merely for being small.
  // Each chunk remains bounded by 96 rounds and the original hard deadline.
  const char* crawl=std::getenv("TACTILE_CRAWL_CONTINUE");
  for(int chunk=0;chunk<3 && crawl && std::atoi(crawl) && status==7 &&
      a->kind!=tactile::Plane && log->nit>=2 && SolveClock::now()<deadline;++chunk){
   const auto& first=log->rows[0];const auto& last=log->rows[log->nit-1];
   if(!(last.J>.25 && last.d>0. && last.scale>0. && last.scale<.25 &&
        last.backtracks==0 && last.residual<.95*first.residual))break;
   status=solve(false);
  }
  if(!recoverable(status))return status;
  status=solve(true);
  if((equation.plane_merit || (crawl && std::atoi(crawl))) &&
     (status==7 || status==6) && log->nit){
   const auto& last=log->rows[log->nit-1];
   // A nearly balanced frozen-load solution is an initializer, not the coupled
   // equilibrium. Always restore the original residual for the final correction.
   if(last.J>0 && last.d>0 && last.residual<.05 && SolveClock::now()<deadline){
    // Residual-only precision escalation near a stiff barrier. Tangent storage
    // and every main linear factor/solve stay FP32. Tiny accepted corrections
    // must not be compared against an FP32 merit quantization floor.
    if(!equation.plane_merit && crawl && std::atoi(crawl))equation.fast_witness=false;
    for(int pass=0;pass<(equation.plane_merit?1:3);++pass){
     status=solve(false);
     if(!recoverable(status) || SolveClock::now()>=deadline || log->nit<2)break;
     const auto& a0=log->rows[0];const auto& a1=log->rows[log->nit-1];
     if(!(a1.J>0. && a1.d>0. && a1.residual<.9*a0.residual))break;
    }
   }
  }
  return status;
 };
 int rc=equilibrium();
 if(!recoverable(rc) || !a->friction_continuation || a->kind!=1 || !(a->mu>0.))return rc;
 // Start the rescue from the final admissible iterate of the baseline path.
 // Never return success at an intermediate friction coefficient.
 for(double ratio:{5./6.,14./15.,1.}){
  equation.mu=(ratio==1.)?a->mu:ratio*a->mu;
  rc=equilibrium();
  if(rc!=0)return rc;
 }
 return 0;
}
extern "C" int static_mesh_proximal_path(const Layout* input,const void* tangent,LinearMemory* mem,NewtonLog* log,
 cudaStream_t stream,int ms,SearchScratch* scratch,double* saved){
 Layout a=*input;a.u=mem->comm;a.fast_witness=false;a.plane_merit=true;
 const auto deadline=SolveClock::now()+std::chrono::milliseconds(ms);
 const size_t bytes=3ull*mem->nfull*sizeof(double);
 if(cudaMemcpyAsync(saved,a.u,bytes,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess)return 1;
 double kappa=.25;int status=6;double last=.25;
 for(int attempt=0;attempt<40 && kappa<=1024.;++attempt){
  if(SolveClock::now()>=deadline)return 8;
  if(cudaMemcpyAsync(mem->comm,saved,bytes,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess)return 1;
  status=search_until(&a,tangent,mem,log,stream,a.mesh_pure_ipc && a.mu>0.,deadline,nullptr,*scratch,false,saved,kappa);
  if(status==0){
   if(kappa==0.)return 0;
   if(cudaMemcpyAsync(saved,mem->comm,bytes,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess)return 1;
   last=kappa;kappa=log->nit<20?0.:kappa*.4;
  }else if(status==2 || status==5 || status==6 || status==7){
   kappa=kappa==0.?last*.5:kappa*3.;
  }else return status;
 }
 return status?status:6;
}
extern "C" int native_nonlinear_profiled(const Layout* a,const void* t,LinearMemory* m,NewtonLog* log,cudaStream_t s,int ms,tactile::StepTimes* times){
 SearchScratch scratch;
 if(!scratch.reserve(4ull*a->nface*a->order,3ull*a->nf)){*log={};return log->status=1;}
 return native_nonlinear_workspace(a,t,m,log,s,ms,times,&scratch,false);
}
extern "C" int native_nonlinear_budget(const Layout* a,const void* t,LinearMemory* m,NewtonLog* log,cudaStream_t s,int ms){
 return native_nonlinear_profiled(a,t,m,log,s,ms,nullptr);
}
extern "C" int native_nonlinear(const Layout* a,const void* t,LinearMemory* m,NewtonLog* log,cudaStream_t s){
 return native_nonlinear_budget(a,t,m,log,s,170000);
}
