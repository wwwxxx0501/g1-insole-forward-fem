#include <cstddef>
#include <sstream>
#include <set>
#include "unified/cpp/contact/mesh_pure_ipc.cuh"
#include "unified/cpp/runtime/pure_options.h"
#include "unified/cpp/runtime/mesh_column_seed.cuh"
#include <cstdio>
#include <cstring>
// Single-target v11 pilot. MuJoCo owns each plugin's committed displacement.
// External setup binds immutable GPU geometry and workspaces once per mjData.
#include <mujoco/mujoco.h>
#include "unified/cpp/runtime/offline_layout.cuh"
#include "native_hall.cuh"
#include "unified/cpp/runtime/search_scratch.cuh"
#include "unified/cpp/runtime/step_times.cuh"
extern "C" __global__ void plane_vertex_sample(Layout);
extern "C" int native_nonlinear_workspace(const Layout*,const void*,LinearMemory*,NewtonLog*,cudaStream_t,int,tactile::StepTimes*,SearchScratch*,bool);
extern "C" int select_plane_seed(Layout,LinearMemory&,SearchScratch&,const double*,double*,cudaStream_t);
extern "C" int submit_primary_graph(const Layout&,const void*,LinearMemory&,SearchScratch&,cudaStream_t,bool,bool=false);
extern "C" int fr3_pair_stage(SearchScratch&,cudaStream_t,bool);
extern "C" int fr3_pair_krylov(LinearMemory&,LinearMemory*[2],SearchScratch*[2],int,int,cudaStream_t,cudaGraphExec_t*,bool);
extern "C" void read_graph_seed(SearchScratch&,double*);
extern "C" const int* primary_graph_status(SearchScratch&);
extern "C" int fetch_primary_trace(SearchScratch&,cudaStream_t);
extern "C" int primary_graph_counts(SearchScratch&,int*);
extern "C" int finish_primary_graph(SearchScratch&,NewtonLog*);
extern "C" cudaError_t single_readout(FilmDipoleView,RelativePose,const float3*,int,float3*,float3*,cudaStream_t);
extern "C" int native_nonlinear_profiled(const Layout*,const void*,LinearMemory*,NewtonLog*,cudaStream_t,int,tactile::StepTimes*);
#include "unified/cpp/contact/capsule_chain.cuh"
#include "unified/cpp/contact/primitives.cuh"
#include "unified/cpp/runtime/ordered_tangent.cuh"
#include <algorithm>
#include <chrono>
#include <future>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <memory>
#include "unified/mesh_mujoco_import.h"
#include "unified/mesh_device_owner.cuh"
#include <stdexcept>
#include <vector>
extern "C" __global__ void fan_rule_cache32(int,int,const int*,const double*,const double*,const double*,int,const double*,const double*,double*,double*,double,double);
extern "C" __global__ void fan_rule_cache(int,int,const int*,const double*,const double*,const double*,int,const double*,const double*,double*,double*,double,double);
extern "C" cudaError_t local_readout(tactile::LocalHall,FilmDipoleView,const float3*,int,float3*,cudaStream_t);
extern "C" int static_mesh_proximal_path(const Layout*,const void*,LinearMemory*,NewtonLog*,cudaStream_t,int,SearchScratch*,double*);
namespace {
void cuda_ok(cudaError_t r){if(r!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(r));}
#include "mesh_group.cuh"
struct Pilot {
 std::unique_ptr<multi::Group> group;
 std::unique_ptr<tactile::mesh::ContextOwner> mesh_context;
 std::string mesh_error;int mesh_environment_policy=-1,pure_pose4_count=0;
 bool cutoff_guard=false;float film_peak_mm=0.f;
 tactile::LocalHall local_hall{};LinearMemory pair_linear{};cudaGraphExec_t pair_exec{};int pair_calls{};
 SearchScratch search_scratch;bool enable_soc=false,lean_output=false,trace_pending=false;
 double timestep=0.;bool profiling=false,plane_local_seed=false;tactile::StepTimes times;
 tactile::FilmSource source{5.6891f,1.f,0.f,0.f,{.3624f,0.f,0.f,.3624f,0.f,0.f},0};
 int hall_stride=1,last_field_step=-1,field_count=0,field_call=-1;
 bool rotate_history=false,just_committed=false;unsigned materialized_views=0;bool native_observation_only=false,resident=false,history_ready=false;
 double* mesh_column_base{};
 double predictor_radius_mm{};double* older{};double* competing{};int seed_scheme{};bool velocity_valid=false;
 // Continuation never rewrites a pinned buffer while its H2D is in flight.
 struct SubstepUpload { double next[12],last[12],prior[12],links[3][24*12]; };
 struct Output {SubstepUpload substep[12];double pose[12],prior_pose[12],link_now[24*12],link_old[24*12];double wrench[6],links[24*6];float field[336];int invalid;float peak_squared;};
 Output* staging{};cudaEvent_t join{};bool queued=false,submitted_field=false,recover_iterate=false;double initial_seed[3]{};int joined_steps{},join_retries{},primary_exit_code{},primary_failed_rounds{};
 ~Pilot(){if(mesh_column_base)cudaFree(mesh_column_base);if(fan_cache)cudaFree(fan_cache);if(wrench_partial)cudaFree(wrench_partial);if(link_partial)cudaFree(link_partial);if(competing)cudaFree(competing);if(older)cudaFree(older);if(staging)cudaFreeHost(staging);if(join)cudaEventDestroy(join);}
 size_t grid_upload_bytes=0,grid_download_bytes=0;
 std::vector<double> last_field;
 HallBindings hall{};int chips=9;std::vector<double> axes;int emitted=-1,invalid=0;Layout a{};OrderedTangent tangent{};LinearMemory mem{};cudaStream_t stream{};NewtonLog trace{},primary_failed_trace{};
 const double* base_rule{};int nrule{},site{},target{},nfull{};
 double* fan_cache{};double *dev_wrench{},*wrench_partial{},*link_partial{};int wrench_tiles{},link_tiles{};bool compensated_wrench{};double wrench[6]{},current[12]{},prior[12]{};
 std::vector<int> links;std::vector<double> link_poses,link_cache,link_intermediate,link_wrenches;
 std::vector<double> cached_state;bool bound=false,valid=false;int calls=0,retries=0,failed_attempts=0;
};
// G1 has no peer term. Reuse one word of its idle peer workspace. Reduction
// uses nonnegative floats (monotone bit order), one atomic per warp.
__global__ void film_max_squared(int nt,const int4* tet,const float3* u,unsigned* result){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 float peak=0.f;
 if(i<nt){
  int4 t=tet[i];
  int ids[4]={t.x,t.y,t.z,t.w};
  for(int v:ids){
   float3 a=u[v];
   peak=fmaxf(peak,a.x*a.x+a.y*a.y+a.z*a.z);
  }
 }
 for(int offset=16;offset;offset/=2)peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,offset));
 if((threadIdx.x&31)==0)atomicMax(result,__float_as_uint(peak));
}
constexpr float excursion_mm=8.f; // empirical large-motion policy, not a shell clearance
cudaError_t stage_excursion(Pilot& p,float* host){
 auto& h=p.hall;
 auto* word=reinterpret_cast<unsigned*>(h.scratch_other);
 auto rc=cudaMemsetAsync(word,0,sizeof(unsigned),p.stream);
 if(rc!=cudaSuccess)return rc;
 film_max_squared<<<(h.nt+127)/128,128,0,p.stream>>>(h.nt,h.tet,h.u,word);
 return cudaMemcpyAsync(host,word,sizeof(float),cudaMemcpyDeviceToHost,p.stream);
}
cudaError_t guarded_local(Pilot& p,FilmDipoleView src,RelativePose I){
 auto& h=p.hall;
 float squared=0.f;
 auto rc=stage_excursion(p,&squared);
 if(rc!=cudaSuccess)return rc;
 rc=cudaStreamSynchronize(p.stream);
 if(rc!=cudaSuccess)return rc;
 p.cutoff_guard=squared>excursion_mm*excursion_mm;
 p.film_peak_mm=std::sqrt(squared);
 if(p.cutoff_guard)return single_readout(src,I,h.sensors,p.chips,h.scratch_self,h.out,p.stream);
 return local_readout(p.local_hall,src,h.sensors,p.chips,h.out,p.stream);
}
// Normal output is exactly six doubles per pad, plus the field on sampling
// frames. A failed numerical certificate invalidates the wrench before delivery.
__global__ void certify_wrench(const int* status,const int* invalid,double* wrench){
 if(*status || (invalid && *invalid))wrench[0]=nan("");
}
void load_trace(Pilot& p){
 if(!p.trace_pending)return;
 if(fetch_primary_trace(p.search_scratch,p.stream))throw std::runtime_error("reading Newton diagnostics");
 // The successful certificate was counted when both outputs joined.
 --p.search_scratch.graph_completions;
 finish_primary_graph(p.search_scratch,&p.trace);
 read_graph_seed(p.search_scratch,p.initial_seed);
 p.trace_pending=false;
}
const char* const attrs[]={"face","target","nodes","profile","segments","meshes"};
int link_count(const mjModel* m,int i){
 const char* text=mj_getPluginConfig(m,i,"segments");
 return text?std::atoi(text):0;
}
int count(const mjModel* m,int i){const char* value=mj_getPluginConfig(m,i,"nodes");return value?std::max(0,std::atoi(value)):0;}
Pilot& ctx(mjData* d,int id){return *reinterpret_cast<Pilot*>(d->plugin_data[id]);}
__global__ void transport_seed(int nf,const int* ids,const double* X,const double* prev,const double* oldpose,const double* pose,double*q,int kind,const double* shape,double eps,const double* anchor,const int* column_top,double influence,bool plane_local){
 int v=blockIdx.x*blockDim.x+threadIdx.x;if(v>=nf)return;int i=ids[v];
 int top=column_top?column_top[i]:i;
 if(kind==tactile::CapsuleChain){
  int target_node=influence>0.?top:i;
  tactile::V x{};for(int j=0;j<3;++j)x[j]=X[3*target_node+j]+prev[3*target_node+j];
  int owner=tactile::chain_owner(shape,x,true);
  pose=tactile::link_pose(shape,owner);oldpose=tactile::link_pose(shape,owner,true);
  kind=tactile::Capsule;
 }
 double local[3]={};for(int a=0;a<3;++a)for(int j=0;j<3;++j)local[a]+=oldpose[a*3+j]*(X[3*i+j]+prev[3*i+j]-oldpose[9+j]);
 double w=fmin(1.,fmax(0.,(X[3*i+2]-1.)/6.4));
 tactile::V point{{local[0],local[1],local[2]}};
 tactile::Shape target{kind,shape[0],shape[1],shape[2],{{shape[3],shape[4],shape[5]}}};
 if(influence>0. && kind!=tactile::Plane){
  tactile::V surface{};
  for(int j=0;j<3;++j)surface[j]=X[3*top+j]+prev[3*top+j];
  double separation=tactile::sdf(target,tactile::link_local(oldpose,surface)).d;
  double t=fmin(1.,fmax(0.,(separation-.005)/influence));
  w*=1.-t*t*(3.-2.*t);
 }
 if(kind==tactile::Plane && plane_local){
  double sep_old=0.,sep_new=0.;
  for(int j=0;j<3;++j){
   double x=X[3*top+j]+prev[3*top+j];
   sep_old+=oldpose[6+j]*(x-oldpose[9+j]);
   sep_new+=pose[6+j]*(x-pose[9+j]);
  }
  // Preserve the loaded seed; taper only outside the contact activation band.
  // min(old,new) also preserves a newly landing column's predictor.
  double separation=fmin(sep_old,sep_new);
  double t=fmin(1.,fmax(0.,(separation-.005)/2.0));
  w*=1.-t*t*(3.-2.*t);
 }
 auto jet=tactile::sdf(target,point);
 double dx[3]={},normal[3]={},dn=0.;
 for(int j=0;j<3;++j){
  dx[j]=pose[9+j]-X[3*i+j]-prev[3*i+j];
  for(int a=0;a<3;++a){dx[j]+=pose[3*a+j]*local[a];normal[j]+=pose[3*a+j]*jet.n[a];}
  dn+=dx[j]*normal[j];
 }
 // The FR3 thickness direction is defined by the PCB. Separating this axis
 // prevents a normal jaw closure at a fillet from generating a lateral seed.
 if(kind!=tactile::Plane){normal[0]=normal[1]=0.;normal[2]=1.;dn=dx[2];}
 double tang[3],t2=0.;
 for(int j=0;j<3;++j){tang[j]=dx[j]-dn*normal[j];t2+=tang[j]*tang[j];}
 // Normal motion preserves clearance. A slipping object can transport
 // at most one regularization length tangentially in the initial guess.
 double fraction=1.;
 if(kind!=tactile::Plane){
  const double* bristle=anchor+3*column_top[i];
  double utilization=sqrt(bristle[0]*bristle[0]+bristle[1]*bristle[1]+bristle[2]*bristle[2])/eps;
  double z=fmin(1.,fmax(0.,(utilization-.65)/.35));
  double stick=1.-z*z*(3.-2.*z);
  // Use the remaining reversible stick range in the predictor. A sliding
  // column transports no surface displacement in the tangential direction.
  fraction=stick*fmin(1.,eps/fmax(1.e-30,sqrt(t2)));
 }
 for(int j=0;j<3;++j)q[3*i+j]=prev[3*i+j]+w*(dn*normal[j]+fraction*tang[j]);
}
// Geometry is used only to construct a starting guess. Converged forces still
// come from the original barrier, material and friction equilibrium.
// Material coordinates stay attached to the pad. A moving local indentation
// translates the deformation profile across them. Predict its first-order
// normal increment from the prior element gradients; retain the ordinary
// stick/slip transport for the tangential components.
// Inactive surface columns must not follow a ground plane moving in PCB
// coordinates. Preserve their committed elastic field as the initial guess.
// This never skips the nonlinear equations or the terminal certificate.


__global__ void advect_indentation(Layout a,double* guess){
 int i=blockIdx.x*128+threadIdx.x;if(i>=a.nf)return;
 int v=a.free_id[i],top=a.column_top[v];
 tactile::V x{};for(int j=0;j<3;++j)x[j]=a.X[3*top+j]+a.previous[3*top+j];
 const double *now=a.pose,*old=a.previous_pose;
 if(a.kind==tactile::CapsuleChain){
  int link=tactile::chain_owner(a.shape,x,true);
  now=tactile::link_pose(a.shape,link);old=tactile::link_pose(a.shape,link,true);
 }
 tactile::V q=tactile::link_local(old,x),next=tactile::link_vector(now,q,true);
 float velocity[2];for(int j=0;j<2;++j)velocity[j]=float(next[j]+now[9+j]-x[j]);
 float norm=hypotf(velocity[0],velocity[1]);
 if(!(norm>0.f))return;
 float numerator=0.f,denominator=0.f;
 for(int j=a.element_offsets[i];j<a.element_offsets[i+1];++j){
  int e=a.element_corners[j]/4;float du=0.f;
  for(int b=0;b<4;++b){
   const double* g=a.G+12*e+3*b;
   du=fmaf(float(a.previous[3*a.tet[4*e+b]+2]),fmaf(float(g[0]),velocity[0],float(g[1])*velocity[1]),du);
  }
  float volume=float(a.V[e]);denominator+=volume;numerator=fmaf(volume,du,numerator);
 }
 if(denominator>0.f)guess[3*v+2]-=fminf(1.f,.35f/norm)*numerator/denominator;
}
__global__ void extrapolate_guess(int n,const double* prev,const double* older,double* trial,double beta=1.){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<n)trial[k]=prev[k]+beta*(prev[k]-older[k]);
}
// Extrapolate the bulk. On an active column retain its transported normal
// gap while using the velocity predictor for the tangential shape change.
__global__ void predict_column(Layout a,const double* base,const double* older,double* trial){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.nf)return;
 int v=a.free_id[i],top=a.column_top[v];tactile::V x{};
 for(int j=0;j<3;++j)x[j]=a.X[3*top+j]+base[3*top+j];
 auto frame=a.pose;int kind=a.kind;
 if(kind==tactile::CapsuleChain){frame=tactile::link_pose(a.shape,tactile::chain_owner(a.shape,x));kind=tactile::Capsule;}
 tactile::Shape shape{kind,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
 auto jet=tactile::sdf<tactile::DistanceNormal>(shape,tactile::link_local(frame,x));
 auto normal=tactile::link_vector(frame,jet.n,true);
 double gap_correction=0.;
 for(int j=0;j<3;++j){
  int k=3*top+j;
  gap_correction+=normal[j]*(2.*a.previous[k]-older[k]-base[k]);
 }
 double blend=fmax(0.,fmin(1.,(2.*a.dh_mm-jet.d)/a.dh_mm));
 blend*=fmin(1.,fmax(0.,a.X[3*v+2]/a.X[3*top+2]));
 for(int j=0;j<3;++j){int k=3*v+j;trial[k]=2.*a.previous[k]-older[k]-blend*gap_correction*normal[j];}
}
__global__ void project_seed(Layout a,const double* guess,double* out,bool pressure_floor=false,bool grip_predict=false){
 using namespace tactile;
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=a.nf)return;
 int v=a.free_id[k],top=a.column_top[v];V x{};
 for(int j=0;j<3;++j)x[j]=a.X[3*top+j]+guess[3*top+j];
 const double* pose=a.pose;int kind=a.kind;
 if(kind==CapsuleChain){pose=link_pose(a.shape,chain_owner(a.shape,x));kind=Capsule;}
 Shape shape{kind,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
 auto sample=sdf(shape,link_local(pose,x));V n=link_vector(pose,sample.n,true);
 double repair=fmax(0.,.25*a.dh_mm-sample.d);
 if(pressure_floor && kind==Plane){
  // Near an unchanged active patch, reuse the previous admissible clearance.
  // Outside the old contact set, start on the weak-pressure side of the barrier.
  // Only the initial displacement is modified; the coupled residual is intact.
  V committed_point{};
  for(int j=0;j<3;++j)committed_point[j]=a.X[3*top+j]+a.previous[3*top+j];
  double last=link_local(a.previous_pose,committed_point)[2];
  double floor=fmin(.965*a.dh_mm,fmax(.25*a.dh_mm,last));
  repair=fmax(0.,floor-sample.d);
 }
 if(a.contact_predictor && kind==Plane){
  V old{};for(int j=0;j<3;++j)old[j]=a.X[3*top+j]+a.previous[3*top+j];
  double committed=link_local(a.previous_pose,old)[2];
  if(committed>0. && committed<a.dh_mm && sample.d<a.dh_mm)
   repair=fmax(.25*a.dh_mm,committed)-sample.d;
 }
 if(grip_predict && a.kind!=Plane){
  V old{};for(int j=0;j<3;++j)old[j]=a.X[3*top+j]+a.previous[3*top+j];
  const double* frame=a.previous_pose;
  if(a.kind==CapsuleChain)frame=link_pose(a.shape,chain_owner(a.shape,old,true),true);
  double last=sdf(shape,link_local(frame,old)).d;
  // Follow the prior contact clearance while the same patch stays loaded.
  // An opening patch is free to detach. A new contact gets only the
  // feasibility repair above, with no imposed tangential transport.
  if(last>0. && last<a.dh_mm && sample.d<1.5*a.dh_mm)
   repair=fmax(.05*a.dh_mm,last)-sample.d;
 }
 double weight=fmin(1.,fmax(0.,a.X[3*v+2]/a.X[3*top+2]));
 for(int j=0;j<3;++j)out[3*v+j]=guess[3*v+j]+weight*repair*n[j];
}
// Project the committed elastic slip in object coordinates only once, at advance.
__global__ void mark_touching_faces(Layout a,const double* gaps){
 int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=a.nface)return;
 if(gaps[face]>a.dh_mm+1.e-9)return;
 if(a.mesh_pure_ipc){
  auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
  for(int k=0;k<3;k++){double q=0.;for(int j=0;j<3;j++)q+=fabs(c->prim_nodal[9*face+3*k+j]);if(q>0.)atomicExch(a.contact_nodes+a.tri[3*face+k],1);}
  return;
 }
 for(int j=0;j<a.order;j++){
  int k=face*a.order+j;
  if(a.weights[4*k+3]>0. && a.scalars[3*k+2]>0.){
   for(int c=0;c<3;c++)atomicExch(a.contact_nodes+a.tri[3*face+c],1);
   break;
  }
 }
}
__global__ void commit_anchors(Layout a,int n,const double* q){
 int node=blockIdx.x*blockDim.x+threadIdx.x;if(node>=n)return;
 double* offset=a.anchor_offset+3*node;
 if(!a.contact_nodes[node]){if(offset[0]!=0. || offset[1]!=0. || offset[2]!=0.)for(int j=0;j<3;j++)offset[j]=0.;return;}
 if(a.kind==tactile::CapsuleChain){
  using namespace tactile;
  V x{},xp{},old{};
  for(int j=0;j<3;++j){x[j]=a.X[3*node+j]+q[3*node+j];xp[j]=a.X[3*node+j]+a.previous[3*node+j];old[j]=offset[j];}
  int j=chain_owner(a.shape,x),last=chain_owner(a.shape,xp,true);
  if(abs(last-j)>1)old=V{};
  auto now=link_pose(a.shape,j),prior=link_pose(a.shape,j,true);
  V local=link_local(now,x),u=minus(local,link_local(prior,minus(xp,old)));
  auto n=sdf(Shape{Capsule,a.shape[0],a.shape[1],0.,{}},local).n;
  u=minus(u,scale(n,dot(u,n)));
  u=link_vector(now,scale(u,fmin(1.,a.friction_eps_mm/fmax(norm(u),1.e-30))),true);
  for(int c=0;c<3;++c)offset[c]=u[c];return;
 }
 tactile::V now{},prior{},elastic{};
 for(int j=0;j<3;j++)for(int h=0;h<3;h++){
  int idx=3*node+h;
  now[j]+=a.pose[3*j+h]*(a.X[idx]+q[idx]-a.pose[9+h]);
  prior[j]+=a.previous_pose[3*j+h]*(a.X[idx]+a.previous[idx]-a.previous_pose[9+h]);
 }
 tactile::Shape target{a.kind,a.shape[0],a.shape[1],a.shape[2],{{a.shape[3],a.shape[4],a.shape[5]}}};
 auto normal=tactile::sdf(target,now).n;
 for(int j=0;j<3;j++)elastic[j]=now[j]-prior[j]+offset[j];
 elastic=tactile::minus(elastic,tactile::scale(normal,tactile::dot(normal,elastic)));
 double ratio=fmin(1.,a.friction_eps_mm/fmax(1.e-30,tactile::norm(elastic)));
 for(int j=0;j<3;j++)offset[j]=ratio*elastic[j];
}
// Only certified terminal forces contribute, including the three box
// reaction slots. Skip the position fetch entirely for zero-force sites.
__global__ void wrench_tiles(int nq,int order,const double* gap,double dh,const double* f,const double* x,double* partial){
 int k=blockIdx.x*128+threadIdx.x,c=blockIdx.y;double v=0.;
 for(;k<nq;k+=128*gridDim.x){
  if(gap && gap[k/order]>dh)continue;
  if(c<3){v+=f[3*k+c];continue;}
  int i=(c-2)%3,j=(c-1)%3;double fi=f[3*k+i],fj=f[3*k+j];
  if(fi!=0. || fj!=0.)v+=.001*(x[3*k+i]*fj-x[3*k+j]*fi);
 }
 __shared__ double w[128];w[threadIdx.x]=v;__syncthreads();
 for(int n=64;n;n/=2){if(threadIdx.x<n)w[threadIdx.x]+=w[threadIdx.x+n];__syncthreads();}
 if(!threadIdx.x)partial[c*gridDim.x+blockIdx.x]=w[0];
}
__global__ void wrench_finish(int n,const double* p,double* out){
 int t=threadIdx.x,c=blockIdx.x;__shared__ double w[128];
 w[t]=t<n?p[c*n+t]:0.;__syncthreads();
 for(int stride=64;stride;stride/=2){if(t<stride)w[t]+=w[t+stride];__syncthreads();}
 if(!t)out[c]=w[0];
}
#include "wrench32.cuh"
__global__ void exact_wrench_finish(const double*shape,int faces,double*out){
 auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(shape[1]));if(!c->exact_ipc)return;int j=threadIdx.x;if(j<6){double sum=0;for(int f=0;f<faces;f++)sum+=c->prim_wrench[6*f+j];out[j]+=j<3?sum:.001*sum;}
}
void accumulate_wrench(Pilot& p,const Layout& a){
 if(a.mesh_pure_ipc){cudaMemsetAsync(p.dev_wrench,0,6*sizeof(double),p.stream);exact_wrench_finish<<<1,32,0,p.stream>>>(a.shape,a.nface,p.dev_wrench);return;}
 if(a.fast_witness && p.compensated_wrench){
  auto* partial=reinterpret_cast<wrench32::Sum*>(p.wrench_partial);
  wrench32::tiles<<<dim3(p.wrench_tiles,6),128,0,p.stream>>>(a.nface*a.order,a.order,p.mem.gaps,a.dh_mm+1.e-9,a.force,a.point,partial);
  wrench32::finish<<<6,128,0,p.stream>>>(p.wrench_tiles,partial,p.dev_wrench);
  if(a.mesh_exact_ipc)exact_wrench_finish<<<1,32,0,p.stream>>>(a.shape,a.nface,p.dev_wrench);
  return;
 }
 wrench_tiles<<<dim3(p.wrench_tiles,6),128,0,p.stream>>>(a.order*a.nface,a.order,p.mem.gaps,a.dh_mm+1.e-9,a.force,a.point,p.wrench_partial);
 wrench_finish<<<6,128,0,p.stream>>>(p.wrench_tiles,p.wrench_partial,p.dev_wrench);
 if(a.mesh_exact_ipc)exact_wrench_finish<<<1,32,0,p.stream>>>(a.shape,a.nface,p.dev_wrench);
}
void world_pose(const mjData* d,const Pilot& p,double* pose,double* origin,int geom=-1){
 if(geom<0)geom=p.target;
 const double *A=d->site_xmat+9*p.site,*B=d->geom_xmat+9*geom;
 for(int j=0;j<3;j++)origin[j]=d->site_xpos[3*p.site+j]-(p.chips==112?0.:.0074)*A[3*j+2];
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){double z=0;for(int k=0;k<3;k++)z+=B[3*k+i]*A[3*k+j];pose[3*i+j]=z;}
 for(int j=0;j<3;j++){double z=0;for(int k=0;k<3;k++)z+=A[3*k+j]*(d->geom_xpos[3*geom+k]-origin[k]);pose[9+j]=1000*z;}
}
// A warp visits a whole face together. The swept lower bound and the
// certified owner mask eliminate empty faces before any point/force loads.
__global__ void link_wrench_tiles(int faces,int order,const double* gaps,double dh,const unsigned* link_masks,
                                  const double* owner,const double* force,const double* pos,double* partial){
 int lane=threadIdx.x%32,warp=threadIdx.x/32,link=blockIdx.y;
 double value[6]={};
 for(int face=blockIdx.x*4+warp;face<faces;face+=4*gridDim.x){
  if(gaps[face]>dh || (link_masks && !(link_masks[2*face]&(1u<<link))))continue;
  for(int point=lane;point<order;point+=32){
   int k=face*order+point;if(int(owner[k])!=link)continue;
   const double* f=force+3*k;
   if(f[0]==0. && f[1]==0. && f[2]==0.)continue;
   const double* x=pos+3*k;
   for(int c=0;c<3;++c){
    value[c]+=f[c];int a=(c+1)%3,b=(c+2)%3;
    value[3+c]+=.001*(x[a]*f[b]-x[b]*f[a]);
   }
  }
 }
 __shared__ double sums[6][4];
 for(int c=0;c<6;++c){
  for(int k=16;k;k/=2)value[c]+=__shfl_down_sync(0xffffffff,value[c],k);
  if(!lane)sums[c][warp]=value[c];
 }
 __syncthreads();
 if(threadIdx.x<6){
  int c=threadIdx.x;
  partial[(6*link+c)*gridDim.x+blockIdx.x]=(sums[c][0]+sums[c][1])+(sums[c][2]+sums[c][3]);
 }
}
void accumulate_links(Pilot& p,const double* owners,double* destination){
 int links=int(p.links.size());
 link_wrench_tiles<<<dim3(p.link_tiles,links),128,0,p.stream>>>(
   p.a.nface,p.a.order,p.mem.gaps,p.a.dh_mm+1.e-9,
   p.a.chain_candidates?p.search_scratch.link_masks:nullptr,owners,p.a.force,p.a.point,p.link_partial);
 wrench_finish<<<6*links,128,0,p.stream>>>(p.link_tiles,p.link_partial,destination);
}
// Interpolate every link at the same continuation parameter. The previous
// committed link poses stay fixed for the physical viscosity and anchor terms.
void chain_fraction(Pilot& pad,const double* state,int n,double f,bool temporary_history,double* pinned){
 if(pad.links.empty())return;
 const size_t len=pad.link_poses.size();
 double* device=const_cast<double*>(pad.a.shape)+7+(temporary_history?len:0);
 const double* old=state[n+12]==0.?pad.link_poses.data():state+2*n+13;
 if(f==0. || f==1.){
  const double* source=f==0.?old:pad.link_poses.data();
  if(pinned){std::copy_n(source,len,pinned);source=pinned;}
  cuda_ok(cudaMemcpyAsync(device,source,len*sizeof(double),cudaMemcpyHostToDevice,pad.stream));return;
 }
 double* output=pinned?pinned:pad.link_intermediate.data();
 for(size_t v=0;v<len;v+=12){
  double qa[4],qb[4],q[4];const double* now=pad.link_poses.data()+v;
  mju_mat2Quat(qa,old+v);mju_mat2Quat(qb,now);
  if(mju_dot(qa,qb,4)<0)for(double& x:qb)x=-x;
  for(int j=0;j<4;++j)q[j]=(1.-f)*qa[j]+f*qb[j];
  mju_normalize4(q);mju_quat2Mat(output+v,q);
  for(int j=9;j<12;++j)output[v+j]=(1.-f)*old[v+j]+f*now[j];
 }
 cuda_ok(cudaMemcpyAsync(device,output,len*sizeof(double),cudaMemcpyHostToDevice,pad.stream));
 if(!pinned)cuda_ok(cudaStreamSynchronize(pad.stream)); // host buffer reused by the next interpolation
}
void launch_prepared(Pilot& p,mjData* d,const mjModel* m,int i){
 p.queued=false;
   if(submit_primary_graph(p.a,&p.tangent,p.mem,p.search_scratch,p.stream,!p.lean_output))return;
   ++p.calls;p.queued=true;
   accumulate_wrench(p,p.a);
   if(!p.links.empty()){
    int nq=p.a.order*p.a.nface;double* owners=const_cast<double*>(p.a.shape)+7+24*p.links.size();
    accumulate_links(p,owners,owners+nq);
    cuda_ok(cudaMemcpyAsync(p.staging->links,owners+nq,p.links.size()*6*sizeof(double),cudaMemcpyDeviceToHost,p.stream));
   }
 }
struct PlanePose { double v[12]; };

static PlanePose plane_path_pose(const double* old, const double* goal, double t) {
 PlanePose p{};
 if(t==0. || t==1.) {std::copy_n(t==0.?old:goal,12,p.v);return p;}
 double qa[4],qb[4],q[4],ta[3],tb[3],origin[3];
 mju_mat2Quat(qa,old);mju_mat2Quat(qb,goal);
 double dot=mju_dot(qa,qb,4);
 if(dot<0.){for(double& a:qb)a=-a;dot=-dot;}
 const double theta=std::acos(std::clamp(dot,0.,1.));
 const double wa=theta<1e-8?1.-t:std::sin((1.-t)*theta)/std::sin(theta);
 const double wb=theta<1e-8?t:std::sin(t*theta)/std::sin(theta);
 for(int k=0;k<4;k++)q[k]=wa*qa[k]+wb*qb[k];
 mju_normalize4(q);mju_quat2Mat(p.v,q);
 mju_mulMatVec3(ta,old,old+9);mju_mulMatVec3(tb,goal,goal+9);
 for(int k=0;k<3;k++)origin[k]=(1.-t)*ta[k]+t*tb[k];
 mju_mulMatTVec3(p.v+9,p.v,origin);
 return p;
}

__global__ void seed_plane_segment(Layout a,const double* accepted,PlanePose from,PlanePose to,double* trial) {
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=a.nf)return;
 int i=a.free_id[k],top=a.column_top[i];double y[3],r[3]={},d0=0.,d1=0.;
 for(int j=0;j<3;j++){
  y[j]=a.X[3*i+j]+accepted[3*i+j];
  double h=a.X[3*top+j]+accepted[3*top+j];
  d0+=from.v[6+j]*(h-from.v[9+j]);d1+=to.v[6+j]*(h-to.v[9+j]);
 }
 for(int j=0;j<3;j++)for(int h=0;h<3;h++)r[j]+=from.v[3*j+h]*(y[h]-from.v[9+h]);
 if(a.kind==tactile::Mesh){
  tactile::V surface{};
  for(int j=0;j<3;j++)surface[j]=a.X[3*top+j]+accepted[3*top+j];
  tactile::Shape mesh{tactile::Mesh,0.,a.shape[1],0.,{}};
  d0=tactile::distance_normal(mesh,tactile::link_local(from.v,surface)).d;
  d1=tactile::distance_normal(mesh,tactile::link_local(to.v,surface)).d;
 }
 double s=fmin(1.,fmax(0.,(fmin(d0,d1)-a.dh_mm)/2.));
 // G1 profile coordinates in mm above the basal datum.
 double w=fmin(1.,fmax(0.,a.X[3*i+2]/a.X[3*top+2]))*(1.-s*s*(3.-2.*s));
 for(int j=0;j<3;j++){
  double delta=to.v[9+j]-y[j];
  for(int h=0;h<3;h++)delta+=to.v[3*h+j]*r[h];
  trial[3*i+j]=accepted[3*i+j]+w*delta;
 }
}

void check_capacity(Pilot& p,int side);

// Validate the thickness coordinate once. Fixed nodes can start at different
// heights in different columns (for example, a recessed region of the PCB).
static void bind_mesh_columns(Pilot& p,const Layout& a){
 const int n=p.nfull;
 if(!a.column_top || !a.X || !a.free_id)throw std::invalid_argument("missing G1 material column map");
 std::vector<double> X(3*n),base(n,-INFINITY);
 std::vector<int> top(n),free(a.nf),tri(3*a.nface);
 cuda_ok(cudaMemcpy(X.data(),a.X,3*n*sizeof(double),cudaMemcpyDeviceToHost));
 cuda_ok(cudaMemcpy(top.data(),a.column_top,n*sizeof(int),cudaMemcpyDeviceToHost));
 cuda_ok(cudaMemcpy(free.data(),a.free_id,a.nf*sizeof(int),cudaMemcpyDeviceToHost));
 cuda_ok(cudaMemcpy(tri.data(),a.tri,tri.size()*sizeof(int),cudaMemcpyDeviceToHost));
 std::vector<bool> fixed(n,true),surface(n,false);
 for(int i:free){if(i<0 || i>=n || !fixed[i])throw std::invalid_argument("invalid free material node");fixed[i]=false;}
 for(int i:tri){if(i<0 || i>=n)throw std::invalid_argument("invalid skin triangle");surface[i]=true;}
 for(int i=0;i<n;i++){
  int t=top[i];
  if(t<0 || t>=n || !surface[t] || top[t]!=t || (surface[i] && i!=t) ||
     X[3*i]!=X[3*t] || X[3*i+1]!=X[3*t+1] || !std::isfinite(X[3*i+2]) || X[3*i+2]>X[3*t+2])
   throw std::invalid_argument("invalid G1 upper surface of material column");
  if(fixed[i])base[t]=std::max(base[t],X[3*i+2]);
 }
 for(int i:free)
  if(!std::isfinite(base[top[i]]) || X[3*i+2]<=base[top[i]])
   throw std::invalid_argument("G1 column requires a fixed base below its free nodes");
 cuda_ok(cudaMalloc(&p.mesh_column_base,n*sizeof(double)));
 cuda_ok(cudaMemcpy(p.mesh_column_base,base.data(),n*sizeof(double),cudaMemcpyHostToDevice));
}

// All upper surface material points retain their coordinates in the target
// frame. The same transform vanishes at the highest fixed layer of each column.
__global__ void seed_mesh_segment(Layout a,const double* accepted,const double* base,
                                  PlanePose from,PlanePose to,double* trial){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=a.nf)return;
 int i=a.free_id[k],t=a.column_top[i];tactile::V y{};
 for(int j=0;j<3;j++)y[j]=a.X[3*i+j]+accepted[3*i+j];
 auto delta=tactile::mesh_column_increment(y,base[t],a.X[3*t+2]+accepted[3*t+2],
                                           a.X[3*i+2],a.X[3*t+2],i==t,from.v,to.v);
 for(int j=0;j<3;j++)trial[3*i+j]=accepted[3*i+j]+delta[j];
}

static int recover_static_mesh(Pilot& p,int side,const double* prior,const double* end,size_t bytes,
                               std::chrono::steady_clock::time_point deadline){
 if(!p.competing)cuda_ok(cudaMalloc(&p.competing,bytes+9*sizeof(double)));
 Layout eq=p.a;eq.fast_witness=false;eq.plane_merit=true;
 PlanePose start{},goal{};std::copy_n(prior,12,start.v);std::copy_n(end,12,goal.v);
 cuda_ok(cudaMemcpyAsync(p.mem.comm,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
 seed_mesh_segment<<<(eq.nf+127)/128,128,0,p.stream>>>(eq,p.a.previous,p.mesh_column_base,start,goal,p.mem.comm);
 cuda_ok(cudaMemcpyAsync((void*)eq.pose,end,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
 int ms=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
 if(ms<=0)return 8;
 ++p.retries;
 int proximal=static_mesh_proximal_path(&eq,&p.tangent,&p.mem,&p.trace,p.stream,std::min(ms,65000),
                                        &p.search_scratch,p.competing);
 check_capacity(p,side);
 if(!proximal)return 0;
 ++p.failed_attempts;
 if(proximal!=2 && proximal!=5 && proximal!=6 && proximal!=7 && proximal!=8)return proximal;
 cuda_ok(cudaMemcpyAsync(p.competing,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));

 double at=0.,stride=1.;int status=6;
 for(int attempt=0;at<1. && attempt<40 && stride>=1./256.;++attempt){
  int left=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
  if(left<=0)return 8;
  double t=std::min(1.,at+stride);
  PlanePose from=plane_path_pose(prior,end,at),to=plane_path_pose(prior,end,t);
  if(at==0.)std::copy_n(prior,12,from.v);
  if(t==1.)std::copy_n(end,12,to.v);
  cuda_ok(cudaMemcpyAsync(p.mem.comm,p.competing,bytes,cudaMemcpyDeviceToDevice,p.stream));
  seed_mesh_segment<<<(eq.nf+127)/128,128,0,p.stream>>>(eq,p.competing,p.mesh_column_base,from,to,p.mem.comm);
  cuda_ok(cudaMemcpyAsync((void*)eq.pose,to.v,sizeof(to.v),cudaMemcpyHostToDevice,p.stream));
  ++p.retries;
  status=native_nonlinear_workspace(&eq,&p.tangent,&p.mem,&p.trace,p.stream,std::min(left,18000),
                                     p.profiling?&p.times:nullptr,&p.search_scratch,false);
  check_capacity(p,side);
  if(status==0){
   if(t==1.)return 0;
   at=t;stride=std::min(1.-at,stride*1.6);
   cuda_ok(cudaMemcpyAsync(p.competing,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
  }else{
   ++p.failed_attempts;
   if(status!=2 && status!=5 && status!=6 && status!=7 && status!=8)return status;
   stride*=.5;
  }
 }
 return status?status:6;
}


static int recover_g1_path(Pilot& p,int side,const double* prior,const double* end,size_t bytes,
                              std::chrono::steady_clock::time_point deadline) {
 if(!p.competing)cuda_ok(cudaMalloc(&p.competing,bytes+9*sizeof(double)));
 cuda_ok(cudaMemcpyAsync(p.competing,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
 double at=0.,step=.5;int rc=6;bool endpoint=false;
 Layout eq=p.a;eq.fast_witness=false;
 const bool graph=p.search_scratch.graph_enabled;
 p.search_scratch.graph_enabled=false;
 for(int attempt=0;attempt<18 && step>=1./128.;++attempt){
  int ms=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
  if(ms<=0){rc=8;break;}
  double t=std::min(1.,at+step);
  PlanePose last=plane_path_pose(prior,end,at),next=plane_path_pose(prior,end,t);
  cuda_ok(cudaMemcpyAsync(p.mem.comm,p.competing,bytes,cudaMemcpyDeviceToDevice,p.stream));
  if(eq.mesh_pure_ipc){
   if(at==0.)std::copy_n(prior,12,last.v);
   if(t==1.)std::copy_n(end,12,next.v);
   seed_mesh_segment<<<(eq.nf+127)/128,128,0,p.stream>>>(eq,p.competing,p.mesh_column_base,last,next,p.mem.comm);
  }else{
   seed_plane_segment<<<(eq.nf+127)/128,128,0,p.stream>>>(eq,p.competing,last,next,p.mem.comm);
  }
  cuda_ok(cudaMemcpyAsync((void*)eq.pose,next.v,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
  ++p.retries;
  rc=native_nonlinear_workspace(&eq,&p.tangent,&p.mem,&p.trace,p.stream,std::min(30000,ms),p.profiling?&p.times:nullptr,&p.search_scratch,false);
  if(p.mesh_context)check_capacity(p,side);
  if(rc==0){
   if(t==1.){endpoint=true;break;}
   at=t;cuda_ok(cudaMemcpyAsync(p.competing,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
  }else{
   ++p.failed_attempts;
   if(rc!=2 && rc!=5 && rc!=6 && rc!=7 && rc!=8)break;
   step*=.5;
  }
 }
 p.search_scratch.graph_enabled=graph;
 return endpoint?0:(rc?rc:6);
}

struct SolverRejection : std::runtime_error {
 int status,side;
 SolverRejection(int code,int pad,const std::string& why):std::runtime_error(why),status(code),side(pad){}
};
void check_capacity(Pilot& p,int side){
 if(!p.mesh_context)return;
 unsigned long long key;
 cuda_ok(cudaMemcpyAsync(&key,p.mesh_context->host.first_overflow,sizeof(key),cudaMemcpyDeviceToHost,p.stream));
 cuda_ok(cudaStreamSynchronize(p.stream));
 if(key!=~0ull){
  const char* kinds[]={"unknown","PairSlots=8","FaceCandidates=256","PureMaxPerFace=512","Pure friction list","exact primitive keys"};
  throw SolverRejection(11,side,std::string(kinds[key&255])+" overflow on pad face "+std::to_string(key>>8)+". Inspect local feature density and certified geometry.");
 }
}
void evaluate_one(const mjModel* m,mjData* d,int i,int flags,bool submit_only=false,bool stage_only=false){
 auto& p=ctx(d,i);if(!p.bound)return;
 const int n=3*p.nfull;double* state=d->plugin_state+m->plugin_stateadr[i];const int state_size=m->plugin_statenum[i];double pose[12],origin[3];world_pose(d,p,pose,origin);
 for(size_t j=0;j<p.links.size();++j)world_pose(d,p,p.link_poses.data()+12*j,origin,p.links[j]);
 // Multi-target geometry lives in the pad frame. The state tail stores
 // prior target poses and (FR3 only) per-body tangential spring fields.
 double* history=state+(p.chips==9?2*n:n)+13;
 if(p.group){
  std::fill_n(pose,12,0.);pose[0]=pose[4]=pose[8]=1.;
  for(int k=0;k<p.group->size();k++)world_pose(d,p,p.group->now.data()+12*k,origin,p.group->geom[k]);
  if(p.group->now!=p.group->last_eval)p.valid=false;
 }
 // The state image carries the last pose and an incrementing commit key.
 if(!(p.valid && p.link_cache==p.link_poses && std::equal(pose,pose+12,p.current) && state[n+12]==p.prior[0] && (p.resident || (p.cached_state.size()==size_t(state_size) && std::equal(state,state+state_size,p.cached_state.begin()))))){
  bool resume=p.recover_iterate && p.link_cache==p.link_poses && state[n+12]==p.prior[0] && std::equal(pose,pose+12,p.current);
  p.recover_iterate=false;p.search_scratch.resume_after_graph=resume;
  p.trace_pending=false;
  if(!resume){
   p.search_scratch.graph_calls=p.search_scratch.graph_fallbacks=0;
   p.search_scratch.coupled_rounds=p.search_scratch.lagged_rounds=0;
   if(p.profiling)p.times.reset();
  }
  std::copy_n(pose,12,p.current);p.prior[0]=state[n+12];p.valid=false;
  const auto bytes=n*sizeof(double);
  p.just_committed=false;
  if(p.group){
   auto& group=*p.group;
   group.refit(*p.mesh_context,state[n+12]==0.?group.now.data():history,p.stream);
   if(group.anchor_size)cuda_ok(cudaMemcpyAsync(p.mesh_context->host.body_anchor,
      history+group.now.size(),group.anchor_size*sizeof(double),cudaMemcpyHostToDevice,p.stream));
   group.last_eval=group.now;
  }
  if(!resume){
  {tactile::PhaseSpan upload(p.profiling?&p.times:nullptr,p.stream,tactile::Transfer);
  if(!p.links.empty()){
   const size_t len=p.link_poses.size();double* current=const_cast<double*>(p.a.shape)+7;
   const double* previous=state[n+12]==0.?p.link_poses.data():state+2*n+13;
   const double* now=p.link_poses.data();
   if(p.staging){
    std::copy_n(now,len,p.staging->link_now);std::copy_n(previous,len,p.staging->link_old);
    now=p.staging->link_now;previous=p.staging->link_old;
   }
   cuda_ok(cudaMemcpyAsync(current,now,len*sizeof(double),cudaMemcpyHostToDevice,p.stream));
   cuda_ok(cudaMemcpyAsync(current+len,previous,len*sizeof(double),cudaMemcpyHostToDevice,p.stream));
   p.link_cache=p.link_poses;
  }

  if(!p.resident || !p.history_ready){
   if(p.chips==9)cuda_ok(cudaMemcpyAsync(p.a.anchor_offset,state+n+13,bytes,cudaMemcpyHostToDevice,p.stream));
   cuda_ok(cudaMemcpyAsync((void*)p.a.previous,state,bytes,cudaMemcpyHostToDevice,p.stream));
   const double* prior=state+n;
   if(p.staging){std::copy_n(prior,12,p.staging->prior_pose);prior=p.staging->prior_pose;}
   cuda_ok(cudaMemcpyAsync((void*)p.a.previous_pose,prior,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
   p.grid_upload_bytes+=bytes*(p.chips==9?2:1);
   p.history_ready=true;
  }
  cuda_ok(cudaMemcpyAsync(p.mem.comm,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
  const double* frame=pose;
  if(p.staging){std::copy_n(pose,12,p.staging->pose);frame=p.staging->pose;}
  cuda_ok(cudaMemcpyAsync((void*)p.a.pose,frame,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));}
  transport_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a.nf,p.a.free_id,p.a.X,p.a.previous,p.a.previous_pose,p.a.pose,p.mem.comm,p.a.kind,p.a.shape,p.a.friction_eps_mm,p.a.anchor_offset,p.a.column_top,p.predictor_radius_mm,p.plane_local_seed);

  if(p.a.safe_seed){
   if(p.seed_scheme==7 || p.seed_scheme==8){
    if(p.velocity_valid){
     if(p.seed_scheme==8){
      cuda_ok(cudaMemcpyAsync(p.mem.trial,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
      predict_column<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.comm,p.older,p.mem.trial);
     }else extrapolate_guess<<<(n+127)/128,128,0,p.stream>>>(n,p.a.previous,p.older,p.mem.trial,.5);
     cuda_ok(cudaMemcpyAsync(p.competing,p.mem.trial,bytes,cudaMemcpyDeviceToDevice,p.stream));
     project_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.trial,p.competing,true);
     if(select_plane_seed(p.a,p.mem,p.search_scratch,p.competing,p.competing+n,p.stream))throw std::runtime_error("seed validation");
    }
   }else if(p.seed_scheme==6 && p.chips==9 && p.a.element_corners){
    advect_indentation<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.comm);
    cuda_ok(cudaMemcpyAsync(p.mem.trial,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
    project_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.trial,p.mem.comm,false,true);
   }else if(p.seed_scheme>=3 && p.a.kind==tactile::Plane && p.velocity_valid){
    cuda_ok(cudaMemcpyAsync(p.mem.trial,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
    project_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.trial,p.mem.comm,p.seed_scheme==4,p.seed_scheme==5);
    extrapolate_guess<<<(n+127)/128,128,0,p.stream>>>(n,p.a.previous,p.older,p.mem.trial);
    cuda_ok(cudaMemcpyAsync(p.competing,p.mem.trial,bytes,cudaMemcpyDeviceToDevice,p.stream));
    project_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.trial,p.competing,p.seed_scheme==4);
    if(select_plane_seed(p.a,p.mem,p.search_scratch,p.competing,p.competing+n,p.stream))throw std::runtime_error("seed validation");
   }else{
   if(p.velocity_valid)extrapolate_guess<<<(n+127)/128,128,0,p.stream>>>(n,p.a.previous,p.older,p.mem.trial);
   else cuda_ok(cudaMemcpyAsync(p.mem.trial,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
   project_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a,p.mem.trial,p.mem.comm,p.seed_scheme==4,p.seed_scheme==5);
   }
  }
  if(p.a.kind!=1 && p.a.kind!=tactile::Mesh){tactile::PhaseSpan geom(p.profiling?&p.times:nullptr,p.stream,tactile::Geometry);(p.a.fan_float?fan_rule_cache32:fan_rule_cache)<<<(p.a.nface+3)/4,128,0,p.stream>>>(p.a.nface,p.nrule,p.a.tri,p.a.X,p.mem.comm,p.a.pose,p.a.kind,p.a.shape,p.base_rule,(double*)p.a.weights,p.a.fan_seed_cache,p.a.dh_mm,p.a.fan_edge_band);}
  }
  if(submit_only){
   if(stage_only){p.queued=true;return;}
   launch_prepared(p,d,m,i);
   return;
  }
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(170);
  auto solve=[&](){
   int ms=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
   int status=native_nonlinear_workspace(&p.a,&p.tangent,&p.mem,&p.trace,p.stream,ms,p.profiling?&p.times:nullptr,&p.search_scratch,p.enable_soc);
   check_capacity(p,i);
   return status;
  };
  int ret=solve();++p.calls;
  if(ret && p.group){
   // Interpolate all bodies together without committing intermediate
   // anchors or advancing the physical clock. Reject an unresolved endpoint.
   auto& group=*p.group;
   const auto target=group.now;
   for(int div:{2,4}){
    if(!ret || ret==8 || state[n+12]==0.)break;
    cuda_ok(cudaMemcpyAsync(p.mem.comm,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
    for(int part=1;part<=div;part++){
     for(int j=0;j<group.size();j++){
      auto step=plane_path_pose(history+12*j,target.data()+12*j,double(part)/div);
      std::copy_n(step.v,12,group.now.data()+12*j);
     }
     group.refit(*p.mesh_context,history,p.stream);
     ++p.retries;ret=solve();
     if(ret)break;
    }
   }
   group.now=target;
   if(ret)throw SolverRejection(ret,i,"multi-mesh endpoint rejected, status "+std::to_string(ret));
  }
  if(ret){
   ++p.failed_attempts;
   const bool pure_continuation=tactile::pure_rigid_seed_enabled(p.a.mesh_pure_ipc);
   if(p.a.mesh_pure_ipc && !pure_continuation)throw SolverRejection(ret,i,"pure IPC equilibrium rejected");
   // Rebuild spatial quadrature about the latest strictly admissible iterate.
   // Current pose and committed physical history stay fixed.
   for(int retry=0;retry<(pure_continuation?0:2) && ret && ret!=8;++retry){
    ++p.retries;
    if(p.a.kind!=1 && p.a.kind!=tactile::Mesh){tactile::PhaseSpan geom(p.profiling?&p.times:nullptr,p.stream,tactile::Geometry);(p.a.fan_float?fan_rule_cache32:fan_rule_cache)<<<(p.a.nface+3)/4,128,0,p.stream>>>(p.a.nface,p.nrule,p.a.tri,p.a.X,p.mem.comm,p.a.pose,p.a.kind,p.a.shape,p.base_rule,(double*)p.a.weights,p.a.fan_seed_cache,p.a.dh_mm,p.a.fan_edge_band);}
    ret=solve();
    if(ret)++p.failed_attempts;
   }
   // Intermediate target poses are a nonlinear continuation parameter. Keep the
   // previous physical displacement and previous physical pose fixed throughout.
   // Only the final endpoint can be committed to the MuJoCo history.
   // Pure mode gets one bounded two-pose continuation, not an increased
   // inner/outer iteration cap. Committed displacement, anchors and prior
   // pose stay fixed; only the original endpoint may publish a wrench.
   const bool pose_retry=std::getenv("TACTILE_PURE_POSE_RETRY") && !std::strcmp(std::getenv("TACTILE_PURE_POSE_RETRY"),"1");
   const int divisions[2]={pure_continuation?2:4,pure_continuation?4:8};
   for(int division=0;division<(pure_continuation && !pose_retry?1:2);++division){
    const int div=divisions[division];

    if(!ret||ret==8)break;
    if(pure_continuation && div==4)++p.pure_pose4_count;
    cuda_ok(cudaMemcpyAsync(p.mem.comm,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
    double qa[4],qb[4];mju_mat2Quat(qa,state+n);mju_mat2Quat(qb,pose);
    if(mju_dot(qa,qb,4)<0)for(double& v:qb)v=-v;
    for(int sub=1;sub<=div;++sub){
     ++p.retries;double next[12],q[4];double f=double(sub)/div;
     for(int i=0;i<4;i++)q[i]=(1-f)*qa[i]+f*qb[i];
     mju_normalize4(q);mju_quat2Mat(next,q);
     for(int j=9;j<12;j++)next[j]=(1-f)*state[n+j]+f*pose[j];
     if(sub==div)std::copy_n(pose,12,next);
     // Transport the last successful artificial iterate to the next rigid pose.
     cuda_ok(cudaMemcpyAsync(p.mem.trial,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
     double last[12],ql[4];double t=double(sub-1)/div;
     for(int i=0;i<4;i++)ql[i]=(1-t)*qa[i]+t*qb[i];
     mju_normalize4(ql);mju_quat2Mat(last,ql);
     for(int j=9;j<12;j++)last[j]=(1-t)*state[n+j]+t*pose[j];
     auto* upload=p.staging?&p.staging->substep[(div==4?0:4)+sub-1]:nullptr;
     const double* prior=state+n;
     if(upload){std::copy_n(next,12,upload->next);std::copy_n(last,12,upload->last);std::copy_n(prior,12,upload->prior);prior=upload->prior;}
     chain_fraction(p,state,n,f,false,upload?upload->links[0]:nullptr);
     chain_fraction(p,state,n,t,true,upload?upload->links[1]:nullptr);
     cuda_ok(cudaMemcpyAsync((void*)p.a.previous_pose,upload?upload->last:last,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
     cuda_ok(cudaMemcpyAsync((void*)p.a.pose,upload?upload->next:next,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
     transport_seed<<<(p.a.nf+127)/128,128,0,p.stream>>>(p.a.nf,p.a.free_id,p.a.X,p.mem.trial,p.a.previous_pose,p.a.pose,p.mem.comm,p.a.kind,p.a.shape,p.a.friction_eps_mm,p.a.anchor_offset,p.a.column_top,p.predictor_radius_mm,p.plane_local_seed);
     chain_fraction(p,state,n,0.,true,upload?upload->links[2]:nullptr);
     cuda_ok(cudaMemcpyAsync((void*)p.a.previous_pose,prior,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
     if(p.a.kind!=1 && p.a.kind!=tactile::Mesh){tactile::PhaseSpan geom(p.profiling?&p.times:nullptr,p.stream,tactile::Geometry);(p.a.fan_float?fan_rule_cache32:fan_rule_cache)<<<(p.a.nface+3)/4,128,0,p.stream>>>(p.a.nface,p.nrule,p.a.tri,p.a.X,p.mem.comm,p.a.pose,p.a.kind,p.a.shape,p.base_rule,(double*)p.a.weights,p.a.fan_seed_cache,p.a.dh_mm,p.a.fan_edge_band);}
     ret=solve();
     if(ret){++p.failed_attempts;break;}
    }
   }
   if(p.chips==112 && (p.a.kind==tactile::Plane || (p.a.kind==tactile::Mesh && p.mesh_environment_policy==0)) && (ret==2 || ret==5 || ret==6 || ret==7))
    ret=recover_g1_path(p,i,state+n,pose,bytes,deadline);
   if(p.mesh_column_base && (ret==2 || ret==5 || ret==6 || ret==7))
    ret=recover_static_mesh(p,i,state+n,pose,bytes,deadline);
   if(ret)throw SolverRejection(ret,i,"endpoint continuation failed, status "+std::to_string(ret));
  }
  accumulate_wrench(p,p.a);
  if(p.group)p.group->split(p.a,p.mesh_context->device,p.stream);
  if(!p.links.empty()){
   int nq=p.a.order*p.a.nface;double* owners=const_cast<double*>(p.a.shape)+7+24*p.links.size();
   accumulate_links(p,owners,owners+nq);
   tactile::PhaseSpan download(p.profiling?&p.times:nullptr,p.stream,tactile::Transfer);cuda_ok(cudaMemcpyAsync(p.link_wrenches.data(),owners+nq,p.link_wrenches.size()*sizeof(double),cudaMemcpyDeviceToHost,p.stream));
  }
  {tactile::PhaseSpan download(p.profiling?&p.times:nullptr,p.stream,tactile::Transfer);cuda_ok(cudaMemcpyAsync(p.wrench,p.dev_wrench,6*sizeof(double),cudaMemcpyDeviceToHost,p.stream));}cuda_ok(cudaStreamSynchronize(p.stream));if(!p.resident)p.cached_state.assign(state,state+state_size);
  if(p.group)p.group->check(p.wrench);
  p.valid=true;
 }
 if(flags==mjPLUGIN_PASSIVE && !p.native_observation_only){
  double fw[3],tw[3];mju_mulMatVec3(fw,d->site_xmat+9*p.site,p.wrench);mju_mulMatVec3(tw,d->site_xmat+9*p.site,p.wrench+3);
  mj_applyFT(m,d,fw,tw,origin,m->site_bodyid[p.site],d->qfrc_passive);for(int j=0;j<3;j++){fw[j]=-fw[j];tw[j]=-tw[j];}
  if(p.group){
   for(int k=0;k<p.group->size();k++){
    const double* w=p.group->wrench.data()+6*k;
    mju_mulMatVec3(fw,d->site_xmat+9*p.site,w);
    mju_mulMatVec3(tw,d->site_xmat+9*p.site,w+3);
    for(int j=0;j<3;j++){fw[j]=-fw[j];tw[j]=-tw[j];}
    mj_applyFT(m,d,fw,tw,origin,m->geom_bodyid[p.group->geom[k]],d->qfrc_passive);
   }
  }else if(p.links.empty())mj_applyFT(m,d,fw,tw,origin,m->geom_bodyid[p.target],d->qfrc_passive);
  else for(size_t j=0;j<p.links.size();++j){
   const double* w=p.link_wrenches.data()+6*j;
   mju_mulMatVec3(fw,d->site_xmat+9*p.site,w);mju_mulMatVec3(tw,d->site_xmat+9*p.site,w+3);
   for(int c=0;c<3;++c){fw[c]=-fw[c];tw[c]=-tw[c];}
   mj_applyFT(m,d,fw,tw,origin,m->geom_bodyid[p.links[j]],d->qfrc_passive);
  }
 }
}
// Both MuJoCo passive callbacks consume the same accepted two-pad solution.
int submit_pair(const mjModel* m,mjData* d){
 Pilot* pads[]={&ctx(d,0),&ctx(d,1)};
 for(auto*p:pads)if(p->a.mesh_pure_ipc)return 0;
 for(auto* p:pads)if(!p->resident || !p->search_scratch.graph_enabled || !p->staging || !p->bound || p->profiling)return 0;
 if(pads[0]->hall.nt!=pads[1]->hall.nt)return 0;
 bool batch=pads[0]->pair_linear.handle && pads[0]->chips==9;
 for(int i=0;i<2;++i){
  auto& p=*pads[i];p.queued=false;p.submitted_field=false;
  // A/B scheduling control. Both pads retain their own streams and state.
  if(i==1 && pads[0]->queued && std::getenv("TACTILE_SERIAL_PAD_SOLVES")){
   cuda_ok(cudaEventRecord(pads[0]->join,pads[0]->stream));
   cuda_ok(cudaStreamWaitEvent(p.stream,pads[0]->join,0));
  }
  evaluate_one(m,d,i,0,true,batch);
 }
 if(batch){
  if(pads[0]->queued && pads[1]->queued){
   auto& a=*pads[0];auto& b=*pads[1];
   for(auto p:pads){
    if(submit_primary_graph(p->a,&p->tangent,p->mem,p->search_scratch,p->stream,false,true) ||
       fr3_pair_stage(p->search_scratch,p->stream,false))throw std::runtime_error("paired assembly graph");
    cuda_ok(cudaEventRecord(p->join,p->stream));
   }
   cuda_ok(cudaStreamWaitEvent(a.stream,b.join,0));
   LinearMemory* matrices[]={&a.mem,&b.mem};SearchScratch* scratch[]={&a.search_scratch,&b.search_scratch};
   if(fr3_pair_krylov(a.pair_linear,matrices,scratch,3*a.a.nf,a.search_scratch.lagged_spd.nnz,a.stream,&a.pair_exec,false))
    throw std::runtime_error("paired sparse solve graph");
   ++a.pair_calls;cuda_ok(cudaEventRecord(a.join,a.stream));cuda_ok(cudaStreamWaitEvent(b.stream,a.join,0));
   for(auto p:pads)if(fr3_pair_stage(p->search_scratch,p->stream,true))throw std::runtime_error("paired CCD/defect graph");
  }
  for(int i=0;i<2;++i)if(pads[i]->queued)launch_prepared(*pads[i],d,m,i);
 }
 if(!pads[0]->queued && !pads[1]->queued)return 0;
 bool pair_ready=pads[0]->queued && pads[1]->queued;
 for(int i=0;i<2 && pair_ready;++i){
  auto& p=*pads[i];auto& h=p.hall;
  const int step=int(d->plugin_state[m->plugin_stateadr[i]+3*p.nfull+12]);
  p.submitted_field=h.nt && (p.chips==9 || p.last_field_step<0 || step<p.last_field_step || step-p.last_field_step>=p.hall_stride || step==p.last_field_step);
  if(!p.submitted_field)continue;
  int n=3*p.nfull;
  hall_cast<<<(n+127)/128,128,0,p.stream>>>(n,p.mem.comm,reinterpret_cast<float*>(h.u));
  cuda_ok(cudaMemsetAsync(h.invalid,0,sizeof(int),p.stream));
  cuda_ok(emit_film_source(h.nt,h.X,h.tet,h.grad,h.volume,h.rule,h.u,p.source,h.locations,h.moments,h.invalid,p.stream));
  cuda_ok(cudaEventRecord(h.ready,p.stream));
 }
 for(int i=0;i<2;++i){
  auto& p=*pads[i];auto& other=*pads[1-i];auto& h=p.hall;
  if(p.submitted_field){
   RelativePose identity{},rel{};identity.r[0]=identity.r[4]=identity.r[8]=1.f;
   auto view=[](const HallBindings& b){return FilmDipoleView{b.locations,b.moments,14*b.nt,b.ready};};
   if(p.local_hall.tiles){
    cuda_ok(stage_excursion(p,&p.staging->peak_squared));
    cuda_ok(local_readout(p.local_hall,view(h),h.sensors,p.chips,h.out,p.stream));
   }
   else if(p.chips==112)cuda_ok(single_readout(view(h),identity,h.sensors,p.chips,h.scratch_self,h.out,p.stream));
   else{
    double src[3],dest[3],tmp[12];world_pose(d,p,tmp,dest);world_pose(d,other,tmp,src);
    const double* A=d->site_xmat+9*p.site,*B=d->site_xmat+9*other.site;
    for(int j=0;j<3;++j){
     for(int a=0;a<3;++a)rel.t_mm[j]+=float(1000.*A[3*a+j]*(src[a]-dest[a]));
     for(int k=0;k<3;++k)for(int a=0;a<3;++a)rel.r[3*j+k]+=float(A[3*a+j]*B[3*a+k]);
    }
    cuda_ok(paired_readout(view(h),view(other.hall),identity,rel,h.sensors,p.chips,h.scratch_self,h.scratch_other,h.out,p.stream));
   }
   cuda_ok(cudaMemcpyAsync(&p.staging->invalid,h.invalid,sizeof(int),cudaMemcpyDeviceToHost,p.stream));
   cuda_ok(cudaMemcpyAsync(p.staging->field,h.out,3*p.chips*sizeof(float),cudaMemcpyDeviceToHost,p.stream));
  }
  if(p.queued){
   if(p.lean_output)certify_wrench<<<1,1,0,p.stream>>>(primary_graph_status(p.search_scratch),p.submitted_field?h.invalid:nullptr,p.dev_wrench);
   cuda_ok(cudaMemcpyAsync(p.staging->wrench,p.dev_wrench,6*sizeof(double),cudaMemcpyDeviceToHost,p.stream));
  }
  cuda_ok(cudaEventRecord(p.join,p.stream));
 }
 cuda_ok(cudaStreamWaitEvent(pads[0]->stream,pads[1]->join,0));cuda_ok(cudaStreamSynchronize(pads[0]->stream));
 bool success=pair_ready;bool accepted[2]{};
 for(int side=0;side<2;++side){auto* p=pads[side];if(!p->queued)continue;
  if(p->mesh_context)check_capacity(*p,side);
  ++p->joined_steps;
  // A failed film certificate must not be retried as a Newton failure.
  // Both streams have joined. Reject before publishing either pad.
  if(p->submitted_field && p->staging->invalid){
   for(auto* q:pads){q->queued=false;q->valid=false;}
   throw SolverRejection(12,side,"invalid magnetic source (graph): J or polar iteration");
  }
  bool passed=false;
  if(p->lean_output){
   passed=std::isfinite(p->staging->wrench[0]);
   if(passed){++p->search_scratch.graph_completions;p->trace_pending=true;}
   else if(!fetch_primary_trace(p->search_scratch,p->stream))finish_primary_graph(p->search_scratch,&p->trace);
  }else passed=!finish_primary_graph(p->search_scratch,&p->trace) && (!p->submitted_field || !p->staging->invalid);
  if(!p->lean_output || !passed)read_graph_seed(p->search_scratch,p->initial_seed);
  p->primary_exit_code=passed?0:p->trace.status;
  if(passed){p->primary_failed_trace.status=0;p->primary_failed_trace.nit=0;}else p->primary_failed_trace=p->trace;
  p->primary_failed_rounds=passed?0:p->trace.nit;
  accepted[side]=passed;
  if(!passed){
   ++p->join_retries;success=false;
   const int code=p->trace.status;
   if(p->trace.nit>0 && (code==5 || code==6 || code==7 || code==10)){
    auto& last=p->trace.rows[p->trace.nit-1];
    p->recover_iterate=last.J>0. && last.d>0. && std::isfinite(last.residual);
    if(p->recover_iterate)++p->search_scratch.graph_recoveries;
   }
  }
 }
 for(int i=0;i<2;++i){
  auto& p=*pads[i];bool queued=p.queued;p.queued=false;
  if(!accepted[i]){if(queued)p.valid=false;continue;}
  p.valid=true;std::copy_n(p.staging->wrench,6,p.wrench);
  if(!p.links.empty())std::copy_n(p.staging->links,p.links.size()*6,p.link_wrenches.begin());
  if(p.submitted_field && (success || p.chips==112)){
   // Both streams joined. Discard speculative local output before publication.
   if(p.local_hall.tiles){
    p.film_peak_mm=std::sqrt(p.staging->peak_squared);
    p.cutoff_guard=p.staging->peak_squared>excursion_mm*excursion_mm;
    if(p.cutoff_guard){
     auto& h=p.hall;
     RelativePose I{};I.r[0]=I.r[4]=I.r[8]=1.f;
     cuda_ok(single_readout({h.locations,h.moments,14*h.nt,h.ready},I,h.sensors,p.chips,h.scratch_self,h.out,p.stream));
     cuda_ok(cudaMemcpyAsync(p.staging->field,h.out,3*p.chips*sizeof(float),cudaMemcpyDeviceToHost,p.stream));
     cuda_ok(cudaStreamSynchronize(p.stream));
    }
   }
   p.last_field.resize(3*p.chips);
   for(int j=0;j<p.chips;++j)for(int a=0;a<3;++a){
    double value=0.;if(p.axes.empty())value=p.staging->field[3*j+a];
    else for(int h=0;h<3;++h)value+=p.axes[9*j+3*a+h]*p.staging->field[3*j+h];
    if(!std::isfinite(value))throw std::runtime_error("invalid paired Hall sample");
    p.last_field[3*j+a]=value;
   }
   int step=int(d->plugin_state[m->plugin_stateadr[i]+3*p.nfull+12]);
   if(p.last_field_step!=step)++p.field_count;p.last_field_step=step;p.field_call=p.calls;p.emitted=p.calls;
  }
 }
 return int(accepted[0]) | (int(accepted[1])<<1);
}
// Pure Mesh uses host-driven Newton, even if a graph was requested. These
// callbacks may read mjData but must not apply forces until BOTH solves join.
// Each Pilot owns its stream, linear handles, history and continuation buffers.
void evaluate_pure_pair(const mjModel* m,mjData* d){
 auto& left=ctx(d,0);
 auto& right=ctx(d,1);
 const char* serial=std::getenv("TACTILE_SERIAL_PAD_SOLVES");
 try{
  if(serial && !std::strcmp(serial,"1")){
   evaluate_one(m,d,0,0);
   evaluate_one(m,d,1,0);
  }else{
   int device;
   cuda_ok(cudaGetDevice(&device));
   auto peer=std::async(std::launch::async,[m,d,device]{
    cuda_ok(cudaSetDevice(device));
    evaluate_one(m,d,1,0);
   });
   // A throwing left solve destroys the async future (joins the peer)
   // before entering the handler. Preserve left-first error precedence.
   evaluate_one(m,d,0,0);
   peer.get();
  }
 }catch(...){
  // No p.advance yet. Discard tentative fields, displacement and pose.
  // Continuation can temporarily borrow previous_pose, never previous.
  for(auto p:{&left,&right}){
   if(p->group)p->group->published=false;
   p->valid=false;p->recover_iterate=false;p->emitted=-1;
  }
  for(int side=0;side<2;++side){
   auto& p=ctx(d,side);
   const auto bytes=3*p.nfull*sizeof(double);
   const auto* prior=d->plugin_state+m->plugin_stateadr[side]+3*p.nfull;
   if(p.history_ready){
    cuda_ok(cudaMemcpyAsync(p.mem.comm,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
    cuda_ok(cudaMemcpyAsync((void*)p.a.pose,prior,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
    cuda_ok(cudaMemcpyAsync((void*)p.a.previous_pose,prior,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
   }
   cuda_ok(cudaStreamSynchronize(p.stream));
  }
  throw;
 }
}
void evaluate(const mjModel* m,mjData* d,int i,int flags){
 const char* opt=std::getenv("DUAL_PAD");
 if(i==0 && flags==mjPLUGIN_PASSIVE && (!opt || opt[0]=='1') &&
    m->nplugin==2 && m->plugin[0]==m->plugin[1] &&
    ctx(d,0).bound && ctx(d,1).bound &&
    ctx(d,0).a.mesh_pure_ipc && ctx(d,1).a.mesh_pure_ipc){
  evaluate_pure_pair(m,d);
  evaluate_one(m,d,0,flags);
  return;
 }
 if(i==0 && flags==mjPLUGIN_PASSIVE && opt && opt[0]=='1' && m->nplugin==2 && m->plugin[0]==m->plugin[1] && ctx(d,0).bound && ctx(d,1).bound){
  int accepted=submit_pair(m,d);
  if(accepted){
   // A certified wrench stays valid. Only recover the partner that failed.
   // Sensor delivery rebuilds the cross-field if either source was rejected.
   if(!(accepted&2))evaluate_one(m,d,1,0);
   evaluate_one(m,d,0,flags);return;
  }
  auto right=std::async(std::launch::async,[&]{cuda_ok(cudaSetDevice(0));evaluate_one(m,d,1,0);});
  evaluate_one(m,d,0,0);right.get();
 }
 evaluate_one(m,d,i,flags);
}
}
extern "C" int native_stage_times(mjData* d,int id,double* out){
 auto& p=ctx(d,id);if(!p.profiling || !out)return 1;
 p.times.collect();out[18]=p.times.host_callback_ms;std::copy_n(p.times.gpu,tactile::PhaseCount,out);
 for(int i=0;i<2;++i){out[10+i]=p.times.host_solve_ms[i];out[12+i]=p.times.rounds[i];out[14+i]=p.times.linear_solves[i];out[16+i]=p.times.passes[i];}
 return 0;
}
// Standalone GPU phase ledger; the legacy19-word API remains unchanged.
extern "C" int native_phase_times(mjData* d,int id,double* out){
 auto& p=ctx(d,id);if(!p.profiling || !out)return 1;
 p.times.collect();std::copy_n(p.times.gpu,tactile::PhaseCount,out);return 0;
}
// Three extra slots: CCD GPU ms, CCD enqueue-host ms, lagged-SPD sync-host ms.
extern "C" int native_ccd_time_ms(mjData* d,int id,double* out){
 auto& p=ctx(d,id);if(!p.profiling||!out)return 1;p.times.collect();out[0]=p.times.ccd_ms;out[1]=p.times.ccd_host_ms;out[2]=p.times.lagged_sync_ms;return 0;
}
extern "C" int mesh_body_wrenches(mjData* d,int id,int count,double* out){
 auto& g=ctx(d,id).group;
 if(!g || !out || count!=g->size() || !g->published)return -1;
 std::copy(g->wrench.begin(),g->wrench.end(),out);return 0;
}
extern "C" int chain_wrenches(mjData* d,int id,int count,double* w){
 auto& p=ctx(d,id);
 if(!w||int(p.links.size())!=count)return 1;
 std::copy(p.link_wrenches.begin(),p.link_wrenches.end(),w);return 0;
}

// Called once at bind, never inside mj_step. Ownership is local to mjData;
// pads targeting the same geom share immutable geometry without GPU globals.
extern "C" int prepare_mesh_target_with_topology(const mjModel* m,mjData* d,int id,int faces,int policy,double* shape,const int*skin_tri){
 auto& p=ctx(d,id);
 try{
  if(p.target<0 || p.target>=m->ngeom || m->geom_type[p.target]!=mjGEOM_MESH || m->geom_dataid[p.target]<0)
   throw std::invalid_argument("select a named mjGEOM_MESH target backed by a mesh asset");
  const int body=m->geom_bodyid[p.target];
  if(body!=0){
   const double mass=m->body_mass[body];const auto* inertia=m->body_inertia+3*body;
   if(!(mass>0.) || !std::isfinite(mass))throw std::invalid_argument("target body mass must be finite and positive in kg; set <inertial mass=...>");
   for(int j=0;j<3;++j)if(!(inertia[j]>0.) || !std::isfinite(inertia[j]) || inertia[j]>(1.+1.e-10)*(inertia[(j+1)%3]+inertia[(j+2)%3]))
    throw std::invalid_argument("target principal inertias must be finite, positive and obey the triangle inequality in kg m^2");
  }
  if(p.group && policy!=0)throw std::invalid_argument("meshes requires disabled native mesh contact");
  const bool static_g1=p.chips==112 && p.target>=0 && m->geom_type[p.target]==mjGEOM_MESH && m->geom_bodyid[p.target]==0 && policy==0;
  if(p.bound || faces<1 || !shape || (p.chips!=9 && !static_g1 && !p.group))throw std::runtime_error("G1 mesh requires a world-fixed target with native contact disabled");
  if(policy!=0 && policy!=1 && policy!=2 && policy!=3)throw std::runtime_error("explicit mesh environment policy required");
  auto host=p.group?p.group->build(m,id,p.target):tactile::mesh::mesh_from_model(m,p.target);
  // policy 0: no native object/environment collision; policy 1: verified convex;
  // policy 2: explicit convex-hull environmental proxy, never tactile geometry.
  int pad_body=m->site_bodyid[p.site];
  auto is_target_part=[&](int geom){return geom==p.target || (policy==3 && m->geom_bodyid[geom]==m->geom_bodyid[p.target]);};
  for(int geom=0;geom<m->ngeom;++geom)if(m->geom_bodyid[geom]==pad_body){
   for(int part=0;part<m->ngeom;++part)if(is_target_part(part))
    if((m->geom_contype[geom]&m->geom_conaffinity[part]) ||
       (m->geom_contype[part]&m->geom_conaffinity[geom]))
     throw std::runtime_error("native pad/mesh or decomposition contact masks must be disabled");
   for(int pair=0;pair<m->npair;++pair)
    if((m->pair_geom1[pair]==geom&&is_target_part(m->pair_geom2[pair])) ||
       (m->pair_geom2[pair]==geom&&is_target_part(m->pair_geom1[pair])))
     throw std::runtime_error("explicit native pad/mesh contact pair is forbidden");
  }
  if(policy==0 || policy==3)for(int pair=0;pair<m->npair;++pair)
   if(m->pair_geom1[pair]==p.target||m->pair_geom2[pair]==p.target)
    throw std::runtime_error("disabled environment policy forbids explicit native target pairs");
  if((policy==0 || policy==3) && (m->geom_contype[p.target] || m->geom_conaffinity[p.target]))
   throw std::runtime_error("disabled environment policy requires contype=conaffinity=0");
  auto verify_convex=[&](const tactile::mesh::HostMesh& host){
   auto view=host.view();
   for(size_t f=0;f<host.triangles.size();++f){
    if(host.face_patch[f]!=int(f))continue;
    auto normal=host.face_normal[f],origin=host.vertices[host.triangles[f].v[0]];
    double guard=512*tactile::mesh::Epsilon*(1+host.radius+tactile::mesh::length(origin));
    std::vector<int> todo{0};
    while(!todo.empty()){
     const auto& node=host.nodes[todo.back()];todo.pop_back();
     double upper=0;for(int a=0;a<3;++a)upper+=normal[a]*((normal[a]>=0?node.hi[a]:node.lo[a])-origin[a]);
     if(upper<=guard)continue;
     if(node.count){
      for(int k=0;k<node.count;++k)for(int v:host.triangles[host.order[node.first+k]].v)
       if(tactile::mesh::dot(normal,tactile::mesh::sub(host.vertices[v],origin))>guard)
        throw std::runtime_error("nonconvex mesh: exact_convex environment policy is invalid");
     }else {todo.push_back(node.left);todo.push_back(node.right);}
    }
   }
  };
  if(policy==1)verify_convex(host);
  if(policy==3){
   auto native_piece=[&](int part){
    if(m->geom_contype[part] || m->geom_conaffinity[part])return true;
    for(int pair=0;pair<m->npair;++pair)if(m->pair_geom1[pair]==part || m->pair_geom2[pair]==part)return true;
    return false;
   };
   int pieces=0;
   for(int part=0;part<m->ngeom;++part)if(part!=p.target && is_target_part(part) &&
       native_piece(part)){
    int type=m->geom_type[part];
    if(type==mjGEOM_MESH)verify_convex(tactile::mesh::mesh_from_model(m,part));
    else if(type<mjGEOM_SPHERE || type>mjGEOM_BOX)throw std::runtime_error("environment decomposition must contain convex primitives or verified convex meshes");
    ++pieces;
   }
   if(!pieces)throw std::runtime_error("convex_decomposition requires explicit native collision pieces on the same body");
  }
  std::shared_ptr<tactile::mesh::DeviceOwner> geometry;
  for(int other=0;other<m->nplugin;++other)if(other!=id && d->plugin_data[other] && m->plugin[other]==m->plugin[id]){
   auto& peer=ctx(d,other);
   if(!p.group && !peer.group && peer.target==p.target && peer.mesh_context)geometry=peer.mesh_context->geometry;
  }
  if(!geometry)geometry=std::make_shared<tactile::mesh::DeviceOwner>(host);
  const char* curvature=std::getenv("TACTILE_MESH_CURVATURE_CAP");
  bool cap=!(curvature && !std::strcmp(curvature,"0"));
  p.mesh_context=std::make_unique<tactile::mesh::ContextOwner>(geometry,faces,cap,skin_tri,p.chips==112);
  if(p.group)p.group->bind(*p.mesh_context,p.nfull,p.chips==9);
  p.mesh_environment_policy=policy;
  std::fill_n(shape,6,0.);shape[1]=p.mesh_context->handle();p.mesh_error.clear();return 0;
 }catch(const std::exception& e){p.mesh_error=e.what();return -1;}
}
extern "C" int prepare_mesh_target(const mjModel*m,mjData*d,int id,int faces,int policy,double*shape){return prepare_mesh_target_with_topology(m,d,id,faces,policy,shape,nullptr);}
// Bind-time read-only alias for optional untimed recording; no transfer or allocation.
extern "C" unsigned long long mesh_exact_face_force_pointer(mjData*d,int id){
 auto&p=ctx(d,id);return p.mesh_context&&p.mesh_context->host.exact_ipc?
 reinterpret_cast<unsigned long long>(p.mesh_context->host.prim_nodal):0ull;
}
extern "C" int mesh_target_error(mjData* d,int id,char* dst,int capacity){
 auto& p=ctx(d,id);if(!dst||capacity<1)return -1;
 std::snprintf(dst,capacity,"%s",p.mesh_error.c_str());return 0;
}
extern "C" int mesh_recovery_counts(mjData* d,int id,int* counts){
 if(!counts)return -1;
 auto& p=ctx(d,id);counts[0]=p.search_scratch.pure_refresh32_count;counts[1]=p.pure_pose4_count;return 0;
}
extern "C" int mesh_target_info(mjData* d,int id,double* out){
 auto& p=ctx(d,id);if(!p.mesh_context||!out)return -1;
 auto& owner=*p.mesh_context->geometry;
 out[0]=owner.view.nv;out[1]=owner.view.nf;out[2]=owner.view.nn;
 out[3]=owner.report.build_ms;out[4]=owner.report.volume_mm3;out[5]=p.mesh_environment_policy;
 out[6]=owner.report.removed_degenerate;out[7]=owner.report.repaired_faces;
 return 0;
}
extern "C" __global__ void mesh_build_caches(Layout);
__global__ void mesh_bounds_probe_kernel(Layout a,tactile::mesh::MeshView mesh,double* out,int mode){
 using namespace tactile::mesh;
 int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=a.nface)return;
 Vec face[6]{};for(int c=0;c<3;++c){int n=a.tri[3*f+c];
  for(int j=0;j<3;++j)for(int k=0;k<3;++k)face[c][j]+=a.pose[3*j+k]*(a.X[3*n+k]+a.u[3*n+k]-a.pose[9+k]);}
 if(mode>=4)for(int c=0;c<3;++c){int n=a.tri[3*f+c];
  for(int j=0;j<3;++j)for(int k=0;k<3;++k)face[3+c][j]+=a.previous_pose[3*j+k]*(a.X[3*n+k]+a.previous[3*n+k]-a.previous_pose[9+k]);}
 double cached=mode==5?tactile::mesh::cached_sweep_lower(reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1])),f,face):0.;
 auto b=cached>0.?Interval{cached,INFINITY,0,true}:hull_mesh(mesh,face,mode>=4?6:3,mode!=0,mode>=2);
 double* row=out+8*f;
 row[0]=b.lower;row[1]=b.upper;row[2]=b.valid;row[3]=b.nodes_visited;
 row[4]=b.triangles_tested;row[5]=b.iterations;row[6]=b.support_exit;row[7]=mode>=4?(cached>0.):f;
}
extern "C" int mesh_probe_bounds(mjData* d,int id,double* out,int seed_upper){
 auto& p=ctx(d,id);if(!p.mesh_context||(seed_upper!=3&&!out))return -1;
 Layout a=p.a;a.u=p.mem.comm;
 if(seed_upper==3){mesh_build_caches<<<(a.nface+31)/32,32,0,p.stream>>>(a);return int(cudaGetLastError());}
 mesh_bounds_probe_kernel<<<(a.nface+63)/64,64,0,p.stream>>>(a,p.mesh_context->host.mesh,out,seed_upper);
 return int(cudaGetLastError());
}
__global__ void mesh_face_stats_kernel(const tactile::mesh::DeviceContext* c,double* out){
 int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=c->face_count)return;
 double* row=out+7*f;row[0]=f;row[1]=c->failure[f];row[2]=c->faces[f].continuous_lower;
 row[3]=c->faces[f].count;for(int k=0;k<3;++k)row[4+k]=c->pair_stats[3*f+k];
}
extern "C" int mesh_face_stats(mjData* d,int id,double* out){
 auto& p=ctx(d,id);if(!p.mesh_context||!out)return -1;
 mesh_face_stats_kernel<<<(p.a.nface+127)/128,128,0,p.stream>>>(p.mesh_context->device,out);return int(cudaGetLastError());
}
extern "C" int mesh_contact_diagnostics(mjData* d,int id,double* out){
 auto& p=ctx(d,id);if(!p.mesh_context||!out)return -1;
 std::vector<int> errors(p.mesh_context->host.face_count);
 auto e=cudaMemcpyAsync(errors.data(),p.mesh_context->host.failure,errors.size()*sizeof(int),cudaMemcpyDeviceToHost,p.stream);
 if(e!=cudaSuccess || cudaStreamSynchronize(p.stream)!=cudaSuccess)return -1;
 out[0]=std::count_if(errors.begin(),errors.end(),[](int x){return x!=0;});
 out[1]=p.mesh_context->geometry.use_count();
 out[2]=double(reinterpret_cast<unsigned long long>(p.mesh_context->geometry.get()));
 return 0;
}
extern "C" int bind_pilot(const mjModel* m,mjData* d,int id,const Layout* a,const TangentBuffers* t,const LinearMemory* mem,const double* rule,int nrule,double* wr,cudaStream_t st,const double* seed,const double* pose){
 auto& p=ctx(d,id);
 auto fail=[&](const char* reason){p.mesh_error=reason;return 1;};
 if(!a||!mem||p.nfull!=mem->nfull||nrule<=0)return fail("provide matching FEM node counts and a positive quadrature order");
 if(a->kind==tactile::Mesh){
  if(!p.mesh_context || m->geom_type[p.target]!=mjGEOM_MESH)return fail("prepare a named mjGEOM_MESH target before binding the pad");
  double shape[6];
  if(cudaMemcpy(shape,a->shape,sizeof(shape),cudaMemcpyDeviceToHost)!=cudaSuccess ||
     shape[1]!=p.mesh_context->handle())return fail("mesh handle mismatch: prepare the target for this mjData and pad");
 }
 if(p.group && a->kind!=tactile::Mesh)return fail("meshes requires a mesh pad");
 const bool plane=a->kind==tactile::Plane;
 const int expected=a->kind==tactile::Mesh?tactile::mesh::PairSlots*nrule:plane?3:3*nrule+(a->kind==tactile::Box?2*(36+8)+3:0);
 if(a->order!=expected || (p.chips==112 && !plane && a->kind!=tactile::Sphere && a->kind!=tactile::Box && !(a->kind==tactile::Mesh && (p.group || m->geom_bodyid[p.target]==0) && p.mesh_environment_policy==0)) ||
    (p.chips!=112 && plane))return fail("incompatible quadrature or target: select FR3 object geometry or a G1 fixed world mesh with native contact disabled");
 if(p.chips==112 && a->kind==tactile::Mesh && (!p.mesh_context->host.exact_ipc || p.mesh_context->host.pure_ipc)){
  try{bind_mesh_columns(p,*a);}catch(const std::exception& e){return fail(e.what());}
 }
 p.compensated_wrench=std::getenv("TACTILE_COMPENSATED_WRENCH")!=nullptr;
 if(!p.wrench_partial){
  p.wrench_tiles=std::min(128,(a->nface*a->order+127)/128);
  if(cudaMalloc(&p.wrench_partial,6*p.wrench_tiles*sizeof(double))!=cudaSuccess)return 1;
 }
 if(!p.links.empty() && !p.link_partial){
  p.link_tiles=std::min(128,(a->nface+3)/4);
  if(cudaMalloc(&p.link_partial,6*p.links.size()*p.link_tiles*sizeof(double))!=cudaSuccess)return 1;
 }
 if(!p.search_scratch.reserve(4ull*a->nface*a->order,3ull*a->nf,a->nface))return 1;
 const char* option=std::getenv("TACTILE_BOX_SOC");
 p.enable_soc=option && std::strcmp(option,"1")==0;
 // The public binding retains its original ABI prefix.
 p.timestep=m->opt.timestep;p.a={};std::memcpy(&p.a,a,offsetof(Layout,yeoh_bulk_MPa));p.a.mesh_exact_ipc=p.mesh_context && p.mesh_context->host.exact_ipc;p.a.mesh_pure_ipc=p.mesh_context && p.mesh_context->host.pure_ipc;p.a.mesh_pure_vf_curvature=std::getenv("TACTILE_PURE_VF_CURVATURE") && !std::strcmp(std::getenv("TACTILE_PURE_VF_CURVATURE"),"1");p.tangent.base=*t;p.mem=*mem;p.base_rule=rule;p.nrule=nrule;p.dev_wrench=wr;p.stream=st;p.bound=true;p.valid=false;
 const char* coupling=std::getenv("TACTILE_PLANE_TANGENT_COUPLING");
 if(plane && coupling){
  char* end=nullptr;double value=std::strtod(coupling,&end);
  if(end==coupling || *end || !(value>=0. && value<=1.))return 1;
  p.a.plane_coupling=float(value);
 }
 const char* damping=std::getenv("TACTILE_PATCH_DAMPING");
 p.a.patch_damping=damping && std::strcmp(damping,"1")==0;
 if(a->kind!=1 && a->kind!=tactile::Mesh && std::getenv("TACTILE_LAZY_FAN") && std::strcmp(std::getenv("TACTILE_LAZY_FAN"),"1")==0){
  if(!p.fan_cache && cudaMalloc(&p.fan_cache,20ull*a->nface*sizeof(double))!=cudaSuccess)return 1;
  if(cudaMemsetAsync(p.fan_cache,0,20ull*a->nface*sizeof(double),st)!=cudaSuccess)return 1;
  const char* air=std::getenv("TACTILE_SKIP_AIR_POINTS");p.a.skip_air_points=air && std::atoi(air)!=0;
  p.a.fan_seed_cache=p.fan_cache;p.a.fan_base=rule;p.a.fan_nrule=nrule;
  const char* band=std::getenv("TACTILE_FR3_EDGE_BAND");
  if(band && a->kind==2){
   p.a.fan_edge_band=std::max(0.,std::atof(band));
   const char* selection=std::getenv("TACTILE_FR3_FAN_SELECTION");
   if(selection && !std::strcmp(selection,"all"))p.a.fan_edge_band=-1.;
   else if(selection && !std::strcmp(selection,"edge"))p.a.fan_edge_band=-2.-p.a.fan_edge_band;
  }
 }
 double* state=d->plugin_state+m->plugin_stateadr[id];std::copy_n(seed,3*p.nfull,state);std::copy_n(pose,12,state+3*p.nfull);state[3*p.nfull+12]=0;return 0;
}
// Offline same-grid observer. The caller sets current/previous pose and
// displacement in this pad's stream; a failed solve never commits history.
// Graphs and their work buffers are owned by this pad's setup object until unbind.
// Configure before analysis, including the optional Python-side pair warm-up.
extern "C" int tactile_deterministic_solver(cudssConfig_t config){
 if(!config)return -1;
 int yes=1,actual=0;size_t written=0;
 auto status=cudssConfigSet(config,CUDSS_CONFIG_DETERMINISTIC_MODE,&yes,sizeof(yes));
 if(status!=CUDSS_STATUS_SUCCESS)return int(status);
 status=cudssConfigGet(config,CUDSS_CONFIG_DETERMINISTIC_MODE,&actual,sizeof(actual),&written);
 if(status!=CUDSS_STATUS_SUCCESS)return int(status);
 return written==sizeof(actual) && actual==yes?0:-1;
}
extern "C" int bind_lagged_cholesky(mjData* d,int id,const LinearMemory* solver){
 auto& p=ctx(d,id);if(!p.bound || !solver || !solver->handle || solver->nnz<=0 || solver->nfull!=p.nfull)return -1;
 if((p.a.mesh_pure_ipc || p.a.kind==tactile::CapsuleChain) && tactile_deterministic_solver(solver->config))return -1;
 p.search_scratch.lagged_spd=*solver;return 0;
}
extern "C" int lagged_cholesky_counts(mjData* d,int id,int* counts){
 if(!counts)return -1;
 auto& s=ctx(d,id).search_scratch;counts[0]=s.spd_attempts;counts[1]=s.spd_accepted;return 0;
}
extern "C" int bind_plane_dual_areas(mjData* data,int id,const int* free_index,const int* block_index,const float* area){
 auto& p=ctx(data,id);
 if(!p.a.surface_count || p.search_scratch.primary_graph || !free_index || !block_index || !area)return -1;
 p.a.surface_of_free=free_index;p.a.surface_of_block=block_index;p.a.surface_area=area;return 0;
}
extern "C" int bind_sample32(mjData* d,int id,float* force,float* hessian){
 auto& p=ctx(d,id);if(!p.bound || !force || !hessian || !p.a.element_offsets || p.a.kind==1)return -1;
 p.a.force32=force;p.a.hessian32=hessian;return 0;
}
extern "C" int bind_node_incidence(mjData* data,int id,const int* eoff,const int* eind,
 const int* foff,const int* find,int nsurf,const int* vertices,const int* inverse,float* samples){
 auto& p=ctx(data,id);
 if(!p.bound || p.search_scratch.primary_graph || !eoff || !eind || !foff || !find)return -1;
 p.a.element_offsets=eoff;p.a.element_corners=eind;p.a.face_offsets=foff;p.a.face_corners=find;
 p.a.surface_count=nsurf;p.a.surface_vertices=vertices;p.a.surface_index=inverse;p.a.plane_samples=samples;
 return 0;
}
extern "C" int set_box_search_options(mjData* d,int id,int moving,int cache,int pruning){
 auto& p=ctx(d,id);if(!p.bound || p.a.kind!=tactile::Box)return 1;
 p.a.moving_box_tangent=moving!=0;p.a.guarded_moving=moving==2;p.a.accepted_cache=cache!=0;p.a.prune_faces=pruning!=0;
 p.valid=false;return 0;
}
extern "C" int set_box_direction_options(mjData* d,int id,int psd,int early_lag,int reuse){
 auto& p=ctx(d,id);if(!p.bound || p.a.kind!=tactile::Box)return 1;
 if(reuse && !p.search_scratch.cached_lu.reserve(3*p.a.nf))return -2;
 p.a.project_search=psd!=0;p.a.early_lag=early_lag!=0;p.a.factor_reuse=reuse!=0;
 p.valid=false;return 0;
}
extern "C" int set_cached_lu_krylov(mjData* d,int id,int enabled){
 auto& p=ctx(d,id);if(!p.bound || p.search_scratch.primary_graph)return -1;
 if(enabled && !p.search_scratch.cached_lu.reserve(3*p.a.nf))return -2;
 p.a.factor_reuse=enabled!=0;return 0;
}
extern "C" int set_compact_features(mjData* d,int id,int enabled){
 auto& p=ctx(d,id);if(!p.bound || p.a.kind!=tactile::Box || p.search_scratch.primary_graph)return -1;
 auto& bits=p.search_scratch.feature_bits;
 if(enabled && !bits && cudaMalloc(&bits,p.a.nface*sizeof(*bits))!=cudaSuccess)return -2;
 p.a.feature_bits=enabled?bits:nullptr;p.valid=false;return 0;
}
extern "C" int set_edge_mollifier_threshold(mjData* data,int id,double value){
 auto& p=ctx(data,id);
 if(!p.bound || p.a.kind!=tactile::Box || !(value>0.) || !std::isfinite(value))return 1;
 p.a.edge_threshold=value;p.valid=false;return 0;
}
// MuJoCo 4.0.1 does not dispatch plugin callbacks from mj_getState/mj_setState.
// The public session bridge flushes committed device history only at explicit
// snapshot boundaries. The native eager policy remains available to raw ABI users.
extern "C" int prepare_tactile_snapshot(const mjModel* m,mjData* d,int id){
 auto& p=ctx(d,id);
 if(!p.bound || !p.resident || !p.history_ready)return 0;
 double* state=d->plugin_state+m->plugin_stateadr[id];const size_t bytes=3*p.nfull*sizeof(double);
 auto rc=cudaMemcpyAsync(state,p.a.previous,bytes,cudaMemcpyDeviceToHost,p.stream);
 if(rc==cudaSuccess && p.chips==9)rc=cudaMemcpyAsync(state+3*p.nfull+13,p.a.anchor_offset,bytes,cudaMemcpyDeviceToHost,p.stream);
 if(rc==cudaSuccess)rc=cudaStreamSynchronize(p.stream);
 return int(rc);
}
extern "C" int restore_tactile_snapshot(mjData* d,int id){
 if(ctx(d,id).group)ctx(d,id).group->published=false;
 auto& p=ctx(d,id);p.just_committed=false;p.recover_iterate=false;p.history_ready=false;p.velocity_valid=false;p.valid=false;p.emitted=-1;p.field_call=-1;
 p.last_field_step=-1;p.field_count=0;p.last_field.clear();return 0;
}
// Diagnostic field views are resolved at the API boundary. Graph capture keys
// include the working slot. No pointer in an already captured graph is changed.
extern "C" int enable_history_ring(mjData* d,int id){
 auto& p=ctx(d,id);if(!p.bound || !p.resident || p.history_ready)return -1;
 p.rotate_history=true;return 0;
}
extern "C" const double* pad_history_view(mjData* d,int id,int which){
 auto& p=ctx(d,id);if(!p.bound)return nullptr;
 if(which==1)return p.a.previous;
 if(which==3)return p.a.previous_pose;
 if(p.just_committed && !(p.materialized_views & (1u<<which))){
  // Preserve separate writable views of working and committed states. This
  // materialization is only requested by explicit external state inspection.
  auto* dest=which==0?p.mem.comm:const_cast<double*>(p.a.pose);
  const auto* src=which==0?p.a.previous:p.a.previous_pose;
  auto size=which==0?3ull*p.nfull:12ull;
  if(cudaMemcpyAsync(dest,src,size*sizeof(double),cudaMemcpyDeviceToDevice,p.stream)!=cudaSuccess || cudaStreamSynchronize(p.stream)!=cudaSuccess)return nullptr;
  p.materialized_views|=1u<<which;
 }
 return which==0?p.mem.comm:p.a.pose;
}
extern "C" int set_tactile_residency(const mjModel* m,mjData* d,int id,int on){
 auto& p=ctx(d,id);if(!p.bound)return -1;
 if(!on && p.resident && prepare_tactile_snapshot(m,d,id))return -2;
 p.resident=on!=0;p.history_ready=false;p.valid=false;return 0;
}
extern "C" int tactile_field_snapshot(mjData* d,int id,int restore,int* info,double* field){
 auto& p=ctx(d,id);if(!p.bound || !info || !field)return -1;
 if(restore){
  p.last_field_step=info[0];p.field_count=info[1];p.field_call=-1;
  if(info[0]>=0)p.last_field.assign(field,field+3*p.chips);
  else p.last_field.clear();
 }else{
  info[0]=p.last_field_step;info[1]=p.field_count;
  if(p.last_field.size()==size_t(3*p.chips))std::copy(p.last_field.begin(),p.last_field.end(),field);
 }
 return 0;
}
extern "C" int tactile_velocity_snapshot(mjData* d,int id,int restore,int* valid,double* data,int count){
 auto& p=ctx(d,id);if(!p.bound || !valid || count!=3*p.nfull || !data)return -1;
 if(restore){
  if(*valid && (!p.older || !p.a.safe_seed))return -2;
  p.velocity_valid=*valid!=0;
  if(!*valid)return 0;
  if(cudaMemcpyAsync(p.older,data,sizeof(double)*count,cudaMemcpyHostToDevice,p.stream)!=cudaSuccess)return -3;
 }else{
  *valid=p.a.safe_seed && p.velocity_valid;
  if(!*valid)return 0;
  if(cudaMemcpyAsync(data,p.older,sizeof(double)*count,cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess)return -3;
 }
 return int(cudaStreamSynchronize(p.stream));
}
extern "C" int read_grid_traffic(mjData* d,int id,unsigned long long* bytes){
 if(!bytes)return -1;
 auto& p=ctx(d,id);bytes[0]=p.grid_upload_bytes;bytes[1]=p.grid_download_bytes;return 0;
}
extern "C" int set_chain_search_options(mjData* data,int id,int mask){
 auto& p=ctx(data,id);if(!p.bound || p.a.kind!=tactile::CapsuleChain)return -1;
 p.a.chain_candidates=mask!=0;
 const char* parallel=std::getenv("TACTILE_PARALLEL_CHAIN_CCD");
 p.a.parallel_chain_roots=parallel && std::atoi(parallel)!=0;p.valid=false;return 0;
}
extern "C" int set_plane_search_merit(mjData* d,int id,int enabled){
 auto& p=ctx(d,id);if(!p.bound || p.a.kind!=tactile::Plane)return 1;
 p.a.plane_merit=enabled!=0;p.a.friction_continuation=enabled==2;p.valid=false;return 0;
}
extern "C" int configure_g1_delivery(mjData* d,int id,int stride,int native_support){
 auto& p=ctx(d,id);
 if(!p.bound || p.chips!=112 || stride<=0 || (native_support!=0 && native_support!=1))return 1;
 p.hall_stride=stride;p.native_observation_only=native_support;
 p.last_field.resize(3*p.chips);p.last_field_step=-1;p.field_count=0;p.field_call=-1;
 return 0;
}
extern "C" int read_g1_delivery(mjData* d,int id,int* observed){
 auto& p=ctx(d,id);if(!observed || p.chips!=112)return 1;
 observed[0]=p.last_field_step;observed[1]=p.field_count;return 0;
}
extern "C" int bind_finger_block_diagonal(mjData* d,const LinearMemory* matrix){
 auto& a=ctx(d,0);auto& b=ctx(d,1);
 if(a.chips!=9 || b.chips!=9 || a.a.nf!=b.a.nf || !a.a.factor_reuse || !b.a.factor_reuse ||
    !matrix || matrix->nnz!=2*a.search_scratch.lagged_spd.nnz || matrix->nnz!=2*b.search_scratch.lagged_spd.nnz)return -1;
 a.pair_linear=*matrix;
 if(std::getenv("TACTILE_WARM_FR3")){
  LinearMemory* matrices[]={&a.mem,&b.mem};
  SearchScratch* scratch[]={&a.search_scratch,&b.search_scratch};
  try{return fr3_pair_krylov(a.pair_linear,matrices,scratch,3*a.a.nf,
                            a.search_scratch.lagged_spd.nnz,a.stream,&a.pair_exec,true);}
  catch(const std::exception& e){std::fprintf(stderr,"pair warm-up: %s\n",e.what());return -1;}
 }
 return 0;
}
extern "C" int paired_linear_calls(mjData* d){return ctx(d,0).pair_calls;}
extern "C" int prewarm_finger_graph(const mjModel* model,mjData* d,int id){
 auto& p=ctx(d,id);if(!p.bound || p.chips!=9)return -1;if(p.a.mesh_pure_ipc)return 0;
 if(p.a.kind==tactile::CapsuleChain){
  double origin[3];
  for(size_t j=0;j<p.links.size();++j)world_pose(d,p,p.link_poses.data()+12*j,origin,p.links[j]);
  size_t k=p.link_poses.size();auto* target=const_cast<double*>(p.a.shape)+7;
  cuda_ok(cudaMemcpyAsync(target,p.link_poses.data(),k*sizeof(double),cudaMemcpyHostToDevice,p.stream));
  cuda_ok(cudaMemcpyAsync(target+k,target,k*sizeof(double),cudaMemcpyDeviceToDevice,p.stream));
 }
 return submit_primary_graph(p.a,&p.tangent,p.mem,p.search_scratch,p.stream,false,true);
}
extern "C" void initial_seed_diagnostic(mjData* d,int id,double* out){
 auto& p=ctx(d,id);
 // Reuse the explicit trace read, including after commit invalidates the wrench.
 if(!p.primary_exit_code)load_trace(p);
 std::copy_n(p.initial_seed,3,out);out[3]=p.primary_exit_code;
}
extern "C" int bind_search_graphs(mjData* d,int id,cudaGraphExec_t refresh,cudaGraphExec_t solve,cudaGraphExec_t unpack){
 auto& p=ctx(d,id);
 if(!p.bound || !refresh || !solve || !unpack)return 1;
 auto& w=p.search_scratch;w.mg_refresh=refresh;w.mg_solve=solve;w.mg_unpack=unpack;return 0;
}
extern "C" int bind_krylov_backup(mjData* d,int id,cudaGraph_t start,cudaGraph_t iteration,cudaGraph_t post,const int* live){
 auto& w=ctx(d,id).search_scratch;
 if(!start || !iteration || !post || !live || w.primary_graph)return -1;
 w.backup_start=start;w.backup_iteration=iteration;w.backup_post=post;w.backup_live=live;
 return 0;
}
extern "C" int bind_mg_half_iteration(mjData* d,int id,cudaGraph_t head,cudaGraph_t tail,const int* needed){
 auto& w=ctx(d,id).search_scratch;
 if(!head || !tail || !needed || w.primary_graph)return -1;
 w.half_head=head;w.half_tail=tail;w.half_needed=needed;return 0;
}
extern "C" int bind_mg_block_pattern(mjData* d,int id,const int* row,const int* col,int n){
 auto& p=ctx(d,id);
 if(!p.bound || !row || !col || n!=p.a.nf || p.search_scratch.primary_graph)return -1;
 p.search_scratch.bsr_row=row;p.search_scratch.bsr_col=col;return 0;
}

extern "C" int bind_mg_iteration_history(mjData* d,int id,const int* iterations,int* reusable){
 auto& w=ctx(d,id).search_scratch;
 if(!iterations || !reusable || w.primary_graph)return -1;
 w.mg_iterations=iterations;w.mg_reusable=reusable;return 0;
}
extern "C" int bind_adaptive_mg(mjData* d,int id,cudaGraph_t numeric,cudaGraph_t normalize,float* eta,int* counters,int blocks,float* snapshot,int reuse){
 auto& p=ctx(d,id);auto& w=p.search_scratch;
 if(!numeric || !normalize || !counters || !snapshot || blocks<=0)return -1;
 w.mg_numeric=numeric;w.mg_normalize=normalize;w.mg_eta=eta;w.mg_refreshed=counters;
 if(reuse && (p.a.kind!=tactile::Plane || !p.a.surface_count))return -1;
 if(reuse && !w.mg_saved_u && cudaMalloc(&w.mg_saved_u,3ull*p.nfull*sizeof(double))!=cudaSuccess)return -2;
 if(reuse && !w.mg_active_saved && cudaMalloc(&w.mg_active_saved,p.a.nface*p.a.order)!=cudaSuccess)return -2;
 w.mg_last_matrix=snapshot;w.mg_blocks=blocks;w.mg_reuse=reuse!=0;return 0;
}
extern "C" int bind_search_leaves(mjData* d,int id,cudaGraph_t refresh,cudaGraph_t start,cudaGraph_t iter,cudaGraph_t unpack,const int* live){
 auto& w=ctx(d,id).search_scratch;
 if(!refresh||!start||!iter||!unpack||!live)return -1;
 w.mg_source[0]=refresh;w.mg_source[1]=start;w.mg_source[2]=iter;w.mg_source[3]=unpack;w.krylov_live=live;return 0;
}
extern "C" int configure_online_physics(mjData* d,int id,double thickness,double tolerance,int seed,int ccd,int fp32){
 auto& p=ctx(d,id);
 const char* local_seed=std::getenv("TACTILE_PLANE_LOCAL_SEED");
 p.plane_local_seed=local_seed && local_seed[0]=='1';
 if(!p.bound || !std::isfinite(thickness) || !(thickness>0.) || !std::isfinite(tolerance) || !(tolerance>0.))return -1;
 p.search_scratch.clear_graphs();
 p.search_scratch.primary_graph=nullptr;
 if(seed && !p.older && cudaMalloc(&p.older,sizeof(double)*3*p.nfull)!=cudaSuccess)return -2;
 if(seed>=3 && !p.competing && cudaMalloc(&p.competing,sizeof(double)*(3*p.nfull+9))!=cudaSuccess)return -2;
 const char* spread=std::getenv("TACTILE_FR3_LOCAL_SEED");
 p.predictor_radius_mm=(p.chips==9 && spread)?std::max(0.,std::atof(spread)):0.;
 p.recover_iterate=false;p.seed_scheme=seed;p.velocity_valid=false;p.a.dh_mm=thickness;p.a.stop_N=tolerance;p.a.safe_seed=seed!=0;p.a.contact_predictor=seed==2;p.a.ccd_search=ccd!=0;p.a.fast_witness=fp32!=0;p.a.feature_float=std::getenv("TACTILE_FEATURE32") && std::getenv("TACTILE_FEATURE32")[0]=='1';p.a.fan_float=std::getenv("TACTILE_FAN32") && std::getenv("TACTILE_FAN32")[0]=='1';p.a.float_residual=p.search_scratch.float_residual;p.valid=false;return 0;
}
extern "C" int configure_newton_graph(mjData* d,int id,int enabled){
 auto& p=ctx(d,id);
 if(!p.bound)return -1;
 p.search_scratch.clear_graphs();
 if(enabled && !p.staging){
  if(cudaMallocHost(&p.staging,sizeof(Pilot::Output))!=cudaSuccess)return -2;
  if(cudaEventCreateWithFlags(&p.join,cudaEventDisableTiming)!=cudaSuccess)return -2;
 }
 p.search_scratch.primary_graph=nullptr;p.search_scratch.graph_enabled=enabled!=0;
 p.valid=false;return 0;
}
extern "C" int bind_local_hall(mjData* d,int id,int tiles,const int* order,const int* starts,const int* sizes,
 const int* offsets,const int* chips,float3* rest,float3* moments,float3* baseline){
 auto& p=ctx(d,id);auto& h=p.hall;
 if(!h.nt || p.chips!=112 || tiles<=0)return -1;
 RelativePose I{};I.r[0]=I.r[4]=I.r[8]=1.f;
 if(cudaMemsetAsync(const_cast<float3*>(h.u),0,p.nfull*sizeof(float3),p.stream)!=cudaSuccess ||
    cudaMemsetAsync(h.invalid,0,sizeof(int),p.stream)!=cudaSuccess ||
    emit_film_source(h.nt,h.X,h.tet,h.grad,h.volume,h.rule,h.u,p.source,rest,moments,h.invalid,p.stream)!=cudaSuccess ||
    cudaEventRecord(h.ready,p.stream)!=cudaSuccess ||
    single_readout({rest,moments,14*h.nt,h.ready},I,h.sensors,p.chips,h.scratch_self,baseline,p.stream)!=cudaSuccess)return -2;
 int invalid=0;
 if(cudaMemcpyAsync(&invalid,h.invalid,sizeof(int),cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess ||
    cudaStreamSynchronize(p.stream)!=cudaSuccess || invalid)return -2;
 p.local_hall={tiles,order,starts,sizes,offsets,chips,rest,moments,baseline};
 return 0;
}
extern "C" int bind_ordered_hall(mjData* d,int id,float3* partials,const int* offsets,const int* entries){
 auto& bin=ctx(d,id).local_hall;
 if(!bin.tiles || !partials || !offsets || !entries)return -1;
 bin.partials=partials;bin.chip_offsets=offsets;bin.chip_entries=entries;return 0;
}
extern "C" int cutoff_guard_status(mjData* d,int id,double* peak){
 auto& p=ctx(d,id);
 if(!p.bound || !peak)return -1;
 *peak=p.film_peak_mm;
 return p.local_hall.tiles && p.cutoff_guard;
}
extern "C" int magnetic_contract(mjData* d,int id,int* local,int* polar){
 auto& p=ctx(d,id);
 if(!p.bound || !p.hall.nt || !local || !polar)return -1;
 *local=p.local_hall.tiles!=0;*polar=p.source.polar_rotation;
 return 0;
}
extern "C" int configure_lean_output(mjData* d,int id,int enabled){
 ctx(d,id).lean_output=enabled!=0;return 0;
}
extern "C" int audit_newton_graph(mjData* d,int id,int* out){
 return primary_graph_counts(ctx(d,id).search_scratch,out);
}
extern "C" int bind_mg_ridge_trace(mjData* d,int id,float* trace){
 auto& w=ctx(d,id).search_scratch;if(w.primary_graph)return -1;w.mg_ridge_trace=trace;return 0;
}
extern "C" int bind_mg_round_probe(mjData* d,int id,int* probe){
 auto& w=ctx(d,id).search_scratch;
 if(w.primary_graph)return -1;
 w.mg_round_probe=probe;return 0;
}
extern "C" int primary_exit_info(mjData* d,int id,int* out){
 if(!out)return -1;
 auto& p=ctx(d,id);out[0]=p.primary_exit_code;out[1]=p.primary_failed_rounds;return 0;
}
extern "C" int graph_execution_counts(mjData* d,int id,int* result){
 auto& w=ctx(d,id).search_scratch;
 if(!result)return -1;
 result[0]=w.graph_primary_calls;result[1]=w.graph_completions;result[2]=w.graph_recoveries;return 0;
}
extern "C" int read_primary_phases(SearchScratch&,double*);
extern "C" int graph_phase_times(mjData* d,int id,double* out){return read_primary_phases(ctx(d,id).search_scratch,out);}
extern "C" int paired_graph_counts(mjData* d,int id,int* out){
 if(!out)return -1;auto& p=ctx(d,id);out[0]=p.joined_steps;out[1]=p.join_retries;return 0;
}
extern "C" cudaError_t elastic_pair_trial(const Layout*,const Layout*,int,cudaStream_t,cudaStream_t);
extern "C" int measure_pair_elastic(mjData* d,int mode){
 auto& left=ctx(d,0);auto& right=ctx(d,1);
 if(!left.bound || !right.bound || left.chips!=9 || right.chips!=9)return -1;
 return elastic_pair_trial(&left.a,&right.a,mode,left.stream,right.stream);
}
extern "C" int primary_lu_stats(SearchScratch&,int*);
extern "C" int native_lu_stats(mjData* d,int id,int* out){
 auto& p=ctx(d,id);load_trace(p);return primary_lu_stats(p.search_scratch,out);
}
// Caller subtracts consecutive integer counters, which include retries.
extern "C" int pilot_work_totals(mjData* d,int id,double* out){
 auto& p=ctx(d,id);load_trace(p);auto& w=p.search_scratch;
 out[0]=w.passes;out[1]=w.assessments;out[2]=w.rejected_trials;out[3]=w.linear_checks;
 out[4]=w.last_defect;out[5]=w.peak_defect;w.peak_defect=0.;
 return 0;
}
extern "C" int native_search_counts(mjData* d,int id,int* out){
 if(!out)return 1;
 load_trace(ctx(d,id));const auto& v=ctx(d,id).search_scratch;
 out[0]=v.graph_calls;out[1]=v.graph_fallbacks;out[2]=v.coupled_rounds;out[3]=v.lagged_rounds;return 0;
}
extern "C" int bind_bulk_yeoh(mjData* data,int id,double c2) {
 auto& p=ctx(data,id);
 if(!p.bound || !std::isfinite(c2) || c2<0.)return -1;
 p.a.yeoh_bulk_MPa=c2;p.valid=false;return 0;
}
extern "C" cudaError_t equilibrium_mode(const Layout*,const int*,cudaStream_t,const double*);
extern "C" cudaError_t assemble_tangent(const Layout*,const void*,cudaStream_t);
// Diagnostic sampling at an explicitly supplied displacement. Caller owns both buffers.
// No history advances and no robot-step callbacks are invoked.
extern "C" int inspect_plane_linearization(mjData* data,int id,double* residual,int dofs,int with_matrix){
 auto& p=ctx(data,id);
 if(!p.bound || p.a.kind!=tactile::Plane || !residual || dofs!=3*p.a.nf)return -1;
 Layout a=p.a;a.u=p.mem.comm;
 if(with_matrix&2){a.fast_witness=false;a.plane_direct=false;}
 if(with_matrix&4)a.eta=0.;
 if(with_matrix&8)a.mu=0.;
 if(equilibrium_mode(&a,p.mem.face_free,p.stream,nullptr)!=cudaSuccess)return -2;
 if(with_matrix&16){
  a.plane_direct=true;
  plane_vertex_sample<<<(a.surface_count+127)/128,128,0,p.stream>>>(a);
 }
 if((with_matrix&1) && assemble_tangent(&a,&p.tangent,p.stream)!=cudaSuccess)return -3;
 return cudaMemcpyAsync(residual,a.nodal,sizeof(double)*dofs,cudaMemcpyDeviceToDevice,p.stream);
}
extern "C" int configure_mesh_scan(mjData* data,int id,int linear){
 auto& p=ctx(data,id);if(!p.mesh_context)return -1;
 p.mesh_context->host.linear_scan=linear!=0;
 cudaMemsetAsync(p.mesh_context->host.faces,0,p.a.nface*sizeof(tactile::mesh::FaceCache),p.stream);
 return int(cudaMemcpyAsync(p.mesh_context->device,&p.mesh_context->host,sizeof(p.mesh_context->host),cudaMemcpyHostToDevice,p.stream));
}
static int inspect_mesh_contact_path(mjData* data,int id,double* out,const double* anchor,int mode){
 auto& p=ctx(data,id);if(!p.bound||p.a.kind!=tactile::Mesh||!out)return -1;
 Layout a=p.a;a.u=p.mem.comm;
 if(mode>=0){a.fast_witness=mode!=0;if(mode==1)a.element_offsets=nullptr;}
 if(anchor)cudaMemcpyAsync(a.anchor_offset,anchor,3*p.nfull*sizeof(double),cudaMemcpyDeviceToDevice,p.stream);
 if(equilibrium_mode(&a,p.mem.face_free,p.stream,nullptr)!=cudaSuccess)return -2;
 size_t at=0;auto copy=[&](const double* src,size_t n){auto e=cudaMemcpyAsync(out+at,src,n*sizeof(double),cudaMemcpyDeviceToDevice,p.stream);at+=n;return e;};
 size_t nq=size_t(a.nface)*a.order;
 if(copy(a.nodal,3*a.nf)||copy(a.force,3*nq)||copy(a.hessian,9*nq)||copy(a.scalars,3*nq)||copy(a.point,3*nq)||copy(a.friction,3*nq)||copy(a.normals,4*nq))return -3;
 return 0;
}
extern "C" int inspect_mesh_contact(mjData*data,int id,double*out,const double*anchor){return inspect_mesh_contact_path(data,id,out,anchor,-1);}
// Diagnostic only: same preallocated output and unchanged production dispatch.
extern "C" int inspect_mesh_contact_mode(mjData*data,int id,double*out,const double*anchor,int mode){if(mode<0||mode>2)return -4;return inspect_mesh_contact_path(data,id,out,anchor,mode);}
extern "C" int inspect_frozen_contact(mjData* data,int id,double* out){
 auto& p=ctx(data,id);if(!p.bound||!out||(p.a.kind!=tactile::Plane&&p.a.kind!=tactile::Box))return -1;
 Layout a=p.a;a.u=p.mem.comm;a.fast_witness=0;
 if(a.kind==tactile::Box)fan_rule_cache<<<(a.nface+3)/4,128,0,p.stream>>>(a.nface,p.nrule,a.tri,a.X,a.u,a.pose,a.kind,a.shape,p.base_rule,(double*)a.weights,a.fan_seed_cache,a.dh_mm,a.fan_edge_band);
 if(equilibrium_mode(&a,p.mem.face_free,p.stream,nullptr)!=cudaSuccess)return -2;
 size_t nq=size_t(a.nface)*a.order;
 return int(cudaMemcpyAsync(out,a.force,3*nq*sizeof(double),cudaMemcpyDeviceToDevice,p.stream));
}
extern "C" int prescribed_plane_budget(mjData* data,int id,double dt,double mu,
                                            double wrench[6],NewtonLog* trace,int budget_ms){
 auto& p=ctx(data,id);
 if(!p.bound || p.a.kind!=tactile::Plane || !(dt>=0.) || !(mu>=0.) || !trace || !wrench)return -1;
 Layout a=p.a;
 a.eta=dt>0.?p.a.eta*p.timestep/dt:0.;
 a.mu=mu;
 int status=native_nonlinear_workspace(&a,&p.tangent,&p.mem,trace,p.stream,std::clamp(budget_ms,1,170000),nullptr,&p.search_scratch,false);
 if(status)return status;
 accumulate_wrench(p,a);
 if(cudaMemcpyAsync(wrench,p.dev_wrench,6*sizeof(double),cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess
    || cudaStreamSynchronize(p.stream)!=cudaSuccess)return -2;
 return 0;
}
extern "C" int prescribed_plane_equilibrium(mjData* data,int id,double dt,double mu,
                                            double wrench[6],NewtonLog* trace){
 return prescribed_plane_budget(data,id,dt,mu,wrench,trace,170000);
}
extern "C" int native_last_trace(mjData* data,int id,NewtonLog* out){
 if(!out)return -1;
 load_trace(ctx(data,id));*out=ctx(data,id).trace;return 0;
}
// Quasistatic instrumented spherical indentation. The caller owns the committed
// history and may retry a shorter increment. A second Newton solve checks the
// refreshed surface quadrature at the accepted shape.
__global__ void relax_fan_iterate(int n,const double* saved,double* updated){
 const int i=128*blockIdx.x+threadIdx.x;
 if(i<n)updated[i]=saved[i]+.5*(updated[i]-saved[i]);
}
extern "C" int prescribed_calibration_sphere(mjData* data,int id,double wrench[6],
        NewtonLog* logs,int capacity,int* passes,double* outer_seed) {
 auto& p=ctx(data,id);
 if(!p.bound || p.chips!=112 || p.a.kind!=tactile::Sphere || !wrench || !logs || !passes || !outer_seed || capacity<2 || capacity>64)return -1;
 Layout a=p.a;
 a.eta=0.;
 a.anchor_offset=nullptr;
 *passes=0;
 const auto start=std::chrono::steady_clock::now();
 for(int k=0;k<capacity;++k){
   const int remaining=170000-int(std::chrono::duration<double,std::milli>(
                                        std::chrono::steady_clock::now()-start).count());
   if(remaining<=0)return -3;
   fan_rule_cache<<<(a.nface+3)/4,128,0,p.stream>>>(a.nface,p.nrule,a.tri,a.X,a.u,a.pose,
                            a.kind,a.shape,p.base_rule,const_cast<double*>(a.weights),a.fan_seed_cache,a.dh_mm,a.fan_edge_band);
   if(cudaPeekAtLastError()!=cudaSuccess)return -2;
   if(k>0 && cudaMemcpyAsync(outer_seed,a.u,3*p.nfull*sizeof(double),cudaMemcpyDeviceToDevice,p.stream)!=cudaSuccess)return -2;
   ++*passes;
   int status=native_nonlinear_workspace(&a,&p.tangent,&p.mem,&logs[k],p.stream,remaining,nullptr,&p.search_scratch,false);
   if(status)return status;
   if(k==0)continue;
   if(logs[k].nit!=1){
     // The next iteration recomputes the actual fan and checks the untouched
     // nonlinear residual. Damping only changes that iteration's initial guess.
     const int count=3*p.nfull;
     relax_fan_iterate<<<(count+127)/128,128,0,p.stream>>>(count,outer_seed,const_cast<double*>(a.u));
     continue;
   }
   accumulate_wrench(p,a);
   if(cudaMemcpyAsync(wrench,p.dev_wrench,6*sizeof(double),cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess ||
      cudaStreamSynchronize(p.stream)!=cudaSuccess)return -2;
   return 0;
 }
 return -4;
}
extern "C" int failure_trace(mjData* d,int id,NewtonLog* out,int* counts){
 auto& p=ctx(d,id);load_trace(p);*out=p.trace;counts[0]=p.calls;counts[1]=p.retries;counts[2]=p.failed_attempts;return 0;
}
// Bind before graph capture. Do not change a running or shared graph.
extern "C" int bind_prism_fbar(mjData* d,int id){
 auto& p=ctx(d,id);
 if(!p.bound || p.calls || p.chips==9 || p.history_ready || p.a.nt!=6*p.a.np)return -1;
 if(p.a.experimental_fbar_stab_alpha!=0.)return -1;
 p.a.prism_fbar=true;
 return 0;
}
extern "C" int bind_fbar_stab(mjData* d,int id,double alpha){
 auto& p=ctx(d,id);
 if(!p.bound || p.calls || p.chips==9 || p.history_ready || p.a.nt!=6*p.a.np ||
    p.a.prism_fbar || !(alpha>0.) || !std::isfinite(alpha))return -1;
 p.a.experimental_fbar_stab_alpha=alpha;
 return 0;
}
extern "C" size_t pilot_row_size(){return sizeof(NewtonRow);}
extern "C" size_t pilot_log_size(){return sizeof(NewtonLog);}
extern "C" int read_jacobians(Layout,const double*,double*,double*,cudaStream_t,int);
// Separate API: work is caller-owned device memory, out is three host doubles.
extern "C" int pilot_jacobian_extrema(mjData* d,int id,double* work,size_t n,double* out){
 auto& p=ctx(d,id);
 if(!p.bound || !work || !out || n<size_t(p.a.nt)+3*128)return -1;
 const double* u=p.just_committed?p.a.previous:p.mem.comm;
 return read_jacobians(p.a,u,work,out,p.stream,p.a.prism_fbar?3:6);
}
extern "C" int pilot_trace(mjData* d,int id,double*out){
 auto& p=ctx(d,id);load_trace(p);std::copy_n(p.wrench,6,out);out[6]=p.trace.nit;out[7]=p.trace.status;out[8]=p.calls;if(p.trace.nit){auto row=p.trace.rows[p.trace.nit-1];out[9]=row.residual;out[10]=row.J;out[11]=row.d;}return 0;
}
// Paired diagnostic snapshot, after the committed step. No solver state is mutated.
extern "C" int queue_jacobians(Layout,const double*,double*,double*,cudaStream_t,int);
extern "C" int tactile_pair_metrics(mjData* d, double* trace, int* counts, int* exits,
 double* workspace, size_t stride, double* pinned_out, cudaEvent_t ready){
 if(!d || !trace || !workspace || !pinned_out || !ready)return -1;
 auto& left=ctx(d,0);
 auto& right=ctx(d,1);
 double* result=workspace+2*stride;
 for(int j=0;j<2;++j){
  auto& pad=ctx(d,j);
  if(!pad.bound || stride<size_t(pad.a.nt)+3*128)return -2;
  std::fill_n(trace+12*j,12,0.);
  try{
   if(pilot_trace(d,j,trace+12*j))return -3;
   if(counts && native_search_counts(d,j,counts+4*j))return -4;
   if(exits && primary_exit_info(d,j,exits+2*j))return -5;
  }catch(...){return -6;}
  const double* u=pad.just_committed?pad.a.previous:pad.mem.comm;
  if(queue_jacobians(pad.a,u,workspace+j*stride,result+j*3,pad.stream,pad.a.prism_fbar?3:6))return -7;
 }
 if(cudaEventRecord(ready,right.stream)!=cudaSuccess ||
    cudaStreamWaitEvent(left.stream,ready,0)!=cudaSuccess ||
    cudaMemcpyAsync(pinned_out,result,6*sizeof(double),cudaMemcpyDeviceToHost,left.stream)!=cudaSuccess ||
    cudaStreamSynchronize(left.stream)!=cudaSuccess)return -8;
 return 0;
}
extern "C" int bind_ordered(mjData*d,int id,const int* off,const int* entries,float* viscous,float* contact){
 auto& p=ctx(d,id);p.tangent.offsets=off;p.tangent.entries=entries;p.tangent.viscous=viscous;p.tangent.contact=contact;
 if(p.a.mesh_pure_ipc || p.a.kind==tactile::CapsuleChain)return tactile_deterministic_solver(p.mem.config);
 int yes=1;return int(cudssConfigSet(p.mem.config,CUDSS_CONFIG_DETERMINISTIC_MODE,&yes,sizeof(yes)));
}
extern "C" int bind_hall(mjData* d,int i,const HallBindings* h){
 if(!h||h->nt<=0)return 1;
 auto& p=ctx(d,i);p.hall=*h;p.emitted=-1;return 0;
}
extern "C" int unbind_pad(mjData* d,int id){
 auto& p=ctx(d,id);if(!p.bound)return 0;
 cudaError_t rc=cudaStreamSynchronize(p.stream);if(p.pair_exec){cudaGraphExecDestroy(p.pair_exec);p.pair_exec=nullptr;}p.pair_linear={};p.bound=false;p.valid=false;p.hall={};p.search_scratch.mg_refresh=p.search_scratch.mg_solve=p.search_scratch.mg_unpack=nullptr;return int(rc);
}
extern "C" int bind_film_source(mjData* data,int id,float period,float yaw,const float* amplitudes,int polar){
 if(!(period>0.f) || !std::isfinite(period) || !std::isfinite(yaw) || !amplitudes || (polar!=0 && polar!=1))return 1;
 for(int k=0;k<6;k++)if(!std::isfinite(amplitudes[k]))return 1;
 auto& p=ctx(data,id);if(!p.bound)return 1;
 p.source={period,std::cos(yaw),std::sin(yaw),0.f,{},polar};
 std::copy_n(amplitudes,6,p.source.amplitudes_T);p.emitted=-1;return 0;
}
extern "C" int bind_chip_axes(mjData* d,int id,const double* axes,int count){
 auto& p=ctx(d,id);if(!axes || count!=p.chips)return 1;
 p.axes.assign(axes,axes+9*count);return 0;
}
extern "C" cudaError_t single_readout(FilmDipoleView,RelativePose,const float3*,int,float3*,float3*,cudaStream_t);
// Read a prescribed G1 equilibrium in its registered chip axes without stepping MuJoCo.
extern "C" int prescribed_g1_field_timed(mjData* data,int id,double* result,int count,int use_local,cudaEvent_t start,cudaEvent_t sources,cudaEvent_t finish) {
 auto& pad=ctx(data,id);auto& h=pad.hall;
 if(!result || count!=112 || pad.chips!=count || !h.nt || pad.axes.size()!=size_t(9*count))return -1;
 if(start && cudaEventRecord(start,pad.stream)!=cudaSuccess)return -2;
 const int n=3*pad.nfull;
 hall_cast<<<(n+127)/128,128,0,pad.stream>>>(n,pad.mem.comm,reinterpret_cast<float*>(h.u));
 RelativePose I{};I.r[0]=I.r[4]=I.r[8]=1;
 int invalid=0;
 std::vector<float> field(3*count);
 if(cudaMemsetAsync(h.invalid,0,sizeof(int),pad.stream)!=cudaSuccess ||
    emit_film_source(h.nt,h.X,h.tet,h.grad,h.volume,h.rule,h.u,pad.source,h.locations,h.moments,h.invalid,pad.stream)!=cudaSuccess ||
    cudaEventRecord(h.ready,pad.stream)!=cudaSuccess ||
    (sources && cudaEventRecord(sources,pad.stream)!=cudaSuccess) ||
    (use_local && pad.local_hall.tiles?guarded_local(pad,{h.locations,h.moments,14*h.nt,h.ready},I):single_readout({h.locations,h.moments,14*h.nt,h.ready},I,h.sensors,count,h.scratch_self,h.out,pad.stream))!=cudaSuccess ||
    (finish && cudaEventRecord(finish,pad.stream)!=cudaSuccess) ||
    cudaMemcpyAsync(field.data(),h.out,field.size()*sizeof(float),cudaMemcpyDeviceToHost,pad.stream)!=cudaSuccess ||
    cudaMemcpyAsync(&invalid,h.invalid,sizeof(int),cudaMemcpyDeviceToHost,pad.stream)!=cudaSuccess ||
    cudaStreamSynchronize(pad.stream)!=cudaSuccess || invalid)return -2;
 for(int i=0;i<count;++i)for(int c=0;c<3;++c){
   double v=0.;
   for(int j=0;j<3;++j)v+=pad.axes[9*i+3*c+j]*field[3*i+j];
   if(!std::isfinite(v))return -3;
   result[3*i+c]=v;
 }
 return 0;
}
extern "C" int prescribed_g1_field(mjData* d,int id,double* result,int count){
 return prescribed_g1_field_timed(d,id,result,count,1,nullptr,nullptr,nullptr);
}
void compute_sensor(const mjModel* m,mjData* d,int owner){
 auto& pad=ctx(d,owner);
 if(!pad.bound||!pad.hall.nt)return;
 int peer=-1;
 for(int i=0;i<m->nplugin;++i){
  if(i!=owner && m->plugin[i]==m->plugin[owner]){
   if(peer>=0)throw std::runtime_error("expected one paired film");
   peer=i;
  }
 }
 if(peer<0)throw std::runtime_error("missing paired film");
 auto& other=ctx(d,peer);if(!other.bound||!other.hall.nt)return;
 if(other.hall.nt!=pad.hall.nt)throw std::runtime_error("paired scratch layout requires matching film sizes");
 const int step=static_cast<int>(d->plugin_state[m->plugin_stateadr[owner]+3*pad.nfull+12]);
 if(pad.valid && pad.last_field_step==step && pad.field_call==pad.calls && !pad.last_field.empty()){
  for(int k=0;k<m->nsensor;++k)if(m->sensor_plugin[k]==owner){
   double* a=d->sensordata+m->sensor_adr[k];std::copy_n(pad.wrench,6,a);std::copy(pad.last_field.begin(),pad.last_field.end(),a+6);
  }
  return;
 }
 if(pad.chips==112 && pad.last_field_step>=0 && step>=pad.last_field_step &&
    step-pad.last_field_step<pad.hall_stride &&
    (step!=pad.last_field_step || pad.field_call==pad.calls)){
  for(int k=0;k<m->nsensor;++k)if(m->sensor_plugin[k]==owner){
   double* out=d->sensordata+m->sensor_adr[k];
   std::copy_n(pad.wrench,6,out);std::copy(pad.last_field.begin(),pad.last_field.end(),out+6);
  }
  return;
 }
 for(int i:{owner,peer}){
  evaluate(m,d,i,0);auto& p=ctx(d,i);auto& h=p.hall;
  if(p.emitted!=p.calls){
   tactile::PhaseSpan sources(p.profiling?&p.times:nullptr,p.stream,tactile::HallSources);
   int n=3*p.nfull;
   hall_cast<<<(n+127)/128,128,0,p.stream>>>(n,p.mem.comm,reinterpret_cast<float*>(h.u));
   cuda_ok(cudaMemsetAsync(h.invalid,0,sizeof(int),p.stream));
   cuda_ok(emit_film_source(h.nt,h.X,h.tet,h.grad,h.volume,h.rule,h.u,p.source,h.locations,h.moments,h.invalid,p.stream));
   cuda_ok(cudaMemcpyAsync(&p.invalid,h.invalid,sizeof(int),cudaMemcpyDeviceToHost,p.stream));
   cuda_ok(cudaEventRecord(h.ready,p.stream));p.emitted=p.calls;
  }
 }
 RelativePose I{},rel{};I.r[0]=I.r[4]=I.r[8]=1;
 double from[3],to[3],temp[12];
 world_pose(d,pad,temp,to);world_pose(d,other,temp,from);
 const double* P=d->site_xmat+9*pad.site,*Q=d->site_xmat+9*other.site;
 for(int j=0;j<3;++j){
  double t=0;for(int k=0;k<3;++k)t+=P[3*k+j]*(from[k]-to[k]);rel.t_mm[j]=float(1000*t);
  for(int l=0;l<3;++l){double r=0;for(int k=0;k<3;++k)r+=P[3*k+j]*Q[3*k+l];rel.r[3*j+l]=float(r);}
 }
 auto view=[](const HallBindings& h){return FilmDipoleView{h.locations,h.moments,14*h.nt,h.ready};};
 auto& h=pad.hall;
 {tactile::PhaseSpan mag(pad.profiling?&pad.times:nullptr,pad.stream,tactile::HallRead);
 if(pad.local_hall.tiles)cuda_ok(guarded_local(pad,view(h),I));
 else if(pad.chips==112)cuda_ok(single_readout(view(h),I,h.sensors,pad.chips,h.scratch_self,h.out,pad.stream));
 else cuda_ok(paired_readout(view(h),view(other.hall),I,rel,h.sensors,pad.chips,h.scratch_self,h.scratch_other,h.out,pad.stream));}
 std::vector<float> output(3*pad.chips);{tactile::PhaseSpan tr(pad.profiling?&pad.times:nullptr,pad.stream,tactile::Transfer);cuda_ok(cudaMemcpyAsync(output.data(),h.out,output.size()*sizeof(float),cudaMemcpyDeviceToHost,pad.stream));}cuda_ok(cudaStreamSynchronize(pad.stream));
 // Single-film reads do not implicitly wait on the peer's D2H flag.
 if(pad.chips!=9)cuda_ok(cudaEventSynchronize(other.hall.ready));
 if(pad.invalid || other.invalid){
  pad.valid=other.valid=false;
  throw SolverRejection(12,pad.invalid?owner:peer,"invalid magnetic source (fallback): J or polar iteration");
 }
 if(!std::all_of(output.begin(),output.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("invalid magnetic state");
 for(int k=0;k<m->nsensor;k++)if(m->sensor_plugin[k]==owner){
  double* a=d->sensordata+m->sensor_adr[k];std::copy_n(pad.wrench,6,a);if(pad.chips==112 && pad.axes.empty())throw std::runtime_error("G1 sensor frame registration missing");
  if(pad.axes.empty())std::copy(output.begin(),output.end(),a+6);else for(int j=0;j<pad.chips;++j)for(int c=0;c<3;++c){double y=0;for(int t=0;t<3;++t)y+=pad.axes[9*j+3*c+t]*output[3*j+t];a[6+3*j+c]=y;}
  if(pad.chips==112){
   pad.last_field.assign(a+6,a+6+3*pad.chips);
   if(pad.last_field_step!=step)++pad.field_count;
   pad.last_field_step=step;pad.field_call=pad.calls;
  }
 }
}
// The Python caller discards this mjData after a rejected step. Unwind
// before MuJoCo integrates or advances either pad's committed history.
static thread_local bool checked_step=false;
extern "C" int tactile_checked_step(const mjModel* m,mjData* d,int* side,char* detail,int capacity){
 if(!m || !d || !side || !detail || capacity<1)return -1;
 struct Scope{Scope(){checked_step=true;}~Scope(){checked_step=false;}} scope;
 try{mj_step(m,d);return 0;}
 catch(const SolverRejection& e){*side=e.side;std::snprintf(detail,capacity,"%s",e.what());return e.status;}
 catch(const std::exception& e){*side=-1;std::snprintf(detail,capacity,"%s",e.what());return -1;}
}
mjPLUGIN_LIB_INIT(register_v11_pilot){
 mjpPlugin p;mjp_defaultPlugin(&p);p.name="tactile.unified";p.attributes=attrs;p.nattribute=6;p.capabilityflags=mjPLUGIN_PASSIVE|mjPLUGIN_SENSOR;p.needstage=mjSTAGE_VEL;
 p.nsensordata=[](const mjModel* m,int i,int){const char* profile=mj_getPluginConfig(m,i,"profile");return profile && !std::strcmp(profile,"g1") ? 342 : 33;};
 p.nstate=[](const mjModel*m,int i){const char* profile=mj_getPluginConfig(m,i,"profile");
  bool sole=profile && !std::strcmp(profile,"g1");
  int extra=int(multi::names(m,i).size());
  if(extra>24)return 0;
  return (sole?3:6)*count(m,i)+13+12*link_count(m,i)+extra*(12+(sole?0:3*count(m,i)));};
 p.init=[](const mjModel*m,mjData*d,int i){auto q=std::make_unique<Pilot>();q->profiling=std::getenv("TACTILE_PROFILE_STAGES") && std::strcmp(std::getenv("TACTILE_PROFILE_STAGES"),"1")==0;const char* profile=mj_getPluginConfig(m,i,"profile");if(profile && *profile && std::strcmp(profile,"fr3") && std::strcmp(profile,"g1"))return -1;q->chips=profile && !std::strcmp(profile,"g1")?112:9;q->site=mj_name2id(m,mjOBJ_SITE,mj_getPluginConfig(m,i,"face"));q->target=mj_name2id(m,mjOBJ_GEOM,mj_getPluginConfig(m,i,"target"));q->nfull=count(m,i);
 int links=link_count(m,i);if(links<0||links>24)return -1;
 auto names=multi::names(m,i);
 if(!names.empty()){
  if(links || names.size()<2 || names.size()>24)return -1;
  q->group=std::make_unique<multi::Group>();
 }
 for(int k=0;k<links;++k){
  int g=mj_name2id(m,mjOBJ_GEOM,("segment_"+std::to_string(k)).c_str());
  if(g<0||m->geom_type[g]!=mjGEOM_CAPSULE)return -1;
  if(k && (fabs(m->geom_size[3*g]-m->geom_size[3*q->links[0]])>1.e-10 || fabs(m->geom_size[3*g+1]-m->geom_size[3*q->links[0]+1])>1.e-10))return -1;
  q->links.push_back(g);
 }
 q->link_poses.resize(12*links);q->link_intermediate.resize(12*links);q->link_wrenches.resize(6*links);if(q->site<0||q->target<0||q->nfull<=0)return -1;d->plugin_data[i]=reinterpret_cast<uintptr_t>(q.release());return 0;};
 p.destroy=[](mjData*d,int i){delete &ctx(d,i);d->plugin_data[i]=0;};
 p.reset=[](const mjModel* m,double* state,void* data,int id){std::fill_n(state,m->plugin_statenum[id],0.);if(data){auto*p=static_cast<Pilot*>(data);p->just_committed=false;p->valid=false;p->history_ready=false;p->velocity_valid=false;p->bound=false;if(p->group)p->group->published=false;}};
 p.compute=[](const mjModel*m,mjData*d,int i,int f){try{auto& c=ctx(d,i);auto tick=std::chrono::steady_clock::now();if(f==mjPLUGIN_SENSOR)compute_sensor(m,d,i);else evaluate(m,d,i,f);if(c.profiling)c.times.host_callback_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();}catch(const std::exception&e){if(checked_step)throw;mju_error("v11 pilot: %s",e.what());}};
 p.advance=[](const mjModel*m,mjData*d,int i){auto&p=ctx(d,i);if(!p.bound||!p.valid)return;auto tick=std::chrono::steady_clock::now();double* state=d->plugin_state+m->plugin_stateadr[i];
 if(p.group){
  auto& g=*p.group;
  double* h=state+(p.chips==9?6:3)*p.nfull+13;
  std::copy(g.now.begin(),g.now.end(),h);
  if(g.anchor_size){
   multi::advance_springs<<<dim3((p.nfull+127)/128,g.size()),128,0,p.stream>>>(
     p.a,p.mem.comm,p.mesh_context->device,g.normals);
   cuda_ok(cudaMemcpyAsync(h+g.now.size(),p.mesh_context->host.body_anchor,
      g.anchor_size*sizeof(double),cudaMemcpyDeviceToHost,p.stream));
   cuda_ok(cudaStreamSynchronize(p.stream));
  }
 }else if(p.chips==9){
  cuda_ok(cudaMemsetAsync(p.a.contact_nodes,0,p.nfull*sizeof(int),p.stream));
  mark_touching_faces<<<(p.a.nface+127)/128,128,0,p.stream>>>(p.a,p.mem.gaps);
  commit_anchors<<<(p.nfull+127)/128,128,0,p.stream>>>(p.a,p.nfull,p.mem.comm);
  if(!p.resident){tactile::PhaseSpan download(p.profiling?&p.times:nullptr,p.stream,tactile::Transfer);cuda_ok(cudaMemcpyAsync(state+3*p.nfull+13,p.a.anchor_offset,3*p.nfull*sizeof(double),cudaMemcpyDeviceToHost,p.stream));p.grid_download_bytes+=3*p.nfull*sizeof(double);}
 }
 const size_t bytes=3*p.nfull*sizeof(double);
 if(p.a.safe_seed){
  cuda_ok(cudaMemcpyAsync(p.older,p.a.previous,bytes,cudaMemcpyDeviceToDevice,p.stream));
  p.velocity_valid=true;
 }
 if(p.rotate_history && p.resident){
  double* next=const_cast<double*>(p.a.previous);
  p.a.previous=p.mem.comm;p.mem.comm=next;p.a.u=next;
  std::swap(p.a.pose,p.a.previous_pose);p.just_committed=true;p.materialized_views=0;
 }else if(p.resident){
  cuda_ok(cudaMemcpyAsync((void*)p.a.previous,p.mem.comm,bytes,cudaMemcpyDeviceToDevice,p.stream));
  cuda_ok(cudaMemcpyAsync((void*)p.a.previous_pose,p.a.pose,12*sizeof(double),cudaMemcpyDeviceToDevice,p.stream));
 }else{
  tactile::PhaseSpan download(p.profiling?&p.times:nullptr,p.stream,tactile::Transfer);
  cuda_ok(cudaMemcpyAsync(state,p.mem.comm,bytes,cudaMemcpyDeviceToHost,p.stream));p.grid_download_bytes+=bytes;
  cuda_ok(cudaStreamSynchronize(p.stream));
 }
 std::copy_n(p.current,12,state+3*p.nfull);
 if(!p.links.empty())std::copy(p.link_poses.begin(),p.link_poses.end(),state+6*p.nfull+13);
 if(p.group)p.group->published=true;
 state[3*p.nfull+12]+=1;p.valid=false;if(p.profiling)p.times.host_callback_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();};
 mjp_registerPlugin(&p);
}


extern "C" int read_ccd_interval_counts(SearchScratch&,cudaStream_t,int*);
extern "C" int ccd_interval_counts(mjData* d,int id,int* out){
 auto& p=ctx(d,id);return read_ccd_interval_counts(p.search_scratch,p.stream,out);
}

extern "C" int bind_face_reduction32(mjData* d,int id,float* buffer){
 auto& p=ctx(d,id);if(!p.bound || !buffer || p.a.kind==1)return -1;
 p.a.face_nodal32=buffer;return 0;
}

extern "C" int primary_ccd_counts(SearchScratch&,unsigned long long*);
extern "C" int cumulative_ccd_counts(mjData* d,int id,unsigned long long* out){
 auto& p=ctx(d,id);load_trace(p);return primary_ccd_counts(p.search_scratch,out);
}

extern "C" int primary_failure_trace(mjData* d,int id,NewtonLog* out){
 if(!out)return -1;*out=ctx(d,id).primary_failed_trace;return 0;
}



// Task-layer retargeting is allowed only after actual release. The material
// displacement/history remains continuous; only contact history for a different
// rigid body is cleared. No reset is used to rescue a failed grasp.
// Called once in an unloaded swing after moving the bound world geom and
// recomputing kinematics. Keep the committed displacement and physical clock.
extern "C" int reset_relocated_mesh_pose(const mjModel* m,mjData* d,int id){
 if(id<0 || id>=m->nplugin)return -1;
 auto& p=ctx(d,id);
 if(!p.bound || p.chips!=112 || !p.mesh_context || m->geom_bodyid[p.target]!=0 ||
    p.mesh_environment_policy!=0 || p.wrench[0]!=0. || p.wrench[1]!=0. || p.wrench[2]!=0.)return -1;
 double pose[12],origin[3];world_pose(d,p,pose,origin);
 double* history=d->plugin_state+m->plugin_stateadr[id]+3*p.nfull;
 std::copy_n(pose,12,history);
 // The following solve reads this stream after the history upload.
 if(cudaMemcpyAsync((void*)p.a.previous_pose,history,sizeof(pose),cudaMemcpyHostToDevice,p.stream)!=cudaSuccess)return -2;
 p.valid=false;p.recover_iterate=false;
 return 0;
}
extern "C" int select_released_target(const mjModel* m,mjData* d,int id,int geometry){
 if(ctx(d,id).a.kind==tactile::Mesh)return 1; // v1 mesh owns one immutable target; rebind explicitly.
 auto& p=ctx(d,id);
 if(!p.bound || p.chips!=9 || geometry<0 || geometry>=m->ngeom || !p.links.empty())return -1;
 if(m->geom_type[geometry]!=m->geom_type[p.target])return -2;
 for(int j=0;j<3;++j)if(m->geom_size[3*geometry+j]!=m->geom_size[3*p.target+j])return -3;
 cuda_ok(cudaStreamSynchronize(p.stream));
 double force[6]{};
 cuda_ok(cudaMemcpy(force,p.dev_wrench,6*sizeof(double),cudaMemcpyDeviceToHost));
 if(std::sqrt(force[0]*force[0]+force[1]*force[1]+force[2]*force[2])>.05)return -4;
 p.target=geometry;p.valid=false;p.recover_iterate=false;
 double next[12],origin[3];world_pose(d,p,next,origin);
 const int n=3*p.nfull;double* state=d->plugin_state+m->plugin_stateadr[id];
 std::copy_n(next,12,state+n);
 cuda_ok(cudaMemcpyAsync((void*)p.a.previous_pose,next,12*sizeof(double),cudaMemcpyHostToDevice,p.stream));
 cuda_ok(cudaMemsetAsync(p.a.anchor_offset,0,n*sizeof(double),p.stream));
 std::fill_n(state+n+13,n,0.);
 cuda_ok(cudaStreamSynchronize(p.stream));
 return 0;
}
