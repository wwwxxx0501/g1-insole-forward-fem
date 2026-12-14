// Captured unified coupled Newton and bounded line search. Assembly and history
// are shared with the reference path; only control state lives on the device.
#include <cuda.h>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
struct GraphCounts {int nodes,host,memcpy_nodes,conditional,child;};
extern "C" __global__ void plane_vertex_sample(Layout);
extern "C" int tactile_mg_audit(cudaGraph_t,GraphCounts*);
#include "../contact/sample32.cuh"
namespace graph_search {
struct Control {
 unsigned long long ccd_counts[5];
 double seed_d, seed_J;int retreat_count,retreat,reset_seed;double recent_merit[5];int watchdog_round;double watchdog_base;int slow_steps,last_slow,merit_count, use_direct, use_chol;float ridge;int try_local;int retry_ridge,ridge_tries;
 int gcr_attempts,gcr_hits,gcr_steps,gcr_refactors;
 int refreshed_this_step,retry_chol;int refresh_chol,run_backup;int face_ccd_needed;int exact_merit,polished;int live,search,accepted,recover_lu,need_step,round,backtracks,status;
 unsigned long long last_ns,elapsed[10];int refresh,retry_stale,changed_contacts,check_candidate;float matrix_delta,matrix_norm;double previous_norm,eta,weighted_base,weighted_trial;NewtonRow rows[65];
 unsigned trial_du_bits;bool mapped_direction;double max_N,l2sq,J,d,base,alpha,raw_du,defect,sweep;
};
__global__ void initialize(Control* c){*c={};c->live=1;c->use_chol=1;}
__global__ void probe_round(Layout a,const Control* c,int* counts,float* ridge){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(c->round>=65)return;
 const float* p=a.plane_samples+28*i;int* row=counts+1+5*c->round;
 if(!i){row[0]=counts[0];if(ridge)ridge[c->round]=c->ridge;}
 if(i>=a.surface_count)return;
 bool active=p[14]>0.f;
 float friction=sqrtf(p[15]*p[15]+p[16]*p[16]+p[17]*p[17]);
 bool saturated=active && friction>.95f*float(a.mu)*p[14];
 int state=int(active)+int(saturated),*prior=counts+1+65*5+i;
 if(active)atomicAdd(row+1,1);
 if(saturated)atomicAdd(row+2,1);
 if(c->round){if((state>0)!=(*prior>0))atomicAdd(row+3,1);if(state && *prior && state!=*prior)atomicAdd(row+4,1);}
 *prior=state;
}
__global__ void gate_face_ccd(Control* c){
 // Convert the largest component to a bound on every vertex's Euclidean motion.
 double motion=1.732050807568878*c->raw_du;
 c->face_ccd_needed=!(isfinite(motion) && motion>=0 && motion+1.e-8<.25*c->d);
}
__global__ void symmetrize_triangle(int n,const int* forward,const int* transposed,const float* blocks,float* values){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)values[i]=.5f*(blocks[forward[i]]+blocks[transposed[i]]);
}
__global__ void stamp(Control* c,int interval){
 unsigned long long now;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
 if(interval>=0)c->elapsed[interval]+=now-c->last_ns;c->last_ns=now;
}
__global__ void predicate(cudaGraphConditionalHandle h,const int* p){cudaGraphSetConditional(h,*p!=0);}
// Build a strictly positive diagonal-dominant preconditioner when
// requested. The full nonsymmetric Newton operator is never modified.
__global__ void symmetric_row_sums(int n,const int* row,const int* col,
                                   const float* upper,float* sums){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 float own=0.f;
 for(int z=row[i];z<row[i+1];++z){
  const int j=col[z];
  if(j==i)continue;
  const float v=fabsf(upper[z]);
  own+=v;
  atomicAdd(sums+j,v);
 }
 atomicAdd(sums+i,own);
}
__global__ void guard_cholesky(int n,const int* row,const int* col,
                               const float* sums,float* upper){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int z=row[i];
 // CSR is sorted; diagonal is the first entry of every upper row.
 if(z<row[i+1] && col[z]==i)
  upper[z]=fmaxf(upper[z],fmaf(1.001f,sums[i],1.e-6f));
}
__global__ void assess_current(Control* c,const double* v,double tol,double l2sq_limit,bool plane,bool require_first,bool near_witness,bool verify_initial,double near_floor,double air_dh){
 c->previous_norm=sqrt(c->base);
 c->max_N=v[0];c->l2sq=v[1];c->J=v[2];c->d=v[3];c->base=v[1];
 c->rows[c->round]={v[0],sqrt(v[1]),v[2],v[3],0.,0.,0.,0};
 bool feasible=v[2]>0. && v[3]>0. && isfinite(v[0]) && isfinite(v[1]);
 bool certified_air=require_first && c->round==0 && feasible && v[0]<=tol && v[1]<=l2sq_limit && v[3]>air_dh;
 bool done=feasible && v[0]<=tol && v[1]<=l2sq_limit && (!require_first || c->round>0 || certified_air);
 if(!feasible)c->status=2;
 if(!done && require_first && c->round==0 && feasible && v[0]==0. && v[1]==0.){
  // The zero linear system has the exact zero correction. Verify again on
  // the next pass, including the ordinary independent final physics witness.
  c->need_step=0;c->live=1;++c->round;return;
 }
 c->exact_merit=near_witness && feasible && (c->round>0 || verify_initial) && v[0]<=fmax(near_floor,4.*tol);
 c->check_candidate=done || c->exact_merit;
 c->need_step=feasible && !done && c->round<64;
 if(plane && c->round && c->accepted){
  c->slow_steps=feasible && !c->check_candidate && c->last_slow?c->slow_steps+1:0;
  if(c->slow_steps>=3){c->status=6;c->need_step=0;}
 }
 if(!done && c->round>=64)c->status=7;
 c->live=c->need_step;
}
__global__ void confirm_candidate(Control* c,const double* v,double tol,double l2sq_limit,int polish,double polish_floor,double polish_l2sq){
 // Candidate verification changes the merit to the exact residual. Any
 // corrective line search must use that same precision, even when the
 // optional near-equilibrium witness heuristic is disabled.
 c->exact_merit=1;
 c->max_N=v[0];c->l2sq=v[1];c->J=v[2];c->d=v[3];c->base=v[1];
 c->rows[c->round]={v[0],sqrt(v[1]),v[2],v[3],0.,0.,0.,0};
 bool feasible=v[2]>0. && v[3]>0. && isfinite(v[0]) && isfinite(v[1]);
 bool certified=feasible && v[0]<=tol && v[1]<=l2sq_limit;

 // An optional single corrective iteration for a distributed residual.
 // The online convergence certificate remains the same at every exit.
 if(polish && certified && !c->polished && v[0]>(tol>1.e-4?polish_floor:1.e-4) && c->round<63 &&
    (polish==1 || v[1]>polish_l2sq)){
  c->polished=1;certified=false;
 }
 c->status=!feasible?2:!certified && c->round>=64?7:0;
 c->live=c->need_step=!certified && !c->status;
}
__global__ void configure_mg(Control* c,float* tolerance,const int* count,const int* reusable,bool reuse,double stop,double cap,bool fr3=false){
 float ceiling=float(cap);
 if(fr3)ceiling=c->max_N>.1 && c->backtracks<=2 && c->ridge==0.f?.05f:.005f;
 const float ratio=sqrtf(float(c->base))/fmaxf(float(c->previous_norm),1.e-20f);
 c->eta=tolerance?(c->round==0?ceiling:fminf(ceiling,fmaxf(.002f,.9f*powf(ratio,1.5f)))):.005f;
 if(tolerance && c->max_N<10.*stop)c->eta=.002f;
 // One final correction starts from an already online-certified iterate.
 // An inexact correction needs only remove the small distributed residual.
 // The following coupled FP64 witness remains the acceptance condition.
 if(fr3 && c->polished && c->max_N<=stop)c->eta=.02;
 if(tolerance)*tolerance=float(c->eta);
 c->refresh=!reuse || count[0]==0 || (reusable && !*reusable);c->matrix_delta=0.f;c->matrix_norm=0.f;c->changed_contacts=0;
}
// Compare with the actual factorization state, including across accepted steps.
__global__ void compare_blocks(int blocks,const float* current,const float* saved,Control* c,bool global){
 if(c->refresh)return;
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 float delta=0.f,norm=0.f;
 if(i<blocks){
  for(int j=0;j<9;++j){
   float a=current[9*i+j],b=saved[9*i+j];
   delta=fmaf(a-b,a-b,delta);norm=fmaf(b,b,norm);
  }
 }
 if(global){
  for(int step=16;step;step/=2){
   delta+=__shfl_down_sync(0xffffffff,delta,step);
   norm+=__shfl_down_sync(0xffffffff,norm,step);
  }
  if(!(threadIdx.x&31)){
   atomicAdd(&c->matrix_delta,delta);atomicAdd(&c->matrix_norm,norm);
  }
  return;
 }
 if(!(delta<=1.e-4f*norm))atomicOr(&c->changed_contacts,1);
}
__global__ void compare_mg_history(Layout a,int n,unsigned char* mask,double* saved,Control* c,bool store,double movement){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(!store && c->refresh)return;
 bool changed=false;
 if(a.kind==tactile::Plane && i<a.surface_count){
  bool active=a.plane_samples[28*i+14]>0.f;
  if(store)mask[i]=active;else changed=bool(mask[i])!=active;
 }else if(a.kind!=tactile::Plane && i<a.nface*a.order){
  int face=i/a.order,feature=i%a.order-(a.order-91);
  bool eligible=!(a.inactive_faces && a.inactive_faces[face]);
  if(a.kind==tactile::Box && feature>=0 && feature<88 && a.feature_bits)
   eligible=eligible && (a.feature_bits[face]&(1ull<<(feature%44)));
  bool active=eligible && float(a.weights[4*i+3])>0.f && float(a.normals[4*i+3])>0.f;
  if(store)mask[i]=active;else changed=bool(mask[i])!=active;
 }
 if(i<n){
  if(store)saved[i]=a.u[i];
  else if(a.kind==tactile::Plane)changed|=!(fabs(a.u[i]-saved[i])<=movement);
  else changed|=!(fabsf(float(a.u[i])-float(saved[i]))<=float(movement)); // displacement since refresh, mm
 }
 if(changed)atomicOr(&c->changed_contacts,1);
}
__global__ void choose_refresh(Control* c,bool global,float relative_squared){c->refresh|=c->changed_contacts!=0 || (global && !(c->matrix_delta<=relative_squared*c->matrix_norm));}
__global__ void require_fresh(Control* c,const double* check,int* counts){
 c->retry_stale=(!c->refresh && !(check[0]<=(c->eta>0.?1.02*c->eta:.005)));
 if(c->retry_stale)++counts[2];
}
__global__ void note_refresh(int* counts){++counts[0];}
__global__ void note_apply(int* counts){++counts[1];}
__global__ void check_backup(Control* c,const double* check){
 c->run_backup=!(check[0]<=1.02*c->eta) || !isfinite(check[1]);
}
__global__ void select_factor(Control* c,const int* kind){
 c->use_direct=*kind==1;c->use_chol=!c->use_direct;
}
__global__ void refreshed_chol(Control* c){c->refreshed_this_step=1;}
__global__ void use_step_lu(Control* c){c->use_direct=1;c->use_chol=0;}
__global__ void remember_lu(int* kind){*kind=1;}
__global__ void configure_cached(Control* c,double stop){
 c->refresh_chol=(c->round==0 || c->recover_lu);
 double ratio=sqrt(c->base)/fmax(c->previous_norm,1.e-20);
 c->eta=c->max_N<10.*stop?.002:c->round==0?.005:fmin(.005,fmax(.002,.9*pow(ratio,1.5)));
}
__global__ void test_linear(Control* c,const double* defect,const lu_krylov::State* k,bool adaptive){
 c->defect=defect[0];c->raw_du=defect[1];c->recover_lu=!(c->defect<=c->eta) || !isfinite(c->raw_du);
 ++c->gcr_attempts;c->gcr_steps+=k->iteration;if(!c->recover_lu)++c->gcr_hits;
 c->retry_chol=adaptive && c->recover_lu && c->use_chol && !c->refreshed_this_step;
 if(c->recover_lu && !c->retry_chol)++c->gcr_refactors;
}
__global__ void start_search(Control* c,const double* v,bool ccd,const int* it,int* reusable){
 c->defect=v[0];c->raw_du=v[1];c->backtracks=0;c->accepted=0;c->trial_du_bits=0;c->mapped_direction=false;
 c->alpha=ccd?1.:fmin(1.,.15/fmax(1.e-30,c->raw_du));
 c->search=(v[0]<=(c->eta>0.?c->eta*1.02:.005) && isfinite(v[1]));
 if(reusable)*reusable=c->search && *it>0 && *it<=5;
 if(!c->search){c->status=5;c->live=0;}
}
__global__ void step_on_device(int n,const int* map,const double* u,const float* d,const Control* c,double* v){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){int j=3*map[i/3]+i%3;v[j]=u[j]+c->alpha*double(d[i]);}
}
// Choose a material quadrature site's normal for each incident vertex. Freeze the
// descriptor for all backtracks, since trial evaluations reuse the site's buffers.
struct NormalSite { float gap, normal[3], directional; };
__global__ void select_surface_sites(Layout a,const int* free_face,const float* dx,NormalSite* sites){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=a.nf)return;
 NormalSite best{};float peak=0.f;
 for(int e=a.face_offsets[i];e<a.face_offsets[i+1];++e){
  int corner=a.face_corners[e];int f=corner/3,j=corner%3;
  if(a.inactive_faces && a.inactive_faces[f])continue;
  for(int slot=0;slot<a.order;++slot){
   int feat=slot-(a.order-91);
   if(a.kind==2 && (feat>=44 || (feat>=0 && a.feature_bits && !(a.feature_bits[f]&(1ull<<feat)))))continue;
   int k=f*a.order+slot;const double* bary=a.weights+4*k;
   float strength=float(bary[j]*a.normals[4*k+3]);
   if(!(bary[3]>0.) || !(strength>peak))continue;
   float gap=float(a.scalars[3*k]);
   if(!(gap>0.f && gap<float(a.dh_mm)))continue;
   peak=strength;best.gap=gap;best.directional=0.f;
   for(int axis=0;axis<3;++axis){
    best.normal[axis]=float(a.normals[4*k+axis]);float inc=0.f;
    for(int l=0;l<3;++l){
     int id=free_face[3*f+l];if(id>=0)inc=fmaf(float(bary[l]),dx[3*id+axis],inc);
    }
    best.directional=fmaf(best.normal[axis],inc,best.directional);
   }
  }
 }
 sites[i]=best;
}
__global__ void surface_trial(Layout a,const float* dx,const Control* c,double* out,float k,const NormalSite* sites){
 int i=blockIdx.x*128+threadIdx.x;if(i>=a.nf)return;
 int node=a.free_id[i];float move[3];
 for(int j=0;j<3;++j)move[j]=float(c->alpha)*dx[3*i+j];
 if(sites && sites[i].gap>0.f){
  NormalSite site=sites[i];float dn=float(c->alpha)*site.directional;
  float correction=normal_increment(site.gap,dn,float(a.dh_mm),k)-dn;
  for(int j=0;j<3;++j)move[j]=fmaf(site.normal[j],correction,move[j]);
 }else if(a.column_top[node]==node){
  sample32::Vec point{},local{};
  for(int j=0;j<3;++j)point[j]=float(a.X[3*node+j])+float(a.u[3*node+j]);
  const double* pose=a.pose;
  if(a.kind==tactile::CapsuleChain)pose=tactile::link_pose(a.shape,sample32::owner(a.shape,point,false,~0u));
  for(int j=0;j<3;++j)for(int h=0;h<3;++h)local[j]=fmaf(float(pose[3*j+h]),point[h]-float(pose[9+h]),local[j]);
  auto g=sample32::distance(a.kind,a.shape,local,-1);float dh=float(a.dh_mm),n[3]={},dn=0.f;
  for(int j=0;j<3;++j){
   for(int h=0;h<3;++h)n[j]=fmaf(float(pose[3*h+j]),g.n[h],n[j]);
   dn=fmaf(n[j],move[j],dn);
  }
  if(g.d>0.f && dn!=0.f && fminf(g.d,g.d+dn)<dh){
   float step=normal_increment(g.d,dn,dh,k);
   for(int j=0;j<3;++j)move[j]=fmaf(n[j],step-dn,move[j]);
  }
 }
 for(int j=0;j<3;++j)out[3*node+j]=a.u[3*node+j]+double(move[j]);
}
__global__ void measure_trial(int n,const double* u,const double* v,unsigned* bits){
 int i=blockIdx.x*128+threadIdx.x;float mx=0.f;
 for(int j=i;j<n;j+=gridDim.x*128)mx=fmaxf(mx,float(fabs(v[j]-u[j])));
 for(int s=16;s;s/=2)mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,s));
 if(!(threadIdx.x%32))atomicMax(bits,__float_as_uint(mx));
}
// Trial chart for smooth Coulomb friction. The residual/tangent of the physical
// model and the CCD certificate are unchanged. k is an areal shear stiffness.
__device__ void shear_chart(int i,Layout a,const float* dx,float alpha,float k,double* out){
 int surf=a.surface_of_free[i];if(surf<0)return;
 const float* ref=a.plane_samples+28*surf+23;
 float dh=float(a.dh_mm);if(!(ref[4]>0.f && ref[4]<dh))return;
 int node=a.free_id[i];float ds[3]={},s[3]={ref[0],ref[1],ref[3]},dn_mapped=0;
 for(int j=0;j<3;++j)for(int l=0;l<3;++l){
  float axis=float(a.pose[3*j+l]);
  s[j]=fmaf(axis,float(a.u[3*node+l]-a.previous[3*node+l]),s[j]);
  ds[j]=fmaf(axis,alpha*dx[3*i+l],ds[j]);
  if(j==2)dn_mapped=fmaf(axis,float(out[3*node+l]-a.u[3*node+l]),dn_mapped);
 }
 float gap=s[2],next=gap+dn_mapped;
 if(!(gap>0.f && next>0.f) || fminf(gap,next)>=dh)return;
 float eps=float(a.friction_eps_mm),inv=rsqrtf(eps*eps+s[0]*s[0]+s[1]*s[1]);
 float f=float(a.mu)/k,pressure=plane_pressure(gap,dh),ratio=fminf(1.f,gap/dh),y=ratio-1.f;
 float kn=-1000.f*(2.f*logf(ratio)+4.f*y/ratio-y*y/(ratio*ratio));
 float dot=s[0]*ds[0]+s[1]*ds[1],v[2];
 for(int j=0;j<2;++j)
  v[j]=(s[j]+ds[j])+f*inv*(pressure*(s[j]+ds[j]-s[j]*dot*inv*inv)-kn*ds[2]*s[j]);
 float mag=hypotf(v[0],v[1]),coeff=f*plane_pressure(next,dh);
 float lo=0.f,hi=mag;
 for(int iter=0;iter<23;++iter){
  float mid=.5f*(lo+hi);
  if(mid*(1.f+coeff*rsqrtf(eps*eps+mid*mid))<mag)lo=mid;else hi=mid;
 }
 float scale=mag>0.f?.5f*(hi+lo)/mag:0.f;
 float correction[2]={scale*v[0]-s[0]-ds[0],scale*v[1]-s[1]-ds[1]};
 float bound=2.f*sqrtf(ds[0]*ds[0]+ds[1]*ds[1]+ds[2]*ds[2]);
 float lim=fminf(1.f,bound/fmaxf(1e-20f,hypotf(correction[0],correction[1])));
 for(int j=0;j<3;++j)out[3*node+j]+=double(lim*(float(a.pose[j])*correction[0]+float(a.pose[3+j])*correction[1]));
}
__global__ void plane_trial(Layout a,const float* dx,const Control* c,double* out,float k,const float* local,float kt){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<a.nf){
  if(local && a.surface_of_free[i]>=0 && isfinite(local[i]) && local[i]>0)k=local[i];
  plane_trial_node(i,a,dx,float(c->alpha),out,k);
  if(kt>0.f)shear_chart(i,a,dx,float(c->alpha),kt,out);
 }
}
__global__ void weighted_parts(int n,const double* r,const float* weight,double* partial){
 int t=threadIdx.x;float x=0.f;
 for(int i=128*blockIdx.x+t;i<n;i+=128*gridDim.x){float v=float(r[i]);x=fmaf(v,v*weight[i],x);}
 __shared__ float w[128];w[t]=x;__syncthreads();
 for(int j=64;j;j/=2){if(t<j)w[t]+=w[t+j];__syncthreads();}
 if(!t)partial[blockIdx.x]=w[0];
}
__global__ void sum_weights(int n,const double* p,double* dest){
 int t=threadIdx.x;__shared__ float w[128];w[t]=t<n?float(p[t]):0.f;__syncthreads();
 for(int j=64;j;j/=2){if(t<j)w[t]+=w[t+j];__syncthreads();}
 if(!t)*dest=w[0];
}
// A failed coupled direction can be nearly singular under strong sliding.
 // Only the search tangent gets a diagonal shift. On rejection reconstruct
 // the unmodified residual at the last accepted point before another solve.
__global__ void flag_local_trial(Control* c,const double* trial){
 c->try_local=c->alpha>=.125 && c->sweep>=1. && trial[2]>0. && trial[3]>0.
              && isfinite(trial[1]) && trial[1]>=c->base;
 if(c->try_local)c->trial_du_bits=0;
}
// On a rejected large trial solve the scalar normal barrier exactly with
// the other nodes frozen and positive local substrate stiffness. This is a
// search correction only. The following swept test and nonlinear reassembly
// operate on the *combined* displacement relative to the accepted iterate.
__global__ void normal_smooth(Layout a,double* trial,float stiffness){
 int i=blockIdx.x*128+threadIdx.x;if(i>=a.nf)return;
 int v=a.surface_of_free[i];if(v<0)return;
 int node=a.free_id[i];float area=a.surface_area[v],dh=float(a.dh_mm);
 const float* data=a.plane_samples+28*v;float gap=data[12];
 if(!(gap>0.f) || gap>2.f*dh || !(area>0.f))return;
 float rn=0.f;
 for(int j=0;j<3;++j)rn=fmaf(float(a.pose[6+j]),float(a.nodal[3*i+j]),rn);
 float target=gap-(data[14]+rn/area)/stiffness;
 float goal=target;
 if(target<dh){
  float lo=0.f,hi=dh;
  for(int iter=0;iter<22;++iter){
   float m=.5f*(lo+hi);
   if(m-plane_pressure(m,dh)/stiffness<target)lo=m;else hi=m;
  }
  goal=.5f*(lo+hi);
 }
 float change=fmaxf(-.8f*gap,fminf(dh,goal-gap));
 for(int j=0;j<3;++j)trial[3*node+j]+=change*a.pose[6+j];
}
__global__ void shift_diagonal(int n,const int* row,const int* col,float* A,const Control* c,bool relative){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n || c->ridge==0.f)return;
 for(int j=row[i];j<row[i+1];++j)if(col[j]==i){
  for(int k=0;k<3;++k)A[9*j+4*k]+=c->ridge*(relative?fmaxf(1.e-6f,fabsf(A[9*j+4*k])):1.f);
  return;
 }
}
__global__ void adjust_shift(Control* c,const double* trial,int release,bool ccd_trust){
 c->retry_ridge=0;

 if(c->accepted){
  if(ccd_trust && c->alpha<.1 && c->raw_du>.02){
   // A direction shortened by CCD can stagnate without any line-search
   // rejection. Condition the next search direction, then resume the
   // unshifted coupled Newton equation as soon as full steps are safe.
   float inferred=.002f*(.1f/fmaxf(1.e-6f,float(c->alpha))-1.f);
   c->ridge=fminf(.5f,fmaxf(inferred,4.f*c->ridge));
  }else if(ccd_trust && c->ridge>0.f && c->alpha<.5){
   // Retain this search-only trust parameter until CCD accepts a useful step.
  }else if(c->backtracks>6 && trial[1]>.97*c->base)c->ridge=fminf(2.f,fmaxf(.02f,4.f*c->ridge));
  else if(release && c->backtracks==1 && trial[1]<c->base){
   // Successful unshortened descent permits another attempt at the physical
   // tangent. A subsequent rejection still re-enters the guarded ridge branch.
   c->ridge=ccd_trust?(c->ridge>1.e-4f?.25f*c->ridge:0.f):(release==2?0.f:(c->ridge>.001f?.25f*c->ridge:0.f));
  }else if(c->backtracks<=2 && trial[1]<.5*c->base)c->ridge=c->ridge>.01f?.25f*c->ridge:0.f;
  c->ridge_tries=0;
 }else if((c->status==5 || c->status==6) && c->ridge_tries<5 && c->round<62){
  c->ridge=fminf(4.f,fmaxf(.02f,4.f*c->ridge));
  ++c->ridge_tries;c->retry_ridge=1;c->status=0;c->live=1;
 }
}
__global__ void initial_seed(Control* c,const double* v,bool reset){
 c->seed_d=v[3];c->seed_J=v[2];c->reset_seed=reset && !(v[2]>0.);
}
__global__ void inspect_seed(Control* c,const double* v,bool repair){
 c->retreat=repair && !(v[3]>0.) && v[2]>0. && c->retreat_count<5;
 if(c->retreat)++c->retreat_count;
}
__global__ void retract_box_seed(Layout a,double* u,const Control* c){
 int i=blockIdx.x*128+threadIdx.x;if(i>=a.nf)return;
 int v=a.free_id[i];int top=a.column_top[v];
 // The local z axis points from the rigid PCB towards the opponent jaw.
 // Retract smoothly to the fixed PCB. Recheck all triangles and tets.
 double w=fmin(1.,fmax(0.,a.X[3*v+2]/a.X[3*top+2]));
 u[3*v+2]-=w*.001*double(1<<(c->retreat_count-1));
}
__global__ void record_merit(Control* c){
 c->recent_merit[c->merit_count%5]=c->base;
 ++c->merit_count;
}
__global__ void test_trial(Control* c,const double* v,bool weighted,bool mapped,bool early_ridge,bool nonmonotone,bool watchdog,cudaGraphConditionalHandle loop){
 // A GLL step is measured against its rolling residual reference; a
 // weighted step uses the same frozen diagonal in both norms.
 double progress_base=weighted?c->weighted_base:c->base;
 double progress_trial=weighted?c->weighted_trial:v[1];
 c->accepted=v[2]>0 && v[3]>0 && isfinite(v[1]) && v[1]<(1.-1.e-4*c->alpha)*c->base;
 if(weighted)c->accepted=v[2]>0 && v[3]>0 && isfinite(v[1]) && v[1]<=4.*c->base &&
                         c->weighted_trial<(1.-1.e-4*c->alpha)*c->weighted_base;
 if(nonmonotone && mapped && !c->accepted && c->backtracks>=2 &&
    c->sweep>=1. && v[2]>0. && v[3]>0. && isfinite(v[1])){
  double ref=c->base;
  for(int j=0;j<min(c->merit_count,5);++j)ref=fmax(ref,c->recent_merit[j]);
  // Use a rolling bound and a per-trial cap. The terminal witness stays exact.
  c->accepted=v[1]<fmin(1.05*c->base,(1.-1.e-4*c->alpha)*ref);
  if(c->accepted){progress_base=ref;progress_trial=v[1];}
 }
 if(watchdog && mapped && !c->accepted && c->backtracks>=4 && c->sweep>=1. &&
    v[2]>0. && v[3]>0. && isfinite(v[1]) && v[1]<=1.05*c->base &&
    (!c->watchdog_round || (c->round+1>=c->watchdog_round+5 && c->base<c->watchdog_base))){
  c->accepted=true;progress_base=c->watchdog_round?c->watchdog_base:c->base;progress_trial=v[1];
  c->watchdog_round=c->round+1;c->watchdog_base=c->base;
 }
 c->mapped_direction=mapped;
 if(mapped && !(c->sweep>=1.))c->accepted=false;
 if(c->accepted)c->last_slow=progress_base>0. && progress_trial>(1.-1.e-3)*(1.-1.e-3)*progress_base;
 if(mapped && !c->accepted)c->trial_du_bits=0;
 ++c->backtracks;
 c->search=!c->accepted && c->backtracks<(early_ridge && c->ridge_tries<2?6:20);
 if(!c->accepted)c->alpha*=.5;
 if(!c->accepted && !c->search){c->status=6;c->live=0;}
 cudaGraphSetConditional(loop,c->search);
}
__global__ void accept(int n,double* u,const double* v,Control* c){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n && c->accepted)u[i]=v[i];
 if(!i){auto& row=c->rows[c->round];row.defect=c->defect;row.du=c->accepted?(c->mapped_direction?__uint_as_float(c->trial_du_bits):c->raw_du*c->alpha):0.;row.scale=c->alpha;row.backtracks=c->backtracks;++c->round;}
}
__global__ void ccd_limit(Control* c,const double* limit){c->alpha=*limit;if(!(c->alpha>0.)){c->search=0;c->status=6;c->live=0;}}
__global__ void certify(Control* c,const double* v,double tol,double l2sq_limit){
 c->max_N=v[0];c->l2sq=v[1];c->J=v[2];c->d=v[3];
 if(!c->status && (!(v[2]>0.) || !(v[3]>0.) || !(v[0]<=tol) || !(v[1]<=l2sq_limit)))c->status=10;
}
inline void check(cudaError_t error){if(error)throw std::runtime_error(cudaGetErrorString(error));}
// With fixed cuDSS dense descriptors, cuDSS emits two 8-byte H2D pointer
// bindings into its captured solve. CUDA WHILE bodies require device copies.
// Only immutable descriptors owned by this session may be hoisted.
struct DenseBindings {
 const float* rhs{};const float* solution{};const float* sp_rhs{};const float* sp_sol{};int size{};void** device{};
 void convert(cudaGraph_t leaf){
  size_t count=0;if(cuGraphGetNodes(leaf,nullptr,&count)!=CUDA_SUCCESS)throw std::runtime_error("graph node count");
  std::vector<CUgraphNode> nodes(count);
  if(count && cuGraphGetNodes(leaf,nodes.data(),&count)!=CUDA_SUCCESS)throw std::runtime_error("graph node lookup");
  for(auto node:nodes){
   CUgraphNodeType type{};if(cuGraphNodeGetType(node,&type)!=CUDA_SUCCESS)throw std::runtime_error("graph node type");
   if(type!=CU_GRAPH_NODE_TYPE_MEMCPY)continue;
   CUDA_MEMCPY3D copy{};if(cuGraphMemcpyNodeGetParams(node,&copy)!=CUDA_SUCCESS)throw std::runtime_error("graph copy parameters");
   if(copy.srcMemoryType!=CU_MEMORYTYPE_HOST)continue;
   if(copy.dstMemoryType!=CU_MEMORYTYPE_DEVICE || copy.WidthInBytes!=sizeof(void*) || copy.Height!=1 || copy.Depth!=1 || copy.srcXInBytes || copy.srcY || copy.srcZ)
    throw std::runtime_error("unsupported online host operand in direct solve");
   const void* value=nullptr;std::memcpy(&value,copy.srcHost,sizeof(value));
   int slot=value==rhs?0:value==solution?1:-1;
   std::uint64_t words=0;std::memcpy(&words,copy.srcHost,sizeof(words));
   if(sp_rhs && value==sp_rhs)slot=4;
   if(sp_sol && value==sp_sol)slot=5;
   if(words==(std::uint64_t(size-1)<<32))slot=2;
   if(words==(std::uint64_t(size)<<32))slot=3;
   if(slot<0){
    std::uint64_t bits=0;std::memcpy(&bits,copy.srcHost,sizeof(bits));std::fprintf(stderr,"cuDSS captured scalar = 0x%016llx\n",static_cast<unsigned long long>(bits));
    throw std::runtime_error("cuDSS host operand is not a fixed RHS or solution descriptor");
   }
   copy.srcMemoryType=CU_MEMORYTYPE_DEVICE;copy.srcHost=nullptr;copy.srcDevice=reinterpret_cast<CUdeviceptr>(device+slot);
   if(cuGraphMemcpyNodeSetParams(node,&copy)!=CUDA_SUCCESS)throw std::runtime_error("setting immutable binding");
  }
 }
};
struct Builder {
 cudaGraph_t graph;cudaStream_t stream;cudaGraphNode_t tail{};DenseBindings* bindings{};std::vector<cudaGraph_t>* bodies{};
 void leaf(cudaGraph_t source){
  cudaGraphNode_t node;
  auto rc=cudaGraphAddChildGraphNode(&node,graph,tail?&tail:nullptr,tail?1:0,source);
  if(rc!=cudaSuccess){cudaGraphDebugDotPrint(source,"/tmp/tactile_rejected_leaf.dot",0);throw std::runtime_error(std::string("nested graph leaf: ")+cudaGetErrorString(rc));}
  tail=node;
 }
 void add(const std::function<void()>& fn){
  cudaGraph_t segment{};check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
  try{fn();check(cudaGetLastError());}
  catch(...){cudaStreamEndCapture(stream,&segment);if(segment)cudaGraphDestroy(segment);throw;}
  check(cudaStreamEndCapture(stream,&segment));
  try{if(bindings)bindings->convert(segment);leaf(segment);}catch(...){cudaGraphDestroy(segment);throw;}
  check(cudaGraphDestroy(segment));
 }
 void branch(const int* flag,bool loop,const std::function<void(Builder&)>& make){
  conditional(flag,loop,false,[&](Builder& b,cudaGraphConditionalHandle){make(b);});
 }
 void conditional(const int* flag,bool loop,bool controls_own_tail,const std::function<void(Builder&,cudaGraphConditionalHandle)>& make){
  cudaGraphConditionalHandle h;check(cudaGraphConditionalHandleCreate(&h,graph,0,0));
  add([&]{predicate<<<1,1,0,stream>>>(h,flag);});
  cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=h;
  p.conditional.type=loop?cudaGraphCondTypeWhile:cudaGraphCondTypeIf;p.conditional.size=1;
  cudaGraphNode_t node;check(cudaGraphAddNode(&node,graph,tail?&tail:nullptr,tail?1:0,&p));tail=node;
  bodies->push_back(p.conditional.phGraph_out[0]);
  Builder body{bodies->back(),stream,nullptr,bindings,bodies};make(body,h);
  if(loop && !controls_own_tail)body.add([&]{predicate<<<1,1,0,stream>>>(h,flag);});
 }
};
__global__ void pair_save(Control* c,const double* v){
 c->base=v[1];c->J=v[2];c->d=v[3];
}
__global__ void pair_commit(int n,const double* trial,double* current,const double* v,const Control* c){
 int i=blockIdx.x*128+threadIdx.x;
 if(i<n && c->J>0. && c->d>0. && c->sweep>=1. && v[2]>0. && v[3]>0. &&
    c->defect<=.005 && isfinite(v[1]) && v[1]<.9999*c->base)current[i]=trial[i];
}
__global__ void pair_defect(Control* c,const double* v){c->defect=v[0];}

struct Runtime {

 int *ccd_face_safe{},*ccd_tet_safe{};int ccd_faces{},ccd_tets{};
 cudaGraph_t root{};cudaGraphExec_t exec{};Control* dev{};Control* host{};
 DenseBindings bindings{};GraphCounts audit{};cudaGraphExec_t pair_before{},pair_after{};
 int* unresolved_faces{};float* local_knn{};float* chol_sums{};NormalSite* normal_sites{};float* physical_sites{};float* prec_faces{};float* prec_blocks{};
 const double* work_slot{};double eta{},mu{},tol{};int build_error{};
 ~Runtime(){if(ccd_face_safe)cudaFree(ccd_face_safe);if(ccd_tet_safe)cudaFree(ccd_tet_safe);if(unresolved_faces)cudaFree(unresolved_faces);if(pair_before)cudaGraphExecDestroy(pair_before);if(pair_after)cudaGraphExecDestroy(pair_after);if(normal_sites)cudaFree(normal_sites);if(physical_sites)cudaFree(physical_sites);if(prec_blocks)cudaFree(prec_blocks);if(prec_faces)cudaFree(prec_faces);if(chol_sums)cudaFree(chol_sums);if(local_knn)cudaFree(local_knn);if(exec)cudaGraphExecDestroy(exec);if(root)cudaGraphDestroy(root);if(bindings.device)cudaFree(bindings.device);if(dev)cudaFree(dev);if(host)cudaFreeHost(host);}
 void build(Layout a,const void* tangent,LinearMemory& m,SearchScratch& w,cudaStream_t s,double threshold){
  if(a.kind==2 && std::getenv("TACTILE_BOX_COMPACT"))
   check(cudaMalloc(&unresolved_faces,(1ull+a.nface)*sizeof(int)));
  eta=a.eta;mu=a.mu;tol=threshold;
  const double l2sq_limit=equilibrium_l2_squared(a.nf,tol,a.fast_witness);
  const char* cap=std::getenv("TACTILE_MG_ETA_CAP");
  const double eta_cap=cap?fmin(.005,fmax(.002,std::atof(cap))):.003;
  const int n=3*a.nf,tiles=std::min(SearchScratch::check_blocks,(n+127)/128);
  check(cudaMalloc(&dev,sizeof(Control)));check(cudaMallocHost(&host,sizeof(Control)));
  const char* near_flag=std::getenv("TACTILE_NEAR_WITNESS");
  const char* near_fr3=std::getenv("TACTILE_FR3_NEAR_WITNESS");
  const bool near_witness=a.fast_witness && ((a.kind==1 && near_flag && near_flag[0]=='1') ||
                          ((a.kind==2 || a.kind==5) && near_fr3 && near_fr3[0]=='1'));
  const char* polish_flag=std::getenv("TACTILE_WITNESS_POLISH");
  const int polish=polish_flag?std::clamp(std::atoi(polish_flag),0,2):0;
  const char* polish_min=std::getenv("TACTILE_WITNESS_POLISH_MIN_N");
  const double polish_floor=polish_min?std::atof(polish_min):1.e-7;
  if(!(polish_floor>=0. && polish_floor<=tol))
   throw std::invalid_argument("invalid optional witness polish floor");
  const char* phase_flag=std::getenv("TACTILE_GRAPH_PHASES");
  const bool timed=phase_flag && std::strcmp(phase_flag,"0")!=0;
  auto mark=[&](int id){if(timed)stamp<<<1,1,0,s>>>(dev,id);};
  const bool relaxed_mg=std::getenv("TACTILE_MG_FROB")!=nullptr;
  const char* frob_setting=std::getenv("TACTILE_MG_FROB_REL");
  char* tail=nullptr;
  const double frob=frob_setting?std::strtod(frob_setting,&tail):.01;
  if(!(frob>0. && frob<=1.) || (tail && *tail))throw std::invalid_argument("invalid MG relative Frobenius tolerance");
  const double movement=relaxed_mg?.04:.001;
  const bool mg=w.mg_source[0]!=nullptr;
  const int history_size=std::max(3*m.nfull,a.kind==tactile::Plane?a.surface_count:a.nface*a.order);
  const char* normal_map=std::getenv(a.kind==1?"TACTILE_PLANE_TRIAL_K":"TACTILE_FR3_TRIAL_K");
  const float normal_k=normal_map?float(std::atof(normal_map)):0.f;
  const char* shear=std::getenv("TACTILE_SHEAR_K");
  const float shear_k=shear?float(std::atof(shear)):0.f;
  const bool mapped=a.ccd_search && normal_k>0.f && (
      (mg && a.kind==1 && a.surface_of_free) || (a.fast_witness && (a.kind==2 || a.kind==5) && a.column_top));
  const bool watchdog=mg && a.kind==1 && std::getenv("TACTILE_BOUNDARY_WATCHDOG");
  const bool nonmonotone=mg && a.kind==1 && std::getenv("TACTILE_GLL5");
  const bool weighted=mg && a.plane_merit && std::getenv("TACTILE_GRAPH_MERIT") && std::strcmp(std::getenv("TACTILE_GRAPH_MERIT"),"1")==0;
  const char* bsr=std::getenv("TACTILE_BSR_CHECK");const char* lm=std::getenv("TACTILE_PLANE_LM");
  const char* release_env=std::getenv("TACTILE_RIDGE_RELEASE");
  const int release=release_env?std::clamp(std::atoi(release_env),0,2):0;
  const bool shifted=mg && w.bsr_row && lm && lm[0]=='1' && (a.kind==1 || std::getenv("TACTILE_FR3_RIDGE"));
  const bool rel_ridge=shifted && std::getenv("TACTILE_REL_RIDGE");
  const bool use_blocks=mg && w.bsr_row && w.bsr_col && !weighted && a.fast_witness && bsr && bsr[0]=='1';
  const char* relax=std::getenv("TACTILE_PLANE_SMOOTH");
  const float substrate=relax?float(std::atof(relax)):0.f;
  const bool local_correct=mapped && a.fast_witness && a.kind==1 && a.surface_area && substrate>0.f;
  auto weighted_score=[&](double* out){
   weighted_parts<<<tiles,128,0,s>>>(n,a.nodal,w.merit_weights,w.partials);
   sum_weights<<<1,128,0,s>>>(tiles,w.partials,out);
  };
  auto direct=[&](int phase){auto& k=w.cached_lu;if(k.equilibrate && phase==CUDSS_PHASE_FACTORIZATION)lu_krylov::diagonal<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,k.old_diag,k.scale,true);auto rc=cudssExecute(m.handle,phase,m.config,m.data,m.matrix,m.xmat,m.bmat);if(rc!=CUDSS_STATUS_SUCCESS)throw std::runtime_error("cuDSS phase "+std::to_string(phase)+" status "+std::to_string(int(rc)));};
  auto geometry=[&](Layout& sample,const double* old){
   sample.certified_gaps=sample.kind==2 && sample.prune_faces?m.gaps:nullptr;
   sample.inactive_faces=sample.certified_gaps?w.inactive_faces:nullptr;
   sample.link_masks=sample.kind==5 && sample.chain_candidates?w.link_masks:nullptr;
   if(sample.link_masks)chain_bounds(sample,old,m.gaps,s);
   else face_bounds(sample,sample.u,old,m.gaps,s);
   if(sample.fan_seed_cache && !sample.fan_float)realize_fan<<<sample.nface,128,0,s>>>(sample,m.gaps,sample.lagged);
   if(sample.link_masks){
    sample.certified_gaps=m.gaps;sample.inactive_faces=w.inactive_faces;
    classify_chain_faces<<<(a.nface+127)/128,128,0,s>>>(sample,m.gaps,w.inactive_faces);
   }else if(sample.inactive_faces){classify_box_faces<<<(sample.nface+127)/128,128,0,s>>>(sample,w.inactive_faces);(sample.fast_witness && sample.feature_float?refresh_active_box_faces32:refresh_active_box_faces)<<<sample.nface,64,0,s>>>(sample);}
   else if(sample.kind==2 && (sample.dh_mm!=.005 || sample.feature_bits))(sample.fast_witness && sample.feature_float?refresh_active_box_faces32:refresh_active_box_faces)<<<sample.nface,64,0,s>>>(sample);
   else if(sample.kind==2)refresh_box_face<<<sample.nface,64,0,s>>>(sample.nface,sample.order,sample.tri,sample.X,sample.u,sample.pose,sample.shape,const_cast<double*>(sample.weights),false);
  };
  auto evaluate=[&](Layout sample,const double* old,const double* loads=nullptr){
   geometry(sample,old);if(loads)sample.inactive_faces=nullptr;check(equilibrium_mode(&sample,m.face_free,s,loads));
   if(sample.fast_witness)report_state<float><<<tiles,128,0,s>>>(a.nf,a.nt,a.nface,a.nodal,a.J,m.gaps,w.partials);
   else report_state<<<tiles,128,0,s>>>(a.nf,a.nt,a.nface,a.nodal,a.J,m.gaps,w.partials);
   finish_checks<false><<<1,32,0,s>>>(tiles,w.partials,m.stats);
  };
  ccd_faces=a.nface;ccd_tets=a.nt;
  check(cudaMalloc(&ccd_face_safe,a.nface*sizeof(int)));
  check(cudaMalloc(&ccd_tet_safe,a.nt*sizeof(int)));
  check(cudaMemsetAsync(ccd_face_safe,0,a.nface*sizeof(int),s));
  check(cudaMemsetAsync(ccd_tet_safe,0,a.nt*sizeof(int),s));
  a.ccd_face_safe=ccd_face_safe;a.ccd_tet_safe=ccd_tet_safe;
  a.ccd_counts=std::getenv("TACTILE_CCD_AUDIT")?dev->ccd_counts:nullptr;
  a.interval_ccd_roots=std::getenv("TACTILE_FLOAT_CCD_ROOTS")!=nullptr;
  Layout current=a;current.u=m.comm;
  // The legacy refresh heuristic reads per-face loads. Its finite element
  // reduction stays intact when that heuristic is selected.
  current.skip_air_writes=a.fast_witness && a.element_offsets && (a.kind==2 || a.kind==5);
  current.plane_direct=mg && a.fast_witness && a.surface_area;
  Layout trial=current;trial.u=m.trial;
  if(a.kind==1 && mapped && w.bsr_row && current.plane_direct && std::getenv("TACTILE_KNN")){
   // Fused assembly retains a separate elastic-only diagonal for K_nn.
   check(cudaMalloc(&local_knn,a.nf*sizeof(float)));
  }
  if(mapped && a.kind!=1 && a.face_offsets && std::getenv("TACTILE_FR3_SITE_MAP"))
   check(cudaMalloc(&normal_sites,sizeof(NormalSite)*a.nf));
  auto assemble=[&]{
   current.inactive_faces=((current.kind==2 && current.prune_faces)||(current.kind==5 && current.chain_candidates))?w.inactive_faces:nullptr;
   check(assemble_tangent(&current,tangent,s));
   if(local_knn)project_normal_elastic(current,tangent,w.bsr_row,w.bsr_col,local_knn,s);
   if(shifted)shift_diagonal<<<(a.nf+127)/128,128,0,s>>>(a.nf,w.bsr_row,w.bsr_col,m.blocks,dev,rel_ridge);

   if(!use_blocks)csr_values<<<(m.nnz+127)/128,128,0,s>>>(m.nnz,m.order,m.blocks,m.values);
   negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
  };
  auto defect=[&]{
   if(use_blocks)check_linear_blocks<float><<<tiles,128,0,s>>>(n,w.bsr_row,w.bsr_col,m.blocks,m.b,m.direct_x,w.partials);
   else if(a.fast_witness)check_linear<float><<<tiles,128,0,s>>>(n,m.ip,m.col,m.values,m.b,m.direct_x,w.partials);
   else check_linear<<<tiles,128,0,s>>>(n,m.ip,m.col,m.values,m.b,m.direct_x,w.partials);
   finish_checks<true><<<1,32,0,s>>>(tiles,w.partials,m.stats);
  };
  // cuDSS may allocate on its first numerical phase; complete setup outside capture.
  // The cached graph handles the normal solve; unsupported conditional direct
  // fallback is always surfaced in the run counters.
  auto& sp=w.lagged_spd;

  const bool use_sp=!mg && a.factor_reuse && a.fast_witness && sp.handle && std::getenv("TACTILE_SYM_GCR");
  const bool adaptive=use_sp && std::getenv("TACTILE_ADAPTIVE_CHOL") && !w.cached_lu.equilibrate;
  const bool sticky=adaptive || (use_sp && std::getenv("TACTILE_STICKY_FACTOR") && !w.cached_lu.equilibrate);
  if(sticky && !adaptive && !w.factor_kind){check(cudaMalloc(&w.factor_kind,sizeof(int)));check(cudaMemsetAsync(w.factor_kind,0,sizeof(int),s));}
  if(use_sp && std::getenv("TACTILE_SPD_DIAG_GUARD"))check(cudaMalloc(&chol_sums,n*sizeof(float)));
  const bool physical=use_sp && (a.kind==2 || a.kind==5) && std::getenv("TACTILE_PHYSICAL_SPD");
  if(physical)check(cudaMalloc(&physical_sites,9ull*a.nface*a.order*sizeof(float)));
  if(physical || (use_sp && a.kind==2 && std::getenv("TACTILE_SPD_FACE_PROJECTION"))){
   check(cudaMalloc(&prec_faces,81ull*a.nface*sizeof(float)));
   check(cudaMalloc(&prec_blocks,m.nnz*sizeof(float)));
  }
  auto pack_chol=[&](){
    const float* blocks=m.blocks;
    if(prec_faces){
     face_psd_preconditioner(current,tangent,prec_faces,prec_blocks,physical_sites,s);
     blocks=prec_blocks;
    }
    symmetrize_triangle<<<(sp.nnz+127)/128,128,0,s>>>(sp.nnz,sp.order,sp.face_free,blocks,sp.values);
    if(chol_sums){
     check(cudaMemsetAsync(chol_sums,0,n*sizeof(float),s));
     symmetric_row_sums<<<(n+127)/128,128,0,s>>>(n,sp.ip,sp.col,sp.values,chol_sums);
     guard_cholesky<<<(n+127)/128,128,0,s>>>(n,sp.ip,sp.col,chol_sums,sp.values);
    }
  };
  auto chol=[&](int phase){
   if(phase==CUDSS_PHASE_FACTORIZATION)pack_chol();
   if(cudssExecute(sp.handle,phase,sp.config,sp.data,sp.matrix,sticky?m.xmat:sp.xmat,sticky?m.bmat:sp.bmat)!=CUDSS_STATUS_SUCCESS)
    throw std::runtime_error("symmetric preconditioner cuDSS phase failed");
  };
if(!mg){
   evaluate(current,m.comm);assemble();
   if(!m.analyzed){direct(CUDSS_PHASE_ANALYSIS);m.analyzed=1;}
   direct(CUDSS_PHASE_FACTORIZATION);direct(CUDSS_PHASE_SOLVE);
   if(use_sp){if(!sp.analyzed){chol(CUDSS_PHASE_ANALYSIS);sp.analyzed=1;}chol(CUDSS_PHASE_FACTORIZATION);}
   check(cudaStreamSynchronize(s));
  }
  if(physical && std::getenv("TACTILE_PAIRED_GCR")){
   auto capture=[&](cudaGraphExec_t* out,const std::function<void()>& run){
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));run();
    cudaGraph_t graph{};check(cudaStreamEndCapture(s,&graph));
    auto rc=cudaGraphInstantiate(out,graph,0);cudaGraphDestroy(graph);check(rc);
   };
   capture(&pair_before,[&]{
    evaluate(current,m.comm);pair_save<<<1,1,0,s>>>(dev,m.stats);assemble();pack_chol();
   });
   capture(&pair_after,[&]{
    negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
    check(cudaMemcpyAsync(m.direct_x,w.cached_lu.x,n*sizeof(float),cudaMemcpyDeviceToDevice,s));
    defect();pair_defect<<<1,1,0,s>>>(dev,m.stats);
    check(cudaMemcpyAsync(m.trial,m.comm,3ull*m.nfull*sizeof(double),cudaMemcpyDeviceToDevice,s));
    trial_step<<<(n+127)/128,128,0,s>>>(n,a.free_id,m.comm,m.direct_x,1.,m.trial);
    step_ccd::evaluate(current,m.trial,&dev->sweep,s);
    evaluate(trial,m.comm);
    pair_commit<<<(3*m.nfull+127)/128,128,0,s>>>(3*m.nfull,m.trial,m.comm,m.stats,dev);
   });
  }
  if(!mg){
   bindings.rhs=m.b;bindings.solution=m.direct_x;bindings.size=n;
   bindings.sp_rhs=sp.b;bindings.sp_sol=sp.direct_x;
   std::uint64_t dense[]={reinterpret_cast<std::uintptr_t>(m.b),reinterpret_cast<std::uintptr_t>(m.direct_x),std::uint64_t(n-1)<<32,std::uint64_t(n)<<32,reinterpret_cast<std::uintptr_t>(sp.b),reinterpret_cast<std::uintptr_t>(sp.direct_x)};
   check(cudaMalloc(&bindings.device,sizeof(dense)));check(cudaMemcpy(bindings.device,dense,sizeof(dense),cudaMemcpyHostToDevice));
  }
  check(cudaGraphCreate(&root,0));std::vector<cudaGraph_t> bodies{root};
  auto krylov_iteration=[&](Builder& body){
   if(w.half_head){
    body.leaf(w.half_head);
    body.branch(w.half_needed,false,[&](Builder& finish){finish.leaf(w.half_tail);});
   }else body.leaf(w.mg_source[2]);
  };
  Builder g{root,s,nullptr,mg?nullptr:&bindings,&bodies};
  g.add([&]{initialize<<<1,1,0,s>>>(dev);if(w.mg_round_probe)check(cudaMemsetAsync(w.mg_round_probe,0,(1+65*5+a.surface_count)*sizeof(int),s));mark(-1);evaluate(current,m.comm);mark(0);});
  g.add([&]{initial_seed<<<1,1,0,s>>>(dev,m.stats,a.kind!=tactile::Plane);});
  if(a.kind!=tactile::Plane)g.branch(&dev->reset_seed,false,[&](Builder& reset){
   reset.add([&]{check(cudaMemcpyAsync(m.comm,a.previous,3ull*m.nfull*sizeof(double),cudaMemcpyDeviceToDevice,s));evaluate(current,m.comm);});
  });
  if(a.kind!=tactile::Plane && a.column_top){
   const bool repair=a.kind!=tactile::Mesh && std::getenv("TACTILE_BOX_SEED_REPAIR");
   g.add([&]{inspect_seed<<<1,1,0,s>>>(dev,m.stats,repair);});
   if(repair)g.branch(&dev->retreat,true,[&](Builder& b){b.add([&]{
    retract_box_seed<<<(a.nf+127)/128,128,0,s>>>(current,m.comm,dev);
    evaluate(current,m.comm);inspect_seed<<<1,1,0,s>>>(dev,m.stats,true);
   });});
  }

  g.branch(&dev->live,true,[&](Builder& newton){
   newton.add([&]{if(w.mg_round_probe)probe_round<<<std::max(1,(a.surface_count+127)/128),128,0,s>>>(current,dev,w.mg_round_probe,w.mg_ridge_trace);assess_current<<<1,1,0,s>>>(dev,m.stats,tol,l2sq_limit,a.kind==1,a.kind==1 && tol>1.e-4,near_witness,near_witness && (a.kind!=1 || watchdog),watchdog?.05:.01,(std::getenv("TACTILE_AIR_EQUILIBRIUM_EXIT") && std::getenv("TACTILE_AIR_EQUILIBRIUM_EXIT")[0]=='0')?INFINITY:a.dh_mm);});
   if(a.fast_witness)newton.branch(&dev->check_candidate,false,[&](Builder& verify){
    verify.add([&]{Layout exact=current;exact.fast_witness=false;exact.plane_direct=false;evaluate(exact,m.comm);confirm_candidate<<<1,1,0,s>>>(dev,m.stats,tol,l2sq_limit,polish,polish_floor, a.kind==tactile::Plane?6.4e-5:tol*tol);});
   });
   newton.branch(&dev->need_step,false,[&](Builder& step){
    step.add([&]{mark(-1);if(nonmonotone)record_merit<<<1,1,0,s>>>(dev);});
    step.add([&]{assemble();});
    step.add([&]{
      if(weighted){residual_weights<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,w.merit_weights);weighted_score(&dev->weighted_base);}
      mark(1);});
    if(mg){
     if(w.mg_numeric){
      step.add([&]{
       configure_mg<<<1,1,0,s>>>(dev,w.mg_eta,w.mg_refreshed,relaxed_mg?nullptr:w.mg_reusable,w.mg_reuse,tol,eta_cap,a.kind!=1 && std::getenv("TACTILE_FR3_EW"));
       if(w.mg_reuse){
        compare_blocks<<<(w.mg_blocks+127)/128,128,0,s>>>(w.mg_blocks,m.blocks,w.mg_last_matrix,dev,relaxed_mg);
        compare_mg_history<<<(history_size+127)/128,128,0,s>>>(current,3*m.nfull,w.mg_active_saved,w.mg_saved_u,dev,false,movement);
        choose_refresh<<<1,1,0,s>>>(dev,relaxed_mg,float(frob*frob));
       }
      });
      step.branch(&dev->refresh,false,[&](Builder& refresh){
       refresh.leaf(w.mg_numeric);
       refresh.add([&]{
        if(w.mg_reuse)check(cudaMemcpyAsync(w.mg_last_matrix,m.blocks,9ull*w.mg_blocks*sizeof(float),cudaMemcpyDeviceToDevice,s));
        if(w.mg_reuse)compare_mg_history<<<(history_size+127)/128,128,0,s>>>(current,3*m.nfull,w.mg_active_saved,w.mg_saved_u,dev,true,movement);
        note_refresh<<<1,1,0,s>>>(w.mg_refreshed);
       });
      });
      step.leaf(w.mg_normalize);step.add([&]{note_apply<<<1,1,0,s>>>(w.mg_refreshed);});
     }else step.leaf(w.mg_source[0]);
     if(timed)step.add([&]{mark(2);});
     step.leaf(w.mg_source[1]);
     step.branch(w.krylov_live,true,[&](Builder& loop){krylov_iteration(loop);});
     step.leaf(w.mg_source[3]);
     if(w.mg_reuse){
      step.add([&]{defect();require_fresh<<<1,1,0,s>>>(dev,m.stats,w.mg_refreshed);});
      step.branch(&dev->retry_stale,false,[&](Builder& retry){
       retry.leaf(w.mg_numeric);
       retry.add([&]{
        if(w.mg_reuse)check(cudaMemcpyAsync(w.mg_last_matrix,m.blocks,9ull*w.mg_blocks*sizeof(float),cudaMemcpyDeviceToDevice,s));
        if(w.mg_reuse)compare_mg_history<<<(history_size+127)/128,128,0,s>>>(current,3*m.nfull,w.mg_active_saved,w.mg_saved_u,dev,true,movement);
        note_refresh<<<1,1,0,s>>>(w.mg_refreshed);
       });
       retry.leaf(w.mg_normalize);retry.leaf(w.mg_source[1]);
       retry.branch(w.krylov_live,true,[&](Builder& body){krylov_iteration(body);});
       retry.leaf(w.mg_source[3]);
      });
     }
     if(w.backup_start){
      step.add([&]{defect();check_backup<<<1,1,0,s>>>(dev,m.stats);});
      step.branch(&dev->run_backup,false,[&](Builder& retry){
       retry.leaf(w.backup_start);
       retry.branch(w.backup_live,true,[&](Builder& body){body.leaf(w.backup_iteration);});
       retry.leaf(w.backup_post);
      });
     }
    }else if(a.factor_reuse && w.cached_lu.control){
     auto& k=w.cached_lu;
     step.add([&]{if(k.equilibrate)lu_krylov::diagonal<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,k.old_diag,k.scale,false);configure_cached<<<1,1,0,s>>>(dev,tol);lu_krylov::initialize<<<1,128,0,s>>>(n,m.b,k.x,k.control,&dev->eta,.005f);});
     if(sticky && !adaptive)step.add([&]{select_factor<<<1,1,0,s>>>(dev,w.factor_kind);});
     if(use_sp && !sticky){
      if(std::getenv("TACTILE_SYM_REUSE"))
       step.branch(&dev->refresh_chol,false,[&](Builder& refresh){refresh.add([&]{chol(CUDSS_PHASE_FACTORIZATION);});});
      else step.add([&]{chol(CUDSS_PHASE_FACTORIZATION);});
     }
     auto krylov_loop=[&](Builder& parent,int fixed_factor){
      parent.branch(&k.control->live,true,[&](Builder& iterate){
       if(sticky && fixed_factor<0){
        iterate.branch(&dev->use_direct,false,[&](Builder& path){path.add([&]{direct(CUDSS_PHASE_SOLVE);});});
        iterate.branch(&dev->use_chol,false,[&](Builder& path){path.add([&]{chol(CUDSS_PHASE_SOLVE);});});
       }
       iterate.add([&]{
        if(k.equilibrate)lu_krylov::scale_rhs<<<(n+127)/128,128,0,s>>>(n,k.scale,m.b,k.saved_rhs);
        if(fixed_factor==1)direct(CUDSS_PHASE_SOLVE);
        else if(fixed_factor==0)chol(CUDSS_PHASE_SOLVE);
        else if(use_sp && !sticky){
         check(cudaMemcpyAsync(sp.b,m.b,n*sizeof(float),cudaMemcpyDeviceToDevice,s));
         chol(CUDSS_PHASE_SOLVE);
         check(cudaMemcpyAsync(m.direct_x,sp.direct_x,n*sizeof(float),cudaMemcpyDeviceToDevice,s));
        }else if(!sticky)direct(CUDSS_PHASE_SOLVE);
        if(k.equilibrate)lu_krylov::restore_rhs<<<(n+127)/128,128,0,s>>>(n,k.scale,m.direct_x,m.b,k.saved_rhs);
        lu_krylov::image<<<(n+127)/128,128,0,s>>>(n,m.ip,m.col,m.values,m.direct_x,k.az);
        lu_krylov::orthogonalize(n,m.b,m.direct_x,k,s);
       });
      });
     };
     if(adaptive || (sticky && std::getenv("TACTILE_STICKY_OUTER"))){
      // The factor is fixed throughout GCR. Select its solve graph once.
      step.branch(&dev->use_direct,false,[&](Builder& path){krylov_loop(path,1);});
      step.branch(&dev->use_chol,false,[&](Builder& path){krylov_loop(path,0);});
     }else krylov_loop(step,-1);
     auto verify_gcr=[&](Builder& graph){graph.add([&]{
      negative_rhs<<<(n+127)/128,128,0,s>>>(n,a.nodal,m.b);
      check(cudaMemcpyAsync(m.direct_x,k.x,n*sizeof(float),cudaMemcpyDeviceToDevice,s));
      defect();test_linear<<<1,1,0,s>>>(dev,m.stats,k.control,adaptive);
     });};
     verify_gcr(step);
     if(adaptive)step.branch(&dev->retry_chol,false,[&](Builder& retry){
      retry.add([&]{
       refreshed_chol<<<1,1,0,s>>>(dev);
       chol(CUDSS_PHASE_FACTORIZATION);
       lu_krylov::initialize<<<1,128,0,s>>>(n,m.b,k.x,k.control,&dev->eta,.005f);
      });
      krylov_loop(retry,0);verify_gcr(retry);
     });
     step.branch(&dev->recover_lu,false,[&](Builder& recover){
      recover.add([&]{direct(CUDSS_PHASE_FACTORIZATION);direct(CUDSS_PHASE_SOLVE);if(adaptive)use_step_lu<<<1,1,0,s>>>(dev);else if(sticky)remember_lu<<<1,1,0,s>>>(w.factor_kind);});
     });
    }else step.add([&]{direct(CUDSS_PHASE_FACTORIZATION);direct(CUDSS_PHASE_SOLVE);});
    step.add([&]{mark(3);defect();mark(4);start_search<<<1,1,0,s>>>(dev,m.stats,a.ccd_search,w.mg_iterations,w.mg_reusable);
     check(cudaMemcpyAsync(m.trial,m.comm,sizeof(double)*3*m.nfull,cudaMemcpyDeviceToDevice,s));});
    if(a.ccd_search && !mapped){
     const bool prune=std::getenv("TACTILE_CCD_DISTANCE") && (a.kind==2 || a.kind==5);
     step.add([&]{
      trial_step<<<(n+127)/128,128,0,s>>>(n,a.free_id,m.comm,m.direct_x,1.,m.trial);
      if(prune){
       step_ccd::clear<<<1,1,0,s>>>(m.stats);
       ccd_interval32::tetrahedra<<<(a.nt+127)/128,128,0,s>>>(current,m.trial,a.ccd_tet_safe);
       if(current.ccd_counts)ccd_interval32::count_tetrahedra<<<(a.nt+127)/128,128,0,s>>>(current);
       step_ccd::tet_roots<<<(a.nt+127)/128,128,0,s>>>(current,m.trial,m.stats);
       gate_face_ccd<<<1,1,0,s>>>(dev);
      }else step_ccd::evaluate(current,m.trial,m.stats,s);
     });
     if(prune)step.branch(&dev->face_ccd_needed,false,[&](Builder& contact){
      contact.add([&]{step_ccd::contact(current,m.trial,m.stats,s,m.gaps,unresolved_faces);});
     });
     step.add([&]{ccd_limit<<<1,1,0,s>>>(dev,m.stats);mark(5);});
    }
    if(normal_sites)step.add([&]{
     select_surface_sites<<<(a.nf+127)/128,128,0,s>>>(current,m.face_free,m.direct_x,normal_sites);
    });
    step.conditional(&dev->search,true,true,[&](Builder& line,cudaGraphConditionalHandle handle){
     line.add([&]{if(mapped){
       if(a.kind==1)plane_trial<<<(a.nf+127)/128,128,0,s>>>(current,m.direct_x,dev,m.trial,normal_k,local_knn,shear_k);
       else surface_trial<<<(a.nf+127)/128,128,0,s>>>(current,m.direct_x,dev,m.trial,normal_k,normal_sites);
       measure_trial<<<tiles,128,0,s>>>(3*m.nfull,m.comm,m.trial,&dev->trial_du_bits);
       step_ccd::evaluate(current,m.trial,&dev->sweep,s);
      }else step_on_device<<<(n+127)/128,128,0,s>>>(n,a.free_id,m.comm,m.direct_x,dev,m.trial);
      evaluate(trial,m.comm);if(local_correct)flag_local_trial<<<1,1,0,s>>>(dev,m.stats);});
     if(local_correct)line.branch(&dev->try_local,false,[&](Builder& repair){repair.add([&]{
      normal_smooth<<<(a.nf+127)/128,128,0,s>>>(trial,m.trial,substrate);
      measure_trial<<<tiles,128,0,s>>>(3*m.nfull,m.comm,m.trial,&dev->trial_du_bits);
      step_ccd::evaluate(current,m.trial,&dev->sweep,s);
      evaluate(trial,m.comm);
     });});
     if(a.fast_witness)line.branch(&dev->exact_merit,false,[&](Builder& witness){
      witness.add([&]{Layout exact=trial;exact.fast_witness=false;exact.plane_direct=false;evaluate(exact,m.comm);});
     });
     line.add([&]{if(weighted)weighted_score(&dev->weighted_trial);test_trial<<<1,1,0,s>>>(dev,m.stats,weighted,mapped,rel_ridge,nonmonotone,watchdog,handle);});
    });
    step.add([&]{mark(6);accept<<<(3*m.nfull+127)/128,128,0,s>>>(3*m.nfull,m.comm,m.trial,dev);});
    if(shifted){
     step.add([&]{adjust_shift<<<1,1,0,s>>>(dev,m.stats,release,a.kind!=tactile::Plane && std::getenv("TACTILE_CCD_TRUST"));});
     step.branch(&dev->retry_ridge,false,[&](Builder& reset){reset.add([&]{evaluate(current,m.comm);});});
    }
   });
  });
  if(a.fast_witness)g.branch(&dev->status,false,[&](Builder& failed){failed.add([&]{
   Layout exact=current;exact.fast_witness=false;mark(-1);evaluate(exact,m.comm);mark(7);
   certify<<<1,1,0,s>>>(dev,m.stats,tol,l2sq_limit);
  });});
  for(auto graph:bodies){
   GraphCounts counts{};
   if(tactile_mg_audit(graph,&counts))throw std::runtime_error("Newton graph audit failed");
   audit.nodes+=counts.nodes;audit.host+=counts.host;audit.memcpy_nodes+=counts.memcpy_nodes;
   audit.conditional+=counts.conditional;audit.child+=counts.child;
  }
  if(audit.host)throw std::runtime_error("HOST node in Newton or line search");
  cudaGraphInstantiateParams params{};
  auto rc=cudaGraphInstantiateWithParams(&exec,root,&params);
  if(rc!=cudaSuccess){
   cudaGraphDebugDotPrint(root,"/tmp/tactile_unified_uninstantiated.dot",0);
   cudaGraphNodeType type{};if(params.errNode_out)cudaGraphNodeGetType(params.errNode_out,&type);
   throw std::runtime_error(std::string("instantiate: ")+cudaGetErrorString(rc)+" result "+std::to_string(int(params.result_out))+" error node type "+std::to_string(int(type)));
  }
 }
};
}
extern "C" void dispose_unified_graph(void* handle){delete static_cast<graph_search::Runtime*>(handle);}
extern "C" int submit_primary_graph(const Layout& a,const void* tangent,LinearMemory& m,SearchScratch& w,cudaStream_t stream,bool trace,bool build_only=false){
 using graph_search::Runtime;
 prepare_plane(a,stream);
 double tolerance=a.stop_N;
 auto* impl=static_cast<Runtime*>(w.primary_graph);
 if(impl && impl->work_slot!=m.comm){
  std::swap(w.primary_graph,w.other_graph);impl=static_cast<Runtime*>(w.primary_graph);
 }

 if(impl && (a.mu!=impl->mu || a.eta!=impl->eta || tolerance!=impl->tol)){dispose_unified_graph(impl);impl=nullptr;w.primary_graph=nullptr;}
 if(!impl){
  impl=new Runtime;impl->work_slot=m.comm;w.primary_graph=impl;
  try{impl->build(a,tangent,m,w,stream,tolerance);}
  catch(const std::exception& e){cudaGetLastError();impl->build_error=1;std::fprintf(stderr,"unified conditional graph setup: %s\n",e.what());}
 }
 if(impl->build_error)return 9;
 if(build_only)return 0;
 ++w.graph_primary_calls;
 if(cudaGraphLaunch(impl->exec,stream)!=cudaSuccess)return 9;
 if(trace && cudaMemcpyAsync(impl->host,impl->dev,sizeof(graph_search::Control),cudaMemcpyDeviceToHost,stream)!=cudaSuccess)return 9;
 return 0;
}
extern "C" int primary_graph_counts(SearchScratch& w,int* out){
 auto* graph=static_cast<graph_search::Runtime*>(w.primary_graph);
 if(!graph || graph->build_error || !out)return -1;
 auto a=graph->audit;int fields[]={a.nodes,a.host,a.memcpy_nodes,a.conditional,a.child};
 std::copy_n(fields,5,out);return 0;
}
extern "C" const int* primary_graph_status(SearchScratch& w){
 return &static_cast<graph_search::Runtime*>(w.primary_graph)->dev->status;
}
extern "C" int fetch_primary_trace(SearchScratch& w,cudaStream_t stream){
 auto* graph=static_cast<graph_search::Runtime*>(w.primary_graph);
 if(!graph || graph->build_error)return 9;
 if(cudaMemcpyAsync(graph->host,graph->dev,sizeof(graph_search::Control),cudaMemcpyDeviceToHost,stream)!=cudaSuccess)return 9;
 return cudaStreamSynchronize(stream)==cudaSuccess?0:9;
}
extern "C" int finish_primary_graph(SearchScratch& w,NewtonLog* log){
 auto* impl=static_cast<graph_search::Runtime*>(w.primary_graph);
 if(!impl || impl->build_error)return 9;
 const auto& c=*impl->host;
 if(c.status && std::getenv("TACTILE_LINEAR_TRACE"))
  std::fprintf(stderr,"primary status=%d round=%d defect=%.9g max_N=%.9g du=%.9g bt=%d\n",c.status,c.round,c.defect,c.max_N,c.raw_du,c.backtracks);
 *log={};log->nit=std::min(96,c.round+1);log->status=c.status;log->syncs=1;
 std::copy_n(c.rows,log->nit,log->rows);
 log->rows[log->nit-1]={c.max_N,sqrt(c.l2sq),c.J,c.d,c.defect,c.raw_du*c.alpha,c.alpha,c.backtracks};
 ++w.passes;w.assessments+=log->nit;
 for(int k=0;k<log->nit-1;k++){
  const auto& r=log->rows[k];
  // Graph trials include the successful attempt; host ls is zero based.
  w.rejected_trials+=std::max(0,r.backtracks-int(r.du>0));
  ++w.linear_checks;w.last_defect=r.defect;w.peak_defect=std::max(w.peak_defect,r.defect);
 }
 w.coupled_rounds+=log->nit;
 if(c.status==0)++w.graph_completions;
 return c.status;
}

static int run_primary_graph(const Layout& a,const void* tangent,LinearMemory& m,SearchScratch& w,NewtonLog* log,cudaStream_t stream){
 int rc=submit_primary_graph(a,tangent,m,w,stream,true);if(rc)return rc;
 if(cudaStreamSynchronize(stream)!=cudaSuccess)return 9;
 return finish_primary_graph(w,log);
}

extern "C" int read_primary_phases(SearchScratch& scratch,double* out){
 auto* runtime=static_cast<graph_search::Runtime*>(scratch.primary_graph);
 if(!out || !runtime || runtime->build_error)return -1;
 for(int i=0;i<8;++i)out[i]=runtime->host->elapsed[i]*1.e-6;return 0;
}

extern "C" int primary_lu_stats(SearchScratch& scratch,int* out){
 auto* graph=static_cast<graph_search::Runtime*>(scratch.primary_graph);
 if(!graph || graph->build_error || !out)return -1;
 const auto& c=*graph->host;const int counts[]={c.gcr_attempts,c.gcr_hits,c.gcr_steps,c.gcr_refactors};
 std::copy_n(counts,4,out);return 0;
}

extern "C" void read_graph_seed(SearchScratch& w,double* out){auto* r=static_cast<graph_search::Runtime*>(w.primary_graph);if(r && r->host){out[0]=r->host->seed_d;out[1]=r->host->seed_J;out[2]=r->host->retreat_count;}}

extern "C" int fr3_pair_stage(SearchScratch& w,cudaStream_t s,bool after){
 auto* r=static_cast<graph_search::Runtime*>(w.primary_graph);
 auto g=r?(after?r->pair_after:r->pair_before):nullptr;
 return g?int(cudaGraphLaunch(g,s)):-1;
}
// Shared factorization and both triangular solves reside in one cuDSS block
// diagonal system. Each finger retains its own nonsymmetric operator and GCR basis.
extern "C" int fr3_pair_krylov(LinearMemory& joint,LinearMemory* m[2],SearchScratch* w[2],
                                int n,int half_nnz,cudaStream_t stream,cudaGraphExec_t* exec,bool build_only){
 if(!*exec){
  auto check=graph_search::check;
  cudaGraph_t graph{};
  check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
  for(int i=0;i<2;++i){
   check(cudaMemcpyAsync(joint.values+i*half_nnz,w[i]->lagged_spd.values,half_nnz*sizeof(float),cudaMemcpyDeviceToDevice,stream));
   auto& k=w[i]->cached_lu;lu_krylov::initialize<<<1,128,0,stream>>>(n,m[i]->b,k.x,k.control,nullptr,.005f);
  }
  auto apply=[&](int phase){
   if(cudssExecute(joint.handle,phase,joint.config,joint.data,joint.matrix,joint.xmat,joint.bmat)!=CUDSS_STATUS_SUCCESS)
    throw std::runtime_error("paired cuDSS phase failed");
  };
  apply(CUDSS_PHASE_FACTORIZATION);
  for(int j=0;j<lu_krylov::cap;++j){
   for(int i=0;i<2;++i)check(cudaMemcpyAsync(joint.b+i*n,m[i]->b,n*sizeof(float),cudaMemcpyDeviceToDevice,stream));
   apply(CUDSS_PHASE_SOLVE);
   for(int i=0;i<2;++i){
    auto& k=w[i]->cached_lu;auto& a=*m[i];float* z=joint.direct_x+i*n;
    lu_krylov::image<<<(n+127)/128,128,0,stream>>>(n,a.ip,a.col,a.values,z,k.az);
    lu_krylov::orthogonalize(n,a.b,z,k,stream);
   }
  }
  check(cudaStreamEndCapture(stream,&graph));auto rc=cudaGraphInstantiate(exec,graph,0);cudaGraphDestroy(graph);check(rc);
 }
 return build_only?0:int(cudaGraphLaunch(*exec,stream));
}

extern "C" int read_ccd_interval_counts(SearchScratch& scratch,cudaStream_t stream,int* out){
 auto* r=static_cast<graph_search::Runtime*>(scratch.primary_graph);
 if(!r)return 1;
 std::vector<int> faces(r->ccd_faces),tets(r->ccd_tets);
 if(cudaMemcpyAsync(faces.data(),r->ccd_face_safe,faces.size()*sizeof(int),cudaMemcpyDeviceToHost,stream)!=cudaSuccess)return 2;
 if(cudaMemcpyAsync(tets.data(),r->ccd_tet_safe,tets.size()*sizeof(int),cudaMemcpyDeviceToHost,stream)!=cudaSuccess)return 2;
 if(cudaStreamSynchronize(stream)!=cudaSuccess)return 3;
 std::fill_n(out,5,0);
 for(int x:faces)++out[x==0?2:x==0x3f800000?0:1];
 for(int x:tets)++out[x?3:4];
 return 0;
}

extern "C" int primary_ccd_counts(SearchScratch& w,unsigned long long* out){
 auto* g=static_cast<graph_search::Runtime*>(w.primary_graph);
 if(!g || !out || g->build_error)return -1;
 std::copy_n(g->host->ccd_counts,5,out);return 0;
}
