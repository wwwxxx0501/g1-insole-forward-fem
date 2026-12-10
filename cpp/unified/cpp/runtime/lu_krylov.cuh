#pragma once
// Right-preconditioned GCR (six directions). Image-space MGS makes this
// residual-minimizing for the nonsymmetric friction tangent. The original CSR
// and RHS supply an independent true-defect test before a direction is used.
#include <cstdlib>
namespace lu_krylov {
constexpr int cap=6;
struct State {int live,iteration,refactor;float rhs2,eta2,alpha,inverse;};
struct Work {
 float *x{},*az{},*basis_z{},*basis_w{};State* control{};float *partials{},*dots{};int tiles{},iteration_limit=cap;float *old_diag{},*scale{},*saved_rhs{};bool equilibrate{},early_refactor{};
 int n{};
 ~Work(){if(x)cudaFree(x);if(control)cudaFree(control);}
 bool reserve(int size){
  if(x)return n==size;
  n=size;
  if(const char* limit=std::getenv("TACTILE_LU_KRYLOV_CAP")){
   char* end=nullptr;const long parsed=std::strtol(limit,&end,10);
   if(end!=limit && !*end && parsed>=1 && parsed<=cap)iteration_limit=int(parsed);
  }
  tiles=std::min(128,(n+127)/128);
  if(cudaMalloc(&x,sizeof(float)*((5+2*cap)*n+cap*(tiles+1)))!=cudaSuccess)return false;
  az=x+n;basis_z=az+n;basis_w=basis_z+cap*n;partials=basis_w+cap*n;dots=partials+cap*tiles;old_diag=dots+cap;scale=old_diag+n;saved_rhs=scale+n;
  const char* opt=std::getenv("TACTILE_LU_SCALE");equilibrate=opt && opt[0]=='1';
  opt=std::getenv("TACTILE_LU_STALL");early_refactor=opt && opt[0]=='1';
  return cudaMalloc(&control,sizeof(State))==cudaSuccess;
 }
};
// Congruence equilibration of a cached LU. Only the preconditioner
// uses the changing diagonal; the true residual always uses the full CSR.
__global__ void diagonal(int n,const int* row,const int* col,const float* A,float* old,float* scale,bool store){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n)return;
 int lo=row[i],hi=row[i+1];
 while(lo<hi){int mid=(lo+hi)/2;if(col[mid]<i)lo=mid+1;else hi=mid;}
 float d=lo<row[i+1] && col[lo]==i?fabsf(A[lo]):0.f;
 if(store){old[i]=d;return;}
 scale[i]=d>1.e-12f && old[i]>1.e-12f?fminf(64.f,fmaxf(1.f/64.f,sqrtf(old[i]/d))):1.f;
}
__global__ void scale_rhs(int n,const float* s,float* rhs,float* saved){
 int i=blockIdx.x*128+threadIdx.x;if(i<n){float r=rhs[i];saved[i]=r;rhs[i]=s[i]*r;}
}
__global__ void restore_rhs(int n,const float* s,float* x,float* rhs,const float* saved){
 int i=blockIdx.x*128+threadIdx.x;if(i<n){rhs[i]=saved[i];x[i]*=s[i];}
}
__device__ inline float sum(float value,float* shared){
 int t=threadIdx.x;shared[t]=value;__syncthreads();
 for(int stride=blockDim.x/2;stride;stride/=2){if(t<stride)shared[t]+=shared[t+stride];__syncthreads();}
 float result=shared[0];__syncthreads();return result;
}
__global__ void initialize(int n,const float* b,float* x,State* state,const double* device_eta,float host_eta){
 __shared__ float shared[128];float sq=0.f;
 for(int i=threadIdx.x;i<n;i+=blockDim.x){x[i]=0.f;sq=fmaf(b[i],b[i],sq);}
 sq=sum(sq,shared);
 if(!threadIdx.x){float e=device_eta?float(*device_eta):host_eta;*state={sq>0.f && isfinite(sq),0,!isfinite(sq),sq,e*e,0.f,0.f};}
}
__global__ void image(int n,const int* ip,const int* col,const float* A,const float* z,float* az){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float v=0.f;for(int j=ip[i];j<ip[i+1];++j)v=fmaf(A[j],z[col[j]],v);az[i]=v;
}
// Two passes of classical Gram-Schmidt retain image-space orthogonality.
// Every long vector pass is distributed across the device. Only tiny
// reductions over per-block products are serialized by stream dependencies.
enum Products {Basis,Step,Residual};
template<Products kind>
__global__ void products(int n,const float* az,const float* rhs,const float* W,const State* state,float* partial){
 int j=blockIdx.y;
 if(kind==Basis && j>=state->iteration)return;
 float v=0.f;
 for(int i=blockIdx.x*128+threadIdx.x;i<n;i+=128*gridDim.x){
  float a=kind==Residual?rhs[i]:az[i];
  float b=kind==Basis?W[j*n+i]:kind==Residual || !j?rhs[i]:az[i];
  v=fmaf(a,b,v);
 }
 __shared__ float shared[128];v=sum(v,shared);
 if(!threadIdx.x)partial[j*gridDim.x+blockIdx.x]=v;
}
__global__ void reduce_products(int tiles,const float* partial,float* dots){
 int j=blockIdx.x,t=threadIdx.x;
 __shared__ float shared[128];float v=sum(t<tiles?partial[j*tiles+t]:0.f,shared);
 if(!t)dots[j]=v;
}
// Each warp folds one coefficient in the same binary-tree order as sum().
__global__ void reduce_subtract(int n,int tiles,const float* partial,float* z,float* az,const float* Z,const float* W,const State* state){
 __shared__ float dots[cap];
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 for(int j=warp;j<state->iteration;j+=4){
  const float* row=partial+j*tiles;
  float val=lane<tiles?row[lane]:0.f;
  if(lane+64<tiles)val+=row[lane+64];
  float high=lane+32<tiles?row[lane+32]:0.f;
  if(lane+96<tiles)high+=row[lane+96];
  val+=high;
  for(int d=16;d;d/=2)val+=__shfl_down_sync(0xffffffff,val,d);
  if(!lane)dots[j]=val;
 }
 __syncthreads();
 int i=blockIdx.x*128+threadIdx.x;if(i>=n)return;
 float u=z[i],v=az[i];
 for(int j=0;j<state->iteration;++j){u=fmaf(-dots[j],Z[j*n+i],u);v=fmaf(-dots[j],W[j*n+i],v);}
 z[i]=u;az[i]=v;
}
__global__ void step_coefficients(int tiles,const float* partial,State* state){
 int t=threadIdx.x;__shared__ float shared[128];
 float dot=sum(t<tiles?partial[t]:0.f,shared);
 float norm=sum(t<tiles?partial[tiles+t]:0.f,shared);
 if(t)return;
 if(!(norm>1.e-30f) || !isfinite(norm) || !isfinite(dot)){state->live=0;state->refactor=1;return;}
 state->alpha=dot/norm;state->inverse=rsqrtf(norm);
}
__global__ void apply_direction(int n,float* r,const float* z,const float* az,float* x,float* Z,float* W,const State* state){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n || !state->live)return;
 int k=state->iteration*n+i;
 x[i]=fmaf(state->alpha,z[i],x[i]);r[i]=fmaf(-state->alpha,az[i],r[i]);
 Z[k]=z[i]*state->inverse;W[k]=az[i]*state->inverse;
}
__global__ void finish_direction(int tiles,const float* partial,State* state,bool early_refactor,int limit){
 __shared__ float shared[128];int t=threadIdx.x;
 float rr=sum(t<tiles?partial[t]:0.f,shared);
 if(t || !state->live)return;
 ++state->iteration;bool ok=isfinite(rr) && rr<=state->eta2*state->rhs2;
 // If half of the Krylov budget has removed less than half of the
 // residual norm, use the fresh numeric factor and its true-defect check.
 bool stale=early_refactor && state->iteration>=3 && rr>.25f*state->rhs2;
 state->live=!ok && !stale && isfinite(rr) && state->iteration<limit;state->refactor=!ok && !state->live;
}
inline void orthogonalize(int n,float* r,float* z,Work& k,cudaStream_t stream){
 int blocks=(n+127)/128;
 for(int pass=0;pass<2;++pass){
  products<Basis><<<dim3(k.tiles,cap),128,0,stream>>>(n,k.az,r,k.basis_w,k.control,k.partials);
  reduce_subtract<<<blocks,128,0,stream>>>(n,k.tiles,k.partials,z,k.az,k.basis_z,k.basis_w,k.control);
 }
 products<Step><<<dim3(k.tiles,2),128,0,stream>>>(n,k.az,r,k.basis_w,k.control,k.partials);
 step_coefficients<<<1,128,0,stream>>>(k.tiles,k.partials,k.control);
 apply_direction<<<blocks,128,0,stream>>>(n,r,z,k.az,k.x,k.basis_z,k.basis_w,k.control);
 products<Residual><<<k.tiles,128,0,stream>>>(n,k.az,r,k.basis_w,k.control,k.partials);
 finish_direction<<<1,128,0,stream>>>(k.tiles,k.partials,k.control,k.early_refactor,k.iteration_limit);
}
}
