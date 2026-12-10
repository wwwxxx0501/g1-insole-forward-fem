#include <cuda_runtime.h>
// One block per column or coarse matrix. Pivot selection and failure state are shared.
extern "C" __global__ void tactile_g1_mg_block_lu(int d,int nb,const int*slots,const float*K,float*LU,int*piv,int*bad){
 extern __shared__ float a[]; __shared__ int pivot,invalid;int c=blockIdx.x,t=threadIdx.x,off=c*d*d;
 if(d>128){if(!t)atomicExch(bad,1);return;}
 for(int i=t;i<d*d;i+=blockDim.x){int row=i/d,col=i%d,z=slots[(c*(d/3)+row/3)*(d/3)+col/3];a[i]=z>=0?K[9*z+3*(row%3)+col%3]:0;}
 if(!t)invalid=0;__syncthreads();
 for(int k=0;k<d;k++){
  if(!t){pivot=k;for(int j=k+1;j<d;j++)if(fabsf(a[j*d+k])>fabsf(a[pivot*d+k]))pivot=j;
    if(!isfinite(a[pivot*d+k])||fabsf(a[pivot*d+k])<1.e-15f){invalid=1;atomicExch(bad,1);}piv[c*d+k]=pivot;}
  __syncthreads();if(invalid)return;
  if(t<d && pivot!=k){float v=a[k*d+t];a[k*d+t]=a[pivot*d+t];a[pivot*d+t]=v;}__syncthreads();
  if(k+t+1<d)a[(k+t+1)*d+k]/=a[k*d+k];__syncthreads();
  int n=d-k-1;for(int i=t;i<n*n;i+=blockDim.x){int r=k+1+i/n,j=k+1+i%n;a[r*d+j]=fmaf(-a[r*d+k],a[k*d+j],a[r*d+j]);}__syncthreads();
 }
 for(int i=t;i<d*d;i+=blockDim.x)LU[off+i]=a[i];
}
extern "C" __global__ void tactile_g1_mg_apply_lu(int d,const int*ids,const float*A,const int*piv,const float*b,float*x,const int*bad){
 int c=blockIdx.x,t=threadIdx.x;__shared__ float z[128],v;if(d>128)return;
 if(t<d)z[t]=b[ids[c*d+t]];__syncthreads();
 if(*bad){if(t<d)x[ids[c*d+t]]=0;return;}
 if(!t)for(int k=0;k<d;k++){int p=piv[c*d+k];float w=z[k];z[k]=z[p];z[p]=w;}__syncthreads();
 for(int k=0;k<d;k++){if(!t)v=z[k];__syncthreads();if(t>k&&t<d)z[t]-=A[c*d*d+t*d+k]*v;__syncthreads();}
 for(int k=d-1;k>=0;k--){if(!t){z[k]/=A[c*d*d+k*d+k];v=z[k];}__syncthreads();if(t<k)z[t]-=A[c*d*d+t*d+k]*v;__syncthreads();}
 if(t<d)x[ids[c*d+t]]=z[t];
}
extern "C" __global__ void tactile_g1_mg_bmv(int n,const int*p,const int*c,const float*a,const float*x,float*y){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*n)return;int r=i/3,k=i%3;float s=0;for(int j=p[r];j<p[r+1];j++)for(int l=0;l<3;l++)s=fmaf(a[9*j+3*k+l],x[3*c[j]+l],s);y[i]=s;
}
extern "C" __global__ void tactile_g1_mg_transfer3(int n,const int*ptr,const int*idx,const float* w,const float*x,float*y){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float a=0,b=0,c=0;
 for(int k=ptr[i];k<ptr[i+1];k++){int j=3*idx[k];a=fmaf(w[k],x[j],a);b=fmaf(w[k],x[j+1],b);c=fmaf(w[k],x[j+2],c);}
 y[3*i]=a;y[3*i+1]=b;y[3*i+2]=c;
}
// Each lane solves a different column of the local inverse; cache it for the V-cycles.
extern "C" __global__ void tactile_g1_mg_colinverse(int d,const float*lu,const int*piv,float*inv,const int*bad){
 int c=blockIdx.x,j=threadIdx.x;if(j>=d||*bad)return;float x[96];if(d>96)return;
 for(int i=0;i<d;i++)x[i]=(i==j);
 for(int i=0;i<d;i++){int k=piv[c*d+i];float tmp=x[k];x[k]=x[i];x[i]=tmp;}
 const float*a=lu+c*d*d;
 for(int i=0;i<d;i++){float v=x[i];for(int k=0;k<i;k++)v=fmaf(-a[i*d+k],x[k],v);x[i]=v;}
 for(int i=d-1;i>=0;i--){float v=x[i];for(int k=i+1;k<d;k++)v=fmaf(-a[i*d+k],x[k],v);x[i]=v/a[i*d+i];}
 for(int i=0;i<d;i++)inv[(c*d+i)*d+j]=x[i];
}
extern "C" __global__ void tactile_g1_mg_colmv(int n,int d,const int*ids,const float*inv,const float*b,float*x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;int c=i/d;float sum=0;
 for(int k=0;k<d;k++)sum=fmaf(inv[i*d+k],b[ids[c*d+k]],sum);
 x[ids[i]]=sum;
}
extern "C" __global__ void tactile_g1_mg_warp_bmv(int n,const int*ip,const int*c,const float*K,const float*x,float*y){
 int t=threadIdx.x&7, row=(blockIdx.x*blockDim.x+threadIdx.x)/8;
 const unsigned mask=0xffu<<(threadIdx.x&24);
 if(row>=n)return;
 float a=0,b=0,d=0;
 for(int k=ip[row]+t;k<ip[row+1];k+=8){int j=3*c[k];float u=x[j],v=x[j+1],w=x[j+2];const float*p=K+9*k;
 a=fmaf(p[0],u,fmaf(p[1],v,fmaf(p[2],w,a)));b=fmaf(p[3],u,fmaf(p[4],v,fmaf(p[5],w,b)));d=fmaf(p[6],u,fmaf(p[7],v,fmaf(p[8],w,d)));}
 for(int k=4;k;k>>=1){a+=__shfl_down_sync(mask,a,k,8);b+=__shfl_down_sync(mask,b,k,8);d+=__shfl_down_sync(mask,d,k,8);}
 if(!t){y[3*row]=a;y[3*row+1]=b;y[3*row+2]=d;}
}

#include <cuda_fp16.h>
// Per-row scaling keeps an unusually large column inverse representable in half.
extern "C" __global__ void tactile_g1_mg_pack_colinv(int n,int d,const float* inv,__half* packed,float* scale){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float maximum=0.f;
 for(int j=0;j<d;++j)maximum=fmaxf(maximum,fabsf(inv[i*d+j]));
 scale[i]=maximum;
 for(int j=0;j<d;++j)packed[i*d+j]=__float2half_rn(maximum>0.f?inv[i*d+j]/maximum:0.f);
}
extern "C" __global__ void tactile_g1_mg_half_colmv(int n,int d,const int* ids,const __half* packed,const float* scale,const float* b,float* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int base=(i/d)*d;float sum=0.f;
 for(int j=0;j<d;++j)sum=fmaf(__half2float(packed[i*d+j]),b[ids[base+j]],sum);
 out[ids[i]]=sum*scale[i];
}

// Residual and transfer updates fuse directly into the V-cycle operator.
extern "C" __global__ void tactile_g1_mg_res_spmv(int n,const int* ip,const int* col,const float* K,const float* x,const float* rhs,float* y){
 int lane=threadIdx.x&7,row=(blockIdx.x*blockDim.x+threadIdx.x)/8;if(row>=n)return;
 unsigned mask=0xffu<<(threadIdx.x&24);float f[3]={};
 for(int k=ip[row]+lane;k<ip[row+1];k+=8){
  const float* u=x+3*col[k];const float* a=K+9*k;
  for(int j=0;j<3;++j)f[j]=fmaf(a[3*j],u[0],fmaf(a[3*j+1],u[1],fmaf(a[3*j+2],u[2],f[j])));
 }
 for(int j=0;j<3;++j){
  for(int k=4;k;k/=2)f[j]+=__shfl_down_sync(mask,f[j],k,8);
  if(!lane)y[3*row+j]=rhs[3*row+j]-f[j];
 }
}
extern "C" __global__ void tactile_g1_mg_prolong_add(int n,const int* ptr,const int* cols,const float* w,const float* coarse,float* x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float sum[3]={};for(int k=ptr[i];k<ptr[i+1];++k)
  for(int j=0;j<3;++j)sum[j]=fmaf(w[k],coarse[3*cols[k]+j],sum[j]);
 for(int j=0;j<3;++j)x[3*i+j]+=sum[j];
}
extern "C" __global__ void tactile_g1_mg_smooth_update(int columns,int d,const int* ids,const float* inv,const float* rhs,float* x,int add){
 int c=blockIdx.x,l=threadIdx.x;extern __shared__ float col_rhs[];
 for(int j=l;j<d;j+=blockDim.x)col_rhs[j]=rhs[ids[c*d+j]];__syncthreads();
 if(l<d){int row=c*d+l;float v=0.f;for(int j=0;j<d;++j)v=fmaf(inv[row*d+j],col_rhs[j],v);
 int dst=ids[row];x[dst]=(add?x[dst]:0.f)+.5f*v;}
}
extern "C" __global__ void tactile_g1_mg_pack_pair(int n,int d,const float* inv,__half2* packed,float* scale){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;int pitch=(d+1)/2;float mx=0.f;
 for(int k=0;k<d;++k)mx=fmaxf(mx,fabsf(inv[row*d+k]));scale[row]=mx;float invmx=mx>0.f?1.f/mx:0.f;
 for(int k=0;k<pitch;++k)packed[row*pitch+k]=__floats2half2_rn(inv[row*d+2*k]*invmx,2*k+1<d?inv[row*d+2*k+1]*invmx:0.f);
}
extern "C" __global__ void tactile_g1_mg_smooth_pair(int columns,int d,const int* ids,const __half2* packed,const float* scale,const float* rhs,float* x,int add){
 int c=blockIdx.x,l=threadIdx.x,pitch=(d+1)/2;extern __shared__ float col_rhs[];
 for(int j=l;j<2*pitch;j+=blockDim.x)col_rhs[j]=j<d?rhs[ids[c*d+j]]:0.f;__syncthreads();
 if(l<d){int row=c*d+l;float v=0.f;
 for(int k=0;k<pitch;++k){auto h=__half22float2(packed[row*pitch+k]);v=fmaf(h.x,col_rhs[2*k],v);v=fmaf(h.y,col_rhs[2*k+1],v);}
 int dst=ids[row];x[dst]=(add?x[dst]:0.f)+.5f*scale[row]*v;}
}

extern "C" __global__ void tactile_g1_mg_bicg_start(int n,const float* b,float* x,float* r,float* shadow,float* p,float* v){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){r[i]=shadow[i]=b[i];x[i]=p[i]=v[i]=0.f;}
}
extern "C" __global__ void tactile_g1_mg_bicg_scalar0(const float* norm,float* rho,float* alpha,float* omega,int* it,int* live){
 *rho=*alpha=*omega=1.f;*it=0;*live=*norm>0.f && isfinite(*norm);
}
extern "C" __global__ void tactile_g1_mg_bicg_step1(int n,const float* rho,const float* old,const float* alpha,const float* omega,const float* r,const float* v,float* p){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float z=*rho,prev=*old,om=*omega;bool ok=isfinite(z)&&fabsf(z)>1.e-30f&&fabsf(prev)>1.e-30f&&fabsf(om)>1.e-30f;
 float beta=ok?(z/prev)*(*alpha/om):0.f;p[i]=fmaf(beta,fmaf(-om,v[i],p[i]),r[i]);
}
extern "C" __global__ void tactile_g1_mg_bicg_scalar1(const float* rho,const float* old,const float* dot,const float* omega,float* alpha,int* valid){
 *valid=isfinite(*rho)&&fabsf(*rho)>1.e-30f&&fabsf(*old)>1.e-30f&&fabsf(*omega)>1.e-30f&&isfinite(*dot)&&fabsf(*dot)>1.e-30f;
 *alpha=*valid?*rho/ *dot:0.f;
}
extern "C" __global__ void tactile_g1_mg_bicg_step2(int n,const float* r,const float* v,const float* z,const float* alpha,float* s,float* x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){s[i]=fmaf(-*alpha,v[i],r[i]);x[i]=fmaf(*alpha,z[i],x[i]);}
}
extern "C" __global__ void tactile_g1_mg_bicg_products(int n,const float* t,const float* s,float* out){
 __shared__ float sums[3][128];int l=threadIdx.x;float a=0.f,b=0.f,c=0.f;
 for(int i=blockIdx.x*128+l;i<n;i+=128*gridDim.x){a=fmaf(t[i],t[i],a);b=fmaf(t[i],s[i],b);c=fmaf(s[i],s[i],c);}
 sums[0][l]=a;sums[1][l]=b;sums[2][l]=c;__syncthreads();
 for(int k=64;k;k/=2){if(l<k)for(int j=0;j<3;++j)sums[j][l]+=sums[j][l+k];__syncthreads();}
 if(!l)for(int j=0;j<3;++j)out[3*blockIdx.x+j]=sums[j][0];
}
extern "C" __global__ void tactile_g1_mg_bicg_scalar2(int blocks,const float* partial,const float* tol,const float* norm,int* valid,float* omega){
 float tt=0.f,ts=0.f,ss=0.f;
 for(int j=threadIdx.x;j<blocks;j+=32){tt+=partial[3*j];ts+=partial[3*j+1];ss+=partial[3*j+2];}
 for(int k=16;k;k/=2){tt+=__shfl_down_sync(~0u,tt,k);ts+=__shfl_down_sync(~0u,ts,k);ss+=__shfl_down_sync(~0u,ss,k);}
 if(!threadIdx.x){bool early=sqrtf(ss)<=*tol**norm;*valid&=early||(tt>1.e-30f&&isfinite(tt));*omega=*valid&&!early?ts/tt:0.f;}
}
extern "C" __global__ void tactile_g1_mg_bicg_update(int n,const float* s,const float* t,const float* q,const float* omega,float* r,float* x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){r[i]=fmaf(-*omega,t[i],s[i]);x[i]=fmaf(*omega,q[i],x[i]);}
}
extern "C" __global__ void tactile_g1_mg_bicg_stop(const float* current,float* old,const float* rr,const float* tol,const float* norm,const int* valid,int cap,int* it,int* live){
 *old=*current;++*it;*live=*valid && isfinite(*rr) && *rr>*tol**norm && *it<cap;
}

// Flexible restarted GCR shares the four-level preconditioner with BiCGSTAB.
// Orthogonalizing both the image and search direction preserves A*z=w.
// The outer solver independently recomputes the unpreconditioned defect.
extern "C" __global__ void tactile_g1_mg_gcr_products(int n,const float* w,const float* r,
 const float* images,const int* count,int phase,float* sums,int restart){
 int j=blockIdx.x%restart,tile=blockIdx.x/restart,t=threadIdx.x;
 int active=*count%restart;
 if((phase==0 && j>=active)||(phase==1 && j>=2)||(phase==2 && j))return;
 float v=0.f;
 for(int i=tile*128+t;i<n;i+=128*128){
  float a=phase==2?r[i]:w[i];
  float b=phase==0?images[j*n+i]:phase==2 || !j?r[i]:w[i];v=fmaf(a,b,v);
 }
 for(int k=16;k;k/=2)v+=__shfl_down_sync(0xffffffff,v,k);
 __shared__ float warps[4];if(!(t%32))warps[t/32]=v;__syncthreads();
 if(!t)sums[128*j+tile]=(warps[0]+warps[1])+(warps[2]+warps[3]);
}
// Small FR3 vectors do not need 128 tiles per dot product. A complete
// dot fits in one CTA; keep both orthogonalization passes and the exact
// nonsymmetric outer defect check.

extern "C" __global__ void tactile_g1_mg_gcr_reduce(const float* p,float* dot){
 int i=blockIdx.x,t=threadIdx.x;__shared__ float warps[4];float a=p[128*i+t];
 for(int k=16;k;k/=2)a+=__shfl_down_sync(0xffffffff,a,k);
 if(!(t%32))warps[t/32]=a;__syncthreads();if(!t)dot[i]=(warps[0]+warps[1])+(warps[2]+warps[3]);
}
extern "C" __global__ void tactile_g1_mg_gcr_project(int n,float* z,float* w,const float* dirs,const float* images,const float* dot,const int* cnt,int restart){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n)return;
 float d=z[i],a=w[i];for(int j=0;j<*cnt%restart;++j){d=fmaf(-dot[j],dirs[j*n+i],d);a=fmaf(-dot[j],images[j*n+i],a);}z[i]=d;w[i]=a;
}
extern "C" __global__ void tactile_g1_mg_gcr_coeff(const float* dot,float* coeff,int* valid){
 float ww=dot[1];*valid=ww>1.e-30f && isfinite(ww) && isfinite(dot[0]);
 coeff[0]=*valid?dot[0]/ww:0.f;coeff[1]=*valid?rsqrtf(ww):0.f;
}
extern "C" __global__ void tactile_g1_mg_gcr_step(int n,float* x,float* r,const float* z,const float* w,
 const float* coeff,const int* count,float* dirs,float* images,int restart){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n)return;
 int j=(*count%restart)*n+i;x[i]=fmaf(coeff[0],z[i],x[i]);r[i]=fmaf(-coeff[0],w[i],r[i]);dirs[j]=coeff[1]*z[i];images[j]=coeff[1]*w[i];
}
extern "C" __global__ void tactile_g1_mg_gcr_check(const float* dot,const float* tol,const float* norm,const int* valid,int cap,int* it,int* live){
 ++*it;const float rr=dot[0],goal=*tol**norm;
 *live=*valid && isfinite(rr) && rr>goal*goal && *it<cap;
}

// The first BiCGStab half-step already updates x. A converged s needs
// neither a second preconditioner application nor the omega minimization.
extern "C" __global__ void tactile_g1_mg_bicg_half_gate(const float* snorm,const float* eta,const float* norm,int* valid,int* it,int* live,int* second){
 float v=*snorm;
 *second=*valid && isfinite(v) && v>*eta * *norm;
 if(!*second){++*it;*live=0;}
}

#include <cooperative_groups.h>
namespace resident_cycle {
using Word=unsigned long long;
constexpr int width=19;
template<class T> __device__ T* ptr(const Word* header,int index){return reinterpret_cast<T*>(header[index]);}

__device__ inline void apply_column(const Word* h,const float* rhs,float* x,bool add,
                                   int start,int stride){
 const int d=h[1],n=h[0],pitch=(d+1)/2;
 auto ids=ptr<int>(h,2); auto weights=ptr<__half2>(h,3);auto scale=ptr<float>(h,4);
 for(int i=start;i<n;i+=stride){
  int base=(i/d)*d;float sum=0.f;
  for(int j=0;j<pitch;++j){
   float2 v=__half22float2(weights[i*pitch+j]);
   sum=fmaf(v.x,rhs[ids[base+2*j]],sum);
   if(2*j+1<d)sum=fmaf(v.y,rhs[ids[base+2*j+1]],sum);
  }
  int dst=ids[i];x[dst]=(add?x[dst]:0.f)+.5f*scale[i]*sum;
 }
}
__device__ inline void residual(const Word* h,const float* rhs,const float* x,float* y,
                                 int start,int stride){
 auto ip=ptr<int>(h,5),col=ptr<int>(h,6);auto K=ptr<float>(h,7);
 // Eight threads per 3x3 block row, matching the standalone BSR kernel.
 unsigned mask=0xffu<<(threadIdx.x&24);int lane=start&7;
 for(int row=start/8;row<int(h[0])/3;row+=stride/8){
  float v[3]={};
  for(int j=ip[row]+lane;j<ip[row+1];j+=8){
   const float* a=K+9*j;const float* u=x+3*col[j];
   for(int k=0;k<3;++k)v[k]=fmaf(a[3*k],u[0],fmaf(a[3*k+1],u[1],fmaf(a[3*k+2],u[2],v[k])));
  }
  for(int k=0;k<3;++k){
   for(int s=4;s;s/=2)v[k]+=__shfl_down_sync(mask,v[k],s,8);
   if(!lane)y[3*row+k]=rhs[3*row+k]-v[k];
  }
 }
}
__device__ inline void transfer(const Word* h,int first,int n,const float* x,float* y,
                                 bool add,int start,int stride){
 auto ip=ptr<int>(h,first),col=ptr<int>(h,first+1);auto w=ptr<float>(h,first+2);
 for(int i=start;i<n;i+=stride){
  float sum=0.f;for(int k=ip[i/3];k<ip[i/3+1];++k)sum=fmaf(w[k],x[3*col[k]+i%3],sum);
  y[i]=add?y[i]+sum:sum;
 }
}
}
__device__ __forceinline__ void apply_resident_cycle(const unsigned long long* table,int levels,
 const float* rhs,float* result,const int* bad){
 using namespace resident_cycle;
 auto grid=cooperative_groups::this_grid();
 const int start=blockIdx.x*blockDim.x+threadIdx.x,stride=blockDim.x*gridDim.x;
 if(*bad){for(int i=start;i<int(table[0]);i+=stride)result[i]=0.f;return;}
 for(int l=0;l<levels-1;++l){
  auto h=table+l*width,next=h+width;const float* b=l?ptr<float>(h,14):rhs;
  float* x=l?ptr<float>(h,15):result;auto tmp=ptr<float>(h,16);
  apply_column(h,b,x,false,start,stride);grid.sync();
  residual(h,b,x,tmp,start,stride);grid.sync();
  transfer(h,11,next[0],tmp,ptr<float>(next,14),false,start,stride);grid.sync();
 }
 const auto bottom=table+(levels-1)*width;
 if(blockIdx.x==0){
  __shared__ float work[160];int i=threadIdx.x,n=bottom[0];auto lu=ptr<float>(bottom,17);
  auto perm=ptr<int>(bottom,18);auto b=ptr<float>(bottom,14);auto x=ptr<float>(bottom,15);
  if(i<n)work[i]=b[perm[i]];__syncthreads();
  for(int k=0;k<n;k++){float v=work[k];if(i<n && i>k)work[i]=fmaf(-v,lu[k*n+i],work[i]);__syncthreads();}
  for(int k=n-1;k>=0;k--){float v=work[k]/lu[k*n+k];if(i<k)work[i]=fmaf(-v,lu[k*n+i],work[i]);if(i==k)x[k]=v;__syncthreads();}
 }
 grid.sync();
 for(int l=levels-2;l>=0;--l){
  auto h=table+l*width,next=h+width;const float* b=l?ptr<float>(h,14):rhs;
  float* x=l?ptr<float>(h,15):result;auto tmp=ptr<float>(h,16);
  transfer(h,8,h[0],ptr<float>(next,15),x,true,start,stride);grid.sync();
  residual(h,b,x,tmp,start,stride);grid.sync();
  apply_column(h,tmp,x,true,start,stride);grid.sync();
 }
}

extern "C" __global__ void tactile_g1_mg_resident_cycle(const unsigned long long* table,int levels,
 const float* rhs,float* result,const int* bad){
 apply_resident_cycle(table,levels,rhs,result,bad);
}
namespace resident_cycle {
// A whole-grid dot, or one panel of simultaneous dots for CGS2. No atomics.
__device__ void dots(int n,const float* v,const float* bank,int count,float* partial,float* total){
 auto grid=cooperative_groups::this_grid();
 int t=threadIdx.x,idx=blockIdx.x*blockDim.x+t,stride=blockDim.x*gridDim.x;
 __shared__ float warp_sums[8];
 for(int j=0;j<count;++j){
  float z=0;for(int i=idx;i<n;i+=stride)z=fmaf(v[i],bank[j*n+i],z);
  for(int k=16;k;k/=2)z+=__shfl_down_sync(0xffffffffu,z,k);
  if(!(t&31))warp_sums[t/32]=z;__syncthreads();
  if(t<32){z=t<8?warp_sums[t]:0.f;for(int k=16;k;k/=2)z+=__shfl_down_sync(0xffffffffu,z,k);if(!t)partial[j*gridDim.x+blockIdx.x]=z;}
  __syncthreads();
 }
 grid.sync();
 if(blockIdx.x<count){
  float z=t<gridDim.x?partial[blockIdx.x*gridDim.x+t]:0.f;
  for(int k=16;k;k/=2)z+=__shfl_down_sync(0xffffffffu,z,k);
  if(!(t&31))warp_sums[t/32]=z;__syncthreads();
  if(t<32){z=t<8?warp_sums[t]:0.f;for(int k=16;k;k/=2)z+=__shfl_down_sync(0xffffffffu,z,k);if(!t)total[blockIdx.x]=z;}
 }
 grid.sync();
}
}
extern "C" __global__ void tactile_g1_mg_resident_gcr(const unsigned long long* table,int levels,
 int restart,int cap,const int* bad,float* x,float* r,float* z,float* w,float* Z,float* W,
 float* partial,float* dots_out,const float* norm,const float* eta,int* iterations,int* live){
 using namespace resident_cycle;
 auto grid=cooperative_groups::this_grid();int n=table[0];
 int start=grid.thread_rank(),stride=grid.size();float goal=*eta * *norm;
 const int* ip=ptr<int>(table,5);const int* col=ptr<int>(table,6);const float* A=ptr<float>(table,7);
 int count=0;
 for(;count<cap;++count){
  int used=count%restart;
  apply_resident_cycle(table,levels,r,z,bad);grid.sync();
  for(int row=start/8;row<n/3;row+=stride/8){
   int lane=start&7;float v[3]={};unsigned mask=0xffu<<(threadIdx.x&24);
   for(int k=ip[row]+lane;k<ip[row+1];k+=8){const float* a=A+9*k;const float* u=z+3*col[k];
    for(int j=0;j<3;++j)v[j]=fmaf(a[3*j],u[0],fmaf(a[3*j+1],u[1],fmaf(a[3*j+2],u[2],v[j])));}
   for(int j=0;j<3;++j){for(int k=4;k;k/=2)v[j]+=__shfl_down_sync(mask,v[j],k,8);if(!lane)w[3*row+j]=v[j];}
  }
  grid.sync();
  for(int pass=0;used && pass<2;++pass){
   dots(n,w,W,used,partial,dots_out);
   for(int i=start;i<n;i+=stride){
    float a=w[i],b=z[i];for(int j=0;j<used;++j){a=fmaf(-dots_out[j],W[j*n+i],a);b=fmaf(-dots_out[j],Z[j*n+i],b);}
    w[i]=a;z[i]=b;
   }
   grid.sync();
  }
  dots(n,w,w,1,partial,dots_out);float ww=dots_out[0];grid.sync();
  if(!(ww>1.e-30f) || !isfinite(ww))break;
  dots(n,w,r,1,partial,dots_out);float alpha=dots_out[0]/ww,inv=rsqrtf(ww);
  if(!isfinite(alpha))break;
  for(int i=start;i<n;i+=stride){x[i]=fmaf(alpha,z[i],x[i]);r[i]=fmaf(-alpha,w[i],r[i]);
   Z[used*n+i]=inv*z[i];W[used*n+i]=inv*w[i];}
  grid.sync();dots(n,r,r,1,partial,dots_out);float rr=dots_out[0];grid.sync();
  if(!isfinite(rr) || rr<=goal*goal){++count;break;}
 }
 if(!start){*iterations=count;*live=0;}
}

// The V-cycle and BSR SpMV use their ordinary high-bandwidth kernels. This
// cooperative leaf fuses only the two-pass GCR panel and residual update.
extern "C" __global__ void tactile_g1_mg_gcr_panel(int n,int restart,int cap,
 float* x,float* r,float* z,float* w,float* Z,float* W,float* partial,float* sums,
 const float* norm,const float* eta,int* it,int* live){
 using namespace resident_cycle;
 auto grid=cooperative_groups::this_grid();
 const int pos=grid.thread_rank(),stride=grid.size(),count=*it,slot=count%restart;
 for(int pass=0;slot && pass<2;++pass){
  dots(n,w,W,slot,partial,sums);
  for(int i=pos;i<n;i+=stride){
   float u=z[i],v=w[i];
   for(int j=0;j<slot;++j){u=fmaf(-sums[j],Z[j*n+i],u);v=fmaf(-sums[j],W[j*n+i],v);}
   z[i]=u;w[i]=v;
  }
  grid.sync();
 }
 dots(n,w,w,1,partial,sums);float ww=sums[0];grid.sync();
 if(!(ww>1.e-30f) || !isfinite(ww)){
  if(!pos){*it=count+1;*live=0;}return;
 }
 dots(n,w,r,1,partial,sums);float scale=sums[0]/ww,inv=rsqrtf(ww);
 for(int i=pos;i<n;i+=stride){
  x[i]=fmaf(scale,z[i],x[i]);r[i]=fmaf(-scale,w[i],r[i]);
  Z[slot*n+i]=inv*z[i];W[slot*n+i]=inv*w[i];
 }
 grid.sync();dots(n,r,r,1,partial,sums);
 if(!pos){float goal=*eta * *norm;
  *it=count+1;*live=isfinite(sums[0]) && sums[0]>goal*goal && count+1<cap;
 }
}

// Block Gauss-Seidel between colors. A color's simultaneous updates are staged
// if its graph contains an edge within that color (triangulated footprints).
extern "C" __global__ void tactile_g1_mg_color_step(int columns,int d,int nc,const int* group,
 const int* ip,const int* col,const float* K,const float* inv,const float* rhs,
 float* x,float* delta,float omega,int staged){
 const int c=group[blockIdx.x],t=threadIdx.x;
 extern __shared__ float residual[];
 if(t<d){
  int node=(t/3)*nc+c,axis=t%3;float value=rhs[3*node+axis];
  for(int p=ip[node];p<ip[node+1];++p)
   for(int k=0;k<3;++k)value=fmaf(-K[9*p+3*axis+k],x[3*col[p]+k],value);
  residual[t]=value;
 }
 __syncthreads();
 if(t<d){
  float correction=0;for(int k=0;k<d;++k)correction=fmaf(inv[(c*d+t)*d+k],residual[k],correction);
  const int out=3*((t/3)*nc+c)+t%3;
  if(staged)delta[out]=omega*correction;else x[out]+=omega*correction;
 }
}
extern "C" __global__ void tactile_g1_mg_color_add(int count,int d,int nc,const int* group,const float* delta,float* x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count*d)return;
 int t=i%d,c=group[i/d];int out=3*((t/3)*nc+c)+t%3;x[out]+=delta[out];
}
extern "C" __global__ void tactile_g1_mg_contact_scale(int n,int nc,const int* diag,const float* K,float* scale){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float s=1.f;
 if(i>=n-nc && i>=nc){
  const float *top=K+9*diag[i],*below=K+9*diag[i-nc];
  const float t=fabsf(top[8]),b=fabsf(below[8]);
  s=fminf(1.f,sqrtf(fmaxf(b,1.e-10f)/fmaxf(t,1.e-10f)));
 }
 scale[3*i]=1.f;scale[3*i+1]=1.f;scale[3*i+2]=s;
}
extern "C" __global__ void tactile_g1_mg_scaled_blocks(int nz,const int* row,const int* col,const float* K,const float* scale,float* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=9*nz)return;
 int p=i/9,k=i%9;out[i]=scale[3*row[p]+k/3]*K[i]*scale[3*col[p]+k%3];
}

// Eight lanes cooperate on each block row and share the residual for the column solve.
extern "C" __global__ void tactile_g1_mg_color_coop(int count,int d,int nc,const int* group,
 const int* ip,const int* col,const float* K,const float* inv,const float* rhs,
 float* x,float* delta,float omega,int staged){
 int c=group[blockIdx.x],t=threadIdx.x,lane=t&7;
 extern __shared__ float residual[];
 for(int z=t/8;z<d/3;z+=blockDim.x/8){
  int node=z*nc+c;float dot[3]={};
  unsigned mask=0xffu<<(t&24);
  for(int p=ip[node]+lane;p<ip[node+1];p+=8){
   const float* block=K+9*p;const float* a=x+3*col[p];
   for(int j=0;j<3;++j)dot[j]=fmaf(block[3*j],a[0],fmaf(block[3*j+1],a[1],fmaf(block[3*j+2],a[2],dot[j])));
  }
  for(int j=0;j<3;++j){
   for(int k=4;k;k/=2)dot[j]+=__shfl_down_sync(mask,dot[j],k,8);
   if(!lane)residual[3*z+j]=rhs[3*node+j]-dot[j];
  }
 }
 __syncthreads();
 if(t<d){
  float value=0.f;
  for(int j=0;j<d;++j)value=fmaf(inv[(c*d+t)*d+j],residual[j],value);
  int idx=3*((t/3)*nc+c)+t%3;
  if(staged)delta[idx]=omega*value;else x[idx]+=omega*value;
 }
}

// With a ground plane the contact tangent is a purely nodal block. At a top
// vertex material and viscosity blocks annihilate rigid translations, so the
// row sum isolates the complete (generally nonsymmetric) contact Jacobian.
extern "C" __global__ void tactile_g1_mg_contact_transform(int n,int nc,const int* ip,
 const int* col,const float* K,float* T,float blend){
 int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=nc)return;
 int row=n-nc+c,diag=-1;float sum[9]={},a[3][6]={};
 for(int p=ip[row];p<ip[row+1];++p){
  if(col[p]==row)diag=p;
  for(int i=0;i<9;++i)sum[i]+=K[9*p+i];
 }
 bool valid=diag>=0;
 if(valid)for(int i=0;i<3;++i)for(int j=0;j<3;++j){
  a[i][j]=K[9*diag+3*i+j];a[i][j+3]=a[i][j]-sum[3*i+j];
 }
 for(int k=0;k<3 && valid;++k){
  int p=k;for(int i=k+1;i<3;++i)if(fabsf(a[i][k])>fabsf(a[p][k]))p=i;
  float pivot=a[p][k];if(!isfinite(pivot)||fabsf(pivot)<1.e-10f){valid=false;break;}
  if(k!=p)for(int j=0;j<6;++j){float t=a[k][j];a[k][j]=a[p][j];a[p][j]=t;}
  for(int j=0;j<6;++j)a[k][j]/=pivot;
  for(int i=0;i<3;++i)if(i!=k){
   float factor=a[i][k];for(int j=0;j<6;++j)a[i][j]=fmaf(-factor,a[k][j],a[i][j]);
  }
 }
 for(int i=0;i<3;++i)for(int j=0;j<3;++j)valid&=isfinite(a[i][j+3]) && fabsf(a[i][j+3])<8.f;
 for(int i=0;i<3;++i)for(int j=0;j<3;++j){
  float id=float(i==j);
  T[9*c+3*i+j]=valid?fmaf(blend,a[i][j+3]-id,id):id;
 }
}
extern "C" __global__ void tactile_g1_mg_transform_blocks(int nz,int start,const int* row,
 const int* col,const float* K,const float* T,float* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=9*nz)return;
 int p=i/9,r=row[p]-start,c=col[p]-start,j=i%3,k=(i%9)/3;
 if(r<0 && c<0){out[i]=K[i];return;}
 float total=0;
 for(int x=0;x<3;++x){
  float l=r<0?float(x==k):T[9*r+3*x+k];if(l==0)continue;
  float value=0;for(int y=0;y<3;++y)value=fmaf(K[9*p+3*x+y],c<0?float(y==j):T[9*c+3*y+j],value);
  total=fmaf(l,value,total);
 }
 out[i]=total;
}
extern "C" __global__ void tactile_g1_mg_transfer_top(int n,int nc,const float* T,float* vec,int transpose){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;
 float* v=vec+3*(n-nc+i);const float* m=T+9*i;float x=v[0],y=v[1],z=v[2];
 for(int j=0;j<3;++j)v[j]=transpose?fmaf(m[j],x,fmaf(m[3+j],y,m[6+j]*z)):fmaf(m[3*j],x,fmaf(m[3*j+1],y,m[3*j+2]*z));
}
extern "C" __global__ void tactile_g1_mg_pcg_direction(int n,const float* rho,const float* prior,
 const int* iteration,const float* z,float* direction){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)direction[i]=fmaf(*iteration?*rho / *prior:0.f,direction[i],z[i]);
}
extern "C" __global__ void tactile_g1_mg_pcg_update(int n,const float* rho,const float* curvature,
 const float* direction,const float* image,float* x,float* residual){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 float a=(*rho>0.f && *curvature>0.f && isfinite(*rho) && isfinite(*curvature))?*rho / *curvature:0.f;
 x[i]=fmaf(a,direction[i],x[i]);residual[i]=fmaf(-a,image[i],residual[i]);
}

// FR3-only fused two-pass GCR panel. The complete small search/image vectors
// fit in one CTA's shared memory. No grid-wide cooperative barriers.


