#include <cuda_runtime.h>
template<int stride> __device__ void coarse(int n,const int*slot,const float*K,float*lu,int*perm,int*bad,float*a){
 const int t=threadIdx.x,l=t&31;__shared__ int pivot,order[156];__shared__ float ip;
 if(t<n)order[t]=t;
 for(int q=t;q<n*stride;q+=blockDim.x){int i=q/stride,j=q%stride;if(j<n){int k=slot[(i/3)*(n/3)+j/3];a[q]=k<0?0:K[9*k+3*(i%3)+j%3];}}__syncthreads();
 for(int k=0;k<n;k++){
  if(t<32){float v=-1;int p=k;for(int i=k+l;i<n;i+=32){float x=fabsf(a[i*stride+k]);if(x>v){p=i;v=x;}}
   for(int h=16;h;h/=2){float w=__shfl_down_sync(0xffffffff,v,h);int i=__shfl_down_sync(0xffffffff,p,h);if(w>v){v=w;p=i;}}
   if(!l){pivot=p;if(!(v>1e-15f)||!isfinite(v)){*bad=1;ip=0;}else ip=1/a[p*stride+k];int j=order[k];order[k]=order[p];order[p]=j;}}
  __syncthreads();if(*bad)return;
  if(t<n && pivot!=k){float x=a[k*stride+t];a[k*stride+t]=a[pivot*stride+t];a[pivot*stride+t]=x;}
  __syncthreads();
  if(t<n && t>k)a[t*stride+k]*=ip;
  __syncthreads();
  // One warp walks consecutive columns of a row.
  for(int i=k+1+(t>>5);i<n;i+=blockDim.x/32){float w=a[i*stride+k];for(int j=k+1+l;j<n;j+=32)a[i*stride+j]=fmaf(-w,a[k*stride+j],a[i*stride+j]);}
  __syncthreads();
 }
 if(t<n)perm[t]=order[t];
 for(int q=t;q<n*stride;q+=blockDim.x){int i=q/stride,j=q%stride;if(j<n)lu[j*n+i]=a[q];}
}
extern "C" __global__ void tactile_g1_mg_fast_coarse_lu(int n,const int*slots,const float*K,float*lu,int*perm,int*bad){
 extern __shared__ float a[];if(n>150){if(!threadIdx.x)*bad=1;return;}
 if(n<=128)coarse<128>(n,slots,K,lu,perm,bad,a);else coarse<160>(n,slots,K,lu,perm,bad,a);
}
extern "C" __global__ void tactile_g1_mg_fast_coarse_solve(int n,const float*a,const int*perm,const float*b,float*x,const int*bad){
 int l=threadIdx.x;float y[5]={};if(*bad || n>150)return;
 for(int j=0;j<5;j++){int i=32*j+l;if(i<n)y[j]=b[perm[i]];}
 for(int k=0;k<n;k++){float v=__shfl_sync(0xffffffff,y[k>>5],k&31);
  #pragma unroll
  for(int j=0;j<5;j++){int i=32*j+l;if(i>k && i<n)y[j]=fmaf(-v,a[k*n+i],y[j]);}}
 for(int k=n-1;k>=0;k--){if(l==(k&31))y[k>>5]/=a[k*n+k];float v=__shfl_sync(0xffffffff,y[k>>5],k&31);
  #pragma unroll
  for(int j=0;j<5;j++){int i=32*j+l;if(i<k)y[j]=fmaf(-v,a[k*n+i],y[j]);}}
 for(int j=0;j<5;j++){int i=32*j+l;if(i<n)x[i]=y[j];}
}
extern "C" __global__ void tactile_g1_mg_fast_column_inverse(int n,int d,const int*slot,const float*K,float*out,int*bad){
 int block=blockIdx.x*4+(threadIdx.x>>5),l=threadIdx.x&31;if(block>=n)return;
 if(d>18){if(!l)atomicExch(bad,1);return;}float a[18]={},b[18]={};
 for(int j=0;j<d;j++){int k=l<d?slot[(block*(d/3)+l/3)*(d/3)+j/3]:-1;a[j]=k<0?0:K[k*9+(l%3)*3+j%3];b[j]=l==j;}
 for(int k=0;k<d;k++){int piv=l;float size=l>=k&&l<d?fabsf(a[k]):-1;
  for(int s=16;s;s>>=1){float z=__shfl_down_sync(0xffffffff,size,s);int i=__shfl_down_sync(0xffffffff,piv,s);if(z>size){size=z;piv=i;}}
  piv=__shfl_sync(0xffffffff,piv,0);float v=__shfl_sync(0xffffffff,a[k],piv);
  if(!(fabsf(v)>1e-15f)||!isfinite(v)){if(!l)atomicExch(bad,1);return;}
  int from=l==k?piv:(l==piv?k:l);float f=__shfl_sync(0xffffffff,a[k],from);float z=1.f/v;
  for(int j=0;j<d;j++){float aa=__shfl_sync(0xffffffff,a[j],from),bb=__shfl_sync(0xffffffff,b[j],from);
   float ra=__shfl_sync(0xffffffff,aa,k)*z,rb=__shfl_sync(0xffffffff,bb,k)*z;a[j]=l==k?ra:fmaf(-f,ra,aa);b[j]=l==k?rb:fmaf(-f,rb,bb);}
 }
 if(l<d)for(int j=0;j<d;j++)out[(block*d+l)*d+j]=b[j];
}
extern "C" __global__ void tactile_g1_mg_fast_contract9(int n,const int*ip,const int*ix,const float*w,const float*x,float*y){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float a[9]={};
 for(int j=ip[i];j<ip[i+1];j++){float v=w[j];const float*t=x+9*ix[j];for(int k=0;k<9;k++)a[k]=fmaf(v,t[k],a[k]);}
 for(int k=0;k<9;k++)y[9*i+k]=a[k];
}
// Stage the pivoted factors in shared memory once to avoid device-memory latency per pivot.
extern "C" __global__ void tactile_g1_mg_fast_fast_back(int n,const float*L,const int*perm,const float*b,float*x,const int*bad){
 extern __shared__ float a[];__shared__ float y[150];int t=threadIdx.x;if(n>150||*bad)return;
 for(int j=t;j<n*n;j+=blockDim.x)a[j]=L[j];if(t<n)y[t]=b[perm[t]];__syncthreads();
 for(int k=0;k<n;k++){float v=y[k];if(t>k&&t<n)y[t]=fmaf(-v,a[k*n+t],y[t]);__syncthreads();}
 for(int k=n-1;k>=0;k--){float v=y[k]/a[k*n+k];if(t<k)y[t]=fmaf(-v,a[k*n+t],y[t]);if(t==k)x[k]=v;__syncthreads();}
}
