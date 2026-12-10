#include <cuda_runtime.h>
// One nonsymmetric partial-pivoted LU. Prior L columns are row-swapped too.
// Warp zero handles the current column; every other column has a single writer.
extern "C" __global__ void tactile_g1_coarse_odd_coarse_odd(int n,const int*slots,const float*K,float*lu,int*perm,int*bad){
 extern __shared__ float a[];__shared__ int pivot,order[150];int t=threadIdx.x,s=n|1;
 if(n>150 || blockDim.x<n){if(!t)*bad=1;return;}
 if(t<n)order[t]=t;
 for(int q=t;q<n*n;q+=blockDim.x){int j=q/n,i=q-j*n;int k=slots[(i/3)*(n/3)+j/3];a[j*s+i]=k<0?0:K[9*k+3*(i%3)+j%3];}
 __syncthreads();
 for(int k=0;k<n;k++){
  if(t<32){
   int pi=k;float best=-1;float*col=a+k*s;
   for(int i=k+t;i<n;i+=32){float v=fabsf(col[i]);if(v>best){best=v;pi=i;}}
   for(int h=16;h;h>>=1){float v=__shfl_down_sync(0xffffffff,best,h);int j=__shfl_down_sync(0xffffffff,pi,h);if(v>best||(v==best&&j<pi)){best=v;pi=j;}}
   pi=__shfl_sync(0xffffffff,pi,0);float pv=col[pi],old=col[k];
   __syncwarp();
   if(!t){pivot=pi;if(!(fabsf(pv)>1e-15f)||!isfinite(pv))*bad=1;
    int i=order[k];order[k]=order[pi];order[pi]=i;col[k]=pv;}
   if(fabsf(pv)>1e-15f && isfinite(pv)){
    float reciprocal=1.f/pv;for(int i=k+1+t;i<n;i+=32)col[i]=(i==pi?old:col[i])*reciprocal;
   }
  }
  __syncthreads();
  if(*bad)return;
  if(t<n && t!=k){float*col=a+t*s;int pi=pivot;float u=col[pi];col[pi]=col[k];col[k]=u;
   if(t>k)for(int i=k+1;i<n;i++)col[i]=fmaf(-a[k*s+i],u,col[i]);}
  __syncthreads();
 }
 if(t<n)perm[t]=order[t];
 for(int q=t;q<n*n;q+=blockDim.x){int j=q/n;lu[q]=a[j*s+q-j*n];}
}
