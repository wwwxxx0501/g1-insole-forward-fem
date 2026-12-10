#include <cuda_runtime.h>
// One block per column or coarse matrix. Pivot selection and failure state are shared.
extern "C" __global__ void tactile_g1_linear_block_lu(int d,int nb,const int*slots,const float*K,float*LU,int*piv,int*bad){
 extern __shared__ float a[]; __shared__ int pivot,invalid;int c=blockIdx.x,t=threadIdx.x,off=c*d*d;
 if(d>156){if(!t)atomicExch(bad,1);return;}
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
extern "C" __global__ void tactile_g1_linear_apply_lu(int d,const int*ids,const float*A,const int*piv,const float*b,float*x,const int*bad){
 int c=blockIdx.x,t=threadIdx.x;__shared__ float z[156],v;if(d>156)return;
 if(t<d)z[t]=b[ids[c*d+t]];__syncthreads();
 if(*bad){if(t<d)x[ids[c*d+t]]=0;return;}
 if(!t)for(int k=0;k<d;k++){int p=piv[c*d+k];float w=z[k];z[k]=z[p];z[p]=w;}__syncthreads();
 for(int k=0;k<d;k++){if(!t)v=z[k];__syncthreads();if(t>k&&t<d)z[t]-=A[c*d*d+t*d+k]*v;__syncthreads();}
 for(int k=d-1;k>=0;k--){if(!t){z[k]/=A[c*d*d+k*d+k];v=z[k];}__syncthreads();if(t<k)z[t]-=A[c*d*d+t*d+k]*v;__syncthreads();}
 if(t<d)x[ids[c*d+t]]=z[t];
}
extern "C" __global__ void tactile_g1_linear_bmv(int n,const int*p,const int*c,const float*a,const float*x,float*y){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*n)return;int r=i/3,k=i%3;float s=0;for(int j=p[r];j<p[r+1];j++)for(int l=0;l<3;l++)s=fmaf(a[9*j+3*k+l],x[3*c[j]+l],s);y[i]=s;
}
extern "C" __global__ void tactile_g1_linear_transfer3(int n,const int*ptr,const int*idx,const float* w,const float*x,float*y){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float a=0,b=0,c=0;
 for(int k=ptr[i];k<ptr[i+1];k++){int j=3*idx[k];a=fmaf(w[k],x[j],a);b=fmaf(w[k],x[j+1],b);c=fmaf(w[k],x[j+2],c);}
 y[3*i]=a;y[3*i+1]=b;y[3*i+2]=c;
}
// Each lane solves a different column of the local inverse; cache it for the V-cycles.
extern "C" __global__ void tactile_g1_linear_colinverse(int d,const float*lu,const int*piv,float*inv,const int*bad){
 int c=blockIdx.x,j=threadIdx.x;if(j>=d||*bad)return;float x[96];if(d>96)return;
 for(int i=0;i<d;i++)x[i]=(i==j);
 for(int i=0;i<d;i++){int k=piv[c*d+i];float tmp=x[k];x[k]=x[i];x[i]=tmp;}
 const float*a=lu+c*d*d;
 for(int i=0;i<d;i++){float v=x[i];for(int k=0;k<i;k++)v=fmaf(-a[i*d+k],x[k],v);x[i]=v;}
 for(int i=d-1;i>=0;i--){float v=x[i];for(int k=i+1;k<d;k++)v=fmaf(-a[i*d+k],x[k],v);x[i]=v/a[i*d+i];}
 for(int i=0;i<d;i++)inv[(c*d+i)*d+j]=x[i];
}
extern "C" __global__ void tactile_g1_linear_colmv(int n,int d,const int*ids,const float*inv,const float*b,float*x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;int c=i/d;float sum=0;
 for(int k=0;k<d;k++)sum=fmaf(inv[i*d+k],b[ids[c*d+k]],sum);
 x[ids[i]]=sum;
}
extern "C" __global__ void tactile_g1_linear_warp_bmv(int n,const int*ip,const int*c,const float*K,const float*x,float*y){
 int t=threadIdx.x&7, row=(blockIdx.x*blockDim.x+threadIdx.x)/8;
 const unsigned mask=0xffu<<(threadIdx.x&24);
 if(row>=n)return;
 float a=0,b=0,d=0;
 for(int k=ip[row]+t;k<ip[row+1];k+=8){int j=3*c[k];float u=x[j],v=x[j+1],w=x[j+2];const float*p=K+9*k;
 a=fmaf(p[0],u,fmaf(p[1],v,fmaf(p[2],w,a)));b=fmaf(p[3],u,fmaf(p[4],v,fmaf(p[5],w,b)));d=fmaf(p[6],u,fmaf(p[7],v,fmaf(p[8],w,d)));}
 for(int k=4;k;k>>=1){a+=__shfl_down_sync(mask,a,k,8);b+=__shfl_down_sync(mask,b,k,8);d+=__shfl_down_sync(mask,d,k,8);}
 if(!t){y[3*row]=a;y[3*row+1]=b;y[3*row+2]=d;}
}
