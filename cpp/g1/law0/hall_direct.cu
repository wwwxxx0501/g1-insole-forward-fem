#include <cuda_runtime.h>
extern "C" __global__ void tactile_g1_hall_direct_source(int n,int nq,const int*order,const float*w,const int*ids,const float*g,const float*m,const double*u,float*du,float*dm){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;int old=order[k],e=old/nq,q=old%nq;float a[3]={},b[3]={};
 for(int j=0;j<4;j++){float gm=0;for(int i=0;i<3;i++)gm=fmaf(g[e*12+3*j+i],m[i*n+k],gm);int id=ids[4*e+j];for(int i=0;i<3;i++){float v=(float)u[3*id+i];a[i]=fmaf(w[4*q+j],v,a[i]);b[i]=fmaf(gm,v,b[i]);}}
 for(int i=0;i<3;i++){du[i*n+k]=a[i];dm[i*n+k]=b[i];}
}
// 128 sources per spatial tile, four cooperative warps process its exact 40 mm chip set.
extern "C" __global__ void tactile_g1_hall_direct_source_outer(int n,const int*start,const int*length,const int*ptr,const int*chips,const float*rest,const float*du,const float*m0,const float*dm,const float*chip,float*field){
 __shared__ float s[12][128];int tile=blockIdx.x,t=threadIdx.x,k=start[tile]+t,span=length[tile];
 if(t<span)for(int i=0;i<3;i++){s[i][t]=rest[i*n+k];s[i+3][t]=du[i*n+k];s[i+6][t]=m0[i*n+k];s[i+9][t]=dm[i*n+k];}__syncthreads();
 int l=t&31;for(int ix=ptr[tile]+(t>>5);ix<ptr[tile+1];ix+=4){
 int row=chips[ix];float sum[3]={};
 for(int j=l;j<span;j+=32){float r[3],u[3],m[3],d[3],r2=0,inc=0,d0=0,dd=0;
 for(int i=0;i<3;i++){r[i]=s[i][j]-chip[3*row+i];u[i]=s[i+3][j];m[i]=s[i+6][j];d[i]=s[i+9][j];r2=fmaf(r[i],r[i],r2);inc=fmaf(u[i],2*r[i]+u[i],inc);d0=fmaf(r[i],m[i],d0);dd=fmaf(u[i],m[i],fmaf(r[i]+u[i],d[i],dd));}
 if(r2>1600.f)continue;
 float h0=rsqrtf(r2),h1=rsqrtf(r2+inc),a0=h0*h0*h0,a1=h1*h1*h1;
 float f0=3*d0*h0*h0,f1=3*(d0+dd)*h1*h1;
 for(int i=0;i<3;i++)sum[i]+=a1*fmaf(f1,r[i]+u[i],-m[i]-d[i])-a0*fmaf(f0,r[i],-m[i]);
 }
 for(int i=0;i<3;i++){for(int off=16;off;off/=2)sum[i]+=__shfl_down_sync(0xffffffff,sum[i],off);if(!l)atomicAdd(field+3*row+i,sum[i]);}
 }
}
