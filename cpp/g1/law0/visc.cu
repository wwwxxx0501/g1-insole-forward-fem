#include <cuda_runtime.h>
// One row per free node. Save energy while delta and K delta are in registers.
extern "C" __global__ void tactile_g1_visc_visc_spmv(int n,const int*p,const int*c,const float*K,const double*u,const double*base,float*r,float*kv,double*energy,const int*on){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||!*on)return;float v[3]={};for(int j=p[i];j<p[i+1];j++){int q=3*c[j];float d[3];
 for(int k=0;k<3;k++)d[k]=(float)(u[q+k]-base[q+k]);for(int a=0;a<3;a++)for(int k=0;k<3;k++)v[a]=fmaf(K[9*j+3*a+k],d[k],v[a]);}
 double E=0;for(int a=0;a<3;a++){kv[3*i+a]=v[a];r[3*i+a]+=v[a];E+=(u[3*i+a]-base[3*i+a])*v[a];}energy[i]=.5*E;
}
