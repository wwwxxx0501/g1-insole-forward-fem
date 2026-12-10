#include <cuda_runtime.h>
// mm, N. Energy is N mm. H is displacement gradient, evaluated before adding I.
__device__ inline float det3(const float*h){return h[0]*(h[4]*h[8]-h[5]*h[7])+h[1]*(h[5]*h[6]-h[3]*h[8])+h[2]*(h[3]*h[7]-h[4]*h[6]);}
__device__ inline float logrem(float x){return fabsf(x)<.03f ? x*x*(.5f+x*(-1.f/3+x*(.25f+x*(-.2f+x*(1.f/6-x/7))))) : x-log1pf(x);}
__device__ inline float exprem(float x){return fabsf(x)<.05f ? x*x*(.5f+x*(1.f/6+x*(1.f/24+x*(1.f/120+x/720)))) : expm1f(x)-x;}
extern "C" __global__ void tactile_g1_r_energy_clearf(int n,float*out,const int*on){int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n && *on)out[i]=0;}
extern "C" __global__ void tactile_g1_r_energy_elastic_r_energy32(int n,const int*ids,const float*G,const float*vol,const int*mat,const float*u,float*r,double*pe,float*jm,const int*on){
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n||!*on)return;
 float H[6][9],j[6],lg[6],h2[6],tr[6],quad[6],vs=0,db=0,mn=1e30f,mu=(mat[p]?.330f:.1601f)/2.98f;
 for(int e=0;e<6;e++){
    float*h=H[e];
    #pragma unroll
    for(int k=0;k<9;k++){float v=0;
     #pragma unroll
     for(int i=0;i<8;i++){int node=ids[i*n+p];if(node>=0)v=fmaf(u[3*node+k/3],G[((e*8+i)*3+k%3)*n+p],v);}h[k]=v;}
    float t=h[0]+h[4]+h[8];float s=h[0]*h[4]-h[1]*h[3]+h[4]*h[8]-h[5]*h[7]+h[8]*h[0]-h[6]*h[2]+det3(h);
    tr[e]=t;quad[e]=s;j[e]=t+s;float J=1.f+j[e];if(!(J>0)){pe[p]=__longlong_as_double(0x7ff0000000000000ULL);jm[p]=J;return;}
    float hsq=0;for(int k=0;k<9;k++)hsq=fmaf(h[k],h[k],hsq);h2[e]=hsq;mn=fminf(mn,J);lg[e]=log1pf(j[e]);float v=vol[e*n+p];db=fmaf(v,j[e],db);vs+=v;
 }
 db/=vs;float L=log1pf(db),omega[6],ib[6],mean=0;double energy=0;
 for(int e=0;e<6;e++){float a=(2.f/3)*(L-lg[e]),w=expm1f(a),x=tr[e]+.5f*h2[e];omega[e]=w;
    ib[e]=2*x+w*(3+2*x);mean=fmaf(vol[e*n+p],ib[e],mean);
    float E=-quad[e]+logrem(j[e])+.5f*h2[e]+x*w+1.5f*exprem(a)+24.5f*L*L;
    energy+=(double)mu*vol[e*n+p]*E;
 }
 pe[p]=energy;jm[p]=mn;float B=mu*(mean/(3*vs)+49*L)/(1+db),out[24]={};
 for(int e=0;e<6;e++){
   float*h=H[e],t=tr[e],u0=mu*(1+omega[e]);
   float off=mu*((j[e]-ib[e]/3)/(1+j[e])); // D+mu = B+off
   for(int a=0;a<3;a++)for(int k=0;k<3;k++){
     int a1=(a+1)%3,a2=(a+2)%3,k1=(k+1)%3,k2=(k+2)%3;
     float dc=(a==k?t:0)-h[3*k+a]+h[3*a1+k1]*h[3*a2+k2]-h[3*a1+k2]*h[3*a2+k1];
     float P=u0*h[3*a+k]+(B+off-mu)*dc+(a==k?mu*omega[e]+B+off:0);P*=vol[e*n+p];
     for(int i=0;i<8;i++)out[3*i+a]=fmaf(P,G[((e*8+i)*3+k)*n+p],out[3*i+a]);
   }
 }
 for(int i=0;i<8;i++){int node=ids[i*n+p];if(node>=0)for(int a=0;a<3;a++)atomicAdd(r+3*node+a,out[3*i+a]);}
}
