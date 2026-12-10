#include <cuda_runtime.h>
#include <cmath>
// Isochoric I1 of F-bar is identical to isochoric I1 of F. The existing
// six-tet volumetric coupling and magnetic-film energy are therefore unchanged.
template<class T> struct State {T F[9],C[9],Q[9],I,s,a;};
template<class T> __device__ bool material(const int* tet,const T* g,const double* u,State<T>& z){
 z.I=0;
 for(int i=0;i<3;++i)for(int j=0;j<3;++j){
   T f=T(i==j);for(int v=0;v<4;++v)f+=T(u[3*tet[v]+i])*g[3*v+j];
   z.F[3*i+j]=f;z.I+=f*f;
 }
 for(int i=0;i<3;++i)for(int j=0;j<3;++j){
   int a=(i+1)%3,b=(i+2)%3,c=(j+1)%3,d=(j+2)%3;
   z.C[3*i+j]=z.F[3*a+c]*z.F[3*b+d]-z.F[3*a+d]*z.F[3*b+c];
 }
 T J=0;for(int j=0;j<3;++j)J+=z.F[j]*z.C[j];
 if(!(J>T(0)))return false;
 T root=cbrt(J);z.s=T(1)/(root*root);z.a=z.s*z.I-T(3);
 for(int k=0;k<9;++k){z.C[k]/=J;z.Q[k]=z.s*(T(2)*z.F[k]-T(2./3.)*z.I*z.C[k]);}
 return true;
}
extern "C" __global__ void yeoh_witness(int nt,const int* mat,const int* tet,const double* g,const double* V,
 const double* u,double c2,double* r,double* energy){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=nt || mat[e]!=0)return;
 State<double> z;if(!material(tet+4*e,g+12*e,u,z))return; // base witness rejects this J
 double w=V[e]*c2;atomicAdd(energy+e/6,w*z.a*z.a);
 for(int v=0;v<4;++v)for(int i=0;i<3;++i){
   double x=0;for(int j=0;j<3;++j)x+=z.Q[3*i+j]*g[12*e+3*v+j];
   r[12*e+3*v+i]+=2*w*z.a*x;
 }
}
extern "C" __global__ void yeoh_tangent(int nt,const int* mat,const int* tet,const float* g,const float* V,
 const double* u,float c2,float* K){
 int e=blockIdx.x,t=threadIdx.x;if(e>=nt||mat[e]!=0)return;
 __shared__ State<float> z;__shared__ bool valid;
 if(t==0)valid=material(tet+4*e,g+12*e,u,z);
 __syncthreads();if(!valid)return;
 for(int ix=t;ix<144;ix+=blockDim.x){
   int ab=ix/9,i=(ix%9)/3,h=ix%3,a=ab/4,b=ab%4;
   const float *ga=g+12*e+3*a,*gb=g+12*e+3*b;
   float ci=0,ch=0,fh=0,qa=0,qb=0,co=0,gdot=0;
   for(int k=0;k<3;++k){
     ci+=z.C[3*i+k]*gb[k];ch+=z.C[3*h+k]*gb[k];fh+=z.F[3*h+k]*gb[k];
     qa+=z.Q[3*i+k]*ga[k];qb+=z.Q[3*h+k]*gb[k];co+=z.C[3*h+k]*ga[k];gdot+=ga[k]*gb[k];
   }
   float cia=0;for(int k=0;k<3;++k)cia+=z.C[3*i+k]*ga[k];
   float dqa=(-2.f/3.f)*ch*qa+z.s*(2.f*float(i==h)*gdot-4.f/3.f*fh*cia+2.f/3.f*z.I*ci*co);
   K[144*e+ix]+=2.f*V[e]*c2*(qa*qb+z.a*dqa);
 }
}
