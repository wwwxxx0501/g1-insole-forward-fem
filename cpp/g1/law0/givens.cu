#include <cuda_runtime.h>
extern "C" __global__ void tactile_g1_givens_rotate(int m,const int*k0,const float*h,const float*tail,double*R,double*co,double*si,double*rhs,const float*bn,const float*tol,int*run,int*bad){
 if(threadIdx.x)return;int k=*k0;if(m>24||k<0||k>=m){*bad=1;*run=0;return;}double v[25];for(int i=0;i<=k;i++)v[i]=h[i];v[k+1]=*tail;
 for(int j=0;j<k;j++){double x=v[j],y=v[j+1];v[j]=co[j]*x+si[j]*y;v[j+1]=co[j]*y-si[j]*x;}
 double t=hypot(v[k],v[k+1]);if(!(t>1e-30)||!isfinite(t)){*bad=1;*run=0;return;}
 co[k]=v[k]/t;si[k]=v[k+1]/t;v[k]=t;for(int j=0;j<=k;j++)R[j*m+k]=v[j];
 rhs[k+1]=-si[k]*rhs[k];rhs[k]*=co[k];*run=(fabs(rhs[k+1])>*tol*(*bn)) && k+1<m && *tail>1.e-20f;
}
extern "C" __global__ void tactile_g1_givens_back(int m,const int*sz,const double*R,const double*rhs,float*out,int*bad){
 if(threadIdx.x)return;int n=*sz;if(n>m||m>24){*bad=1;return;}double x[24]={};
 for(int i=n-1;i>=0;i--){double s=rhs[i];for(int j=i+1;j<n;j++)s-=R[i*m+j]*x[j];double p=R[i*m+i];
 if(!(fabs(p)>1e-30)||!isfinite(p)){*bad=1;return;}x[i]=s/p;}
 for(int j=0;j<m;j++)out[j]=(float)x[j];
}
