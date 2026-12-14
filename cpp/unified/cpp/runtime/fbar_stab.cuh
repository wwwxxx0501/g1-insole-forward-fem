#pragma once
// One independent, opt-in launch per assembly. All geometric derivatives are
// FP64; the search matrix is rounded only on addition to its FP32 destination.
// Per patch, g[t,a] = dJ_t/dq_a and m[a] = sum(w_t g[t,a]).
// K_ab = alpha sum V lambda (g_a-m_a)(g_b-m_b) + sum V p d2J_ab.
namespace volume_variance {
template<bool tangent,class T>
__global__ void add(const int* id,const int* local,const double* grad,const double* V,
                    const double* lam,const double* q,double alpha,double* r,
                    double* energy,T* blocks,T* diagonal){
 const int p=blockIdx.x,l=threadIdx.x;
 V+=6*p; lam+=6*p; grad+=72*p; id+=8*p; local+=24*p;
 __shared__ double J[6],g[6][24],mean[24],pressure[6],sumV;
 if(l<6){
  double f[9],c[9];
  for(int z=0;z<9;++z){
   double v=z/3==z%3;
   for(int b=0;b<4;++b){
    int a=id[local[4*l+b]];
    if(a>=0)v+=q[3*a+z/3]*grad[12*l+3*b+z%3];
   }
   f[z]=v;
  }
  for(int z=0;z<9;++z){
   int i=z/3,j=z%3,a=3*((i+1)%3),b=3*((i+2)%3),u=(j+1)%3,v=(j+2)%3;
   c[z]=f[a+u]*f[b+v]-f[a+v]*f[b+u];
  }
  J[l]=f[0]*c[0]+f[1]*c[1]+f[2]*c[2];
  for(int a=0;a<24;++a)g[l][a]=0.;
  for(int b=0;b<4;++b)for(int i=0;i<3;++i){
   double v=0.;
   for(int j=0;j<3;++j)v+=c[3*i+j]*grad[12*l+3*b+j];
   g[l][3*local[4*l+b]+i]=v;
  }
 }
 __syncthreads();
 if(!l){
  double s=0.,z=0.,avg=0.,e=0.;
  for(int t=0;t<6;++t){s+=V[t];z+=V[t]*(J[t]-J[0]);}
  sumV=s;
  for(int t=0;t<6;++t){
   double d=(J[t]-J[0])-z/s;
   pressure[t]=alpha*lam[t]*d;
   avg+=V[t]*pressure[t];e+=.5*V[t]*pressure[t]*d;
  }
  for(int t=0;t<6;++t)pressure[t]-=avg/s;
  if constexpr(!tangent)energy[p]+=e;
 }
 __syncthreads();
 if constexpr(!tangent){
  if(l<72){
   int t=l/12,a=local[l/3];
   if(id[a]>=0)r[72*p+l]+=V[t]*pressure[t]*g[t][3*a+l%3];
  }
 }else{
  if(l<24){
   double x=0.;
   for(int t=0;t<6;++t)x+=V[t]*g[t][l];
   mean[l]=x/sumV;
  }
  __syncthreads();
  for(int k=l;k<576;k+=blockDim.x){
   int a=k/24,b=k%24,i=a%3,j=b%3,u=a/3,v=b/3;
   if(b>a || id[u]<0 || id[v]<0)continue;
   double value=0.;
   for(int t=0;t<6;++t){
    double h=(g[t][a]*g[t][b]-g[t][3*u+j]*g[t][3*v+i])/J[t];
    value+=V[t]*(alpha*lam[t]*(g[t][a]-mean[a])*(g[t][b]-mean[b])+pressure[t]*h);
   }
   int row=9*(64*p+8*u+v)+3*i+j,col=9*(64*p+8*v+u)+3*j+i;
   blocks[row]+=T(value);
   if(a!=b)blocks[col]+=T(value);
   if(diagonal && u==v){
    T* d=diagonal+9*(8*p+u);
    d[3*i+j]+=T(value);
    if(i!=j)d[3*j+i]+=T(value);
   }
  }
 }
}
}
