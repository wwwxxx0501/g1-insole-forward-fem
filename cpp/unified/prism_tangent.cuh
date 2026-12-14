// Fully analytic bilinear F-bar tangent. One block owns the 24-by-24 patch.
template<bool viscous,int width=3> __device__ __forceinline__ void prism_tangent(int count,const int*ids,const int*loc,const int*slot,const float*grad,const float*vol,const float*mu,const float*lam,const float*q,float*K,float*energy,float*jac,int enabled,const double* previous,const int* tet,const int* mat,float viscosity,float* elastic_diag=nullptr) {
 if(!enabled)return;
 int p=blockIdx.x,l=threadIdx.x;if(p>=count)return;
 __shared__ float F[6][9],C[6][9],J[6],I[6],V[6],M[6],L[6],s[6],u[6],b[6],bp[6],h[6][8][3],cg[6][24],fg[6][24],du[6][24],dr[6][24],volume[6/width],bar[6/width],pressure[6/width];
 __shared__ int okay;
 if(l<6){
  int e=p*6+l;float ss=0;
  for(int a=0;a<9;a++){int i=a/3,j=a%3;float f=i==j;
   for(int k=0;k<4;k++){int id=ids[8*p+loc[4*e+k]];if(id>=0)f=fmaf(q[3*id+i],grad[12*e+3*k+j],f);}
   F[l][a]=f;ss=fmaf(f,f,ss);}
  for(int a=0;a<9;a++){int i=a/3,j=a%3,i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;C[l][a]=F[l][3*i1+j1]*F[l][3*i2+j2]-F[l][3*i1+j2]*F[l][3*i2+j1];}
  J[l]=jac[e]=F[l][0]*C[l][0]+F[l][1]*C[l][1]+F[l][2]*C[l][2];I[l]=ss;V[l]=vol[e];M[l]=mu[e];L[l]=lam[e];
 }
 for(int j=l;j<144;j+=blockDim.x){int t=j/24,c=(j%24)/3,i=j%3,e=6*p+t;float g=0;
  for(int k=0;k<4;k++)if(loc[4*e+k]==c)g=grad[12*e+3*k+i];h[t][c][i]=g;}
 __syncthreads();
 if(!l){okay=1;
  for(int g=0;g<6/width;g++){
   float vs=0,j=0;for(int t=g*width;t<(g+1)*width;t++){if(!(J[t]>0))okay=0;vs+=V[t];j+=V[t]*J[t];}volume[g]=vs;bar[g]=j/vs;if(!(bar[g]>0))okay=0;
  }if(!okay)energy[p]=__int_as_float(0x7f800000);}
 __syncthreads();if(!okay)return;
 if(l<6){float c=cbrtf(bar[l/width]/J[l]);s[l]=c*c;u[l]=M[l]*s[l];}
 for(int j=l;j<144;j+=blockDim.x){int t=j/24,a=j%24,i=a%3;float c=0,f=0;
  for(int k=0;k<3;k++){float g=h[t][a/3][k];c=fmaf(C[t][3*i+k],g,c);f=fmaf(F[t][3*i+k],g,f);}cg[t][a]=c;fg[t][a]=f;}
 __syncthreads();
 if(l<6/width){float v=0,jb=bar[l];
  for(int t=l*width;t<(l+1)*width;t++)v+=V[t]*(M[t]*(s[t]*I[t]/3-1)+L[t]*logf(jb));pressure[l]=v/(volume[l]*jb);}
 __syncthreads();
 if(l<6){float z=J[l];b[l]=pressure[l/width]-u[l]*I[l]/(3*z);bp[l]=0;if(z<.5f){float x=2*z,y=x-1;b[l]-=5*M[l]*(2*y*logf(x)+y*y/x);bp[l]=-10*M[l]*(2*logf(x)+4*y/x-y*y/(x*x));}}
 __syncthreads();
 // Fuse the objective Kelvin--Voigt tangent into the same 24x24
 // patch. F*g is already shared by the elastic bilinear terms.
 __shared__ float oldF[viscous?6:1][9],FF[viscous?6:1][9],change[viscous?6:1][9];
 if constexpr(viscous){
  if(l<54){int t=l/9,e=6*p+t,i=(l%9)/3,j=l%3;float f=i==j;
   for(int k=0;k<4;++k)f=fmaf(float(previous[3*tet[4*e+k]+i]),grad[12*e+3*k+j],f);
   oldF[t][3*i+j]=f;
  }
  __syncthreads();
  if(l<54){int t=l/9,i=(l%9)/3,j=l%3;float ff=0.,delta=0.;
   for(int k=0;k<3;++k){ff=fmaf(F[t][3*i+k],F[t][3*j+k],ff);
    delta+=F[t][3*k+i]*F[t][3*k+j]-oldF[t][3*k+i]*oldF[t][3*k+j];}
   FF[t][3*i+j]=ff;change[t][3*i+j]=delta;
  }
 }
 if(l<24)for(int g=0;g<6/width;g++){
  float vb=volume[g],jb=bar[g],mean=pressure[g];
  float db=0,dm=0;for(int t=g*width;t<(g+1)*width;t++)db+=V[t]*cg[t][l];db/=vb;
  for(int t=g*width;t<(g+1)*width;t++){float ds=(2.f/3.f)*s[t]*(db/jb-cg[t][l]/J[t]);du[t][l]=M[t]*ds;dm+=V[t]*(M[t]*(ds*I[t]+2*s[t]*fg[t][l])/3+L[t]*db/jb);}
  dm=dm/(vb*jb)-mean*db/jb;for(int t=g*width;t<(g+1)*width;t++)dr[t][l]=dm-(du[t][l]*I[t]+u[t]*(2*fg[t][l]-I[t]*cg[t][l]/J[t]))/(3*J[t])+bp[t]*cg[t][l];}
 __syncthreads();
 for(int k=l;k<300;k+=blockDim.x){int row=(int)((sqrtf(8.f*k+1)-1)*.5f),col=k-row*(row+1)/2,i=row%3,j=col%3,a=row/3,c=col/3,slt=slot[64*p+8*a+c];if(slt<0)continue;
  float total=0,elastic=0;for(int t=0;t<6;t++){float gg=0;if(i==j)for(int z=0;z<3;z++)gg=fmaf(h[t][a][z],h[t][c][z],gg);
   float dc=(cg[t][row]*cg[t][col]-cg[t][3*a+j]*cg[t][3*c+i])/J[t];
   float local=du[t][col]*fg[t][row]+u[t]*gg+dr[t][col]*cg[t][row]+b[t]*dc;
   if constexpr(viscous){
    if(elastic_diag && a==c)elastic=fmaf(V[t],local,elastic);
    if(mat[6*p+t]==0){
     float dotg=0.f,quadratic=0.f;
     for(int n=0;n<3;++n){
      dotg=fmaf(h[t][a][n],h[t][c][n],dotg);
      if(i==j){float line=0.f;
       for(int m=0;m<3;++m)line=fmaf(change[t][3*n+m],h[t][a][m],line);
       quadratic=fmaf(line,h[t][c][n],quadratic);
      }
     }
     local+=viscosity*(quadratic+fg[t][3*c+i]*fg[t][3*a+j]+dotg*FF[t][3*i+j]);
    }
   }
   total+=V[t]*local;}
  if constexpr(viscous){if(elastic_diag && a==c){
    float* diagonal=elastic_diag+9*(8*p+a);diagonal[3*i+j]=elastic;diagonal[3*j+i]=elastic;
  }}
  K[9*(p*64+a*8+c)+3*i+j]=total;if(row!=col){int rev=slot[64*p+8*c+a];K[9*(p*64+c*8+a)+3*j+i]=total;}}
}

extern "C" __global__ void prism_elastic_pairs(int count,const int*ids,const int*loc,const int*slot,const float*grad,const float*vol,const float*mu,const float*lam,const float*q,float*K,float*energy,float*jac,int enabled){
 prism_tangent<false,3>(count,ids,loc,slot,grad,vol,mu,lam,q,K,energy,jac,enabled,nullptr,nullptr,nullptr,0.f);
}
extern "C" __global__ void prism_damped_patch_pairs(int count,const int*ids,const int*loc,const int*slot,const float*grad,const float*vol,const float*mu,const float*lam,const float*q,float*K,float*energy,float*jac,int enabled,const double* previous,const int* tet,const int* mat,float eta){
 prism_tangent<true,3>(count,ids,loc,slot,grad,vol,mu,lam,q,K,energy,jac,enabled,previous,tet,mat,eta);
}

extern "C" __global__ void prism_damped_patch_with_diagonal(int count,const int*ids,const int*loc,const int*slot,const float*grad,const float*vol,const float*mu,const float*lam,const float*q,float*K,float*energy,float*jac,int enabled,const double* previous,const int* tet,const int* mat,float eta,float* elastic_diag){
 prism_tangent<true,3>(count,ids,loc,slot,grad,vol,mu,lam,q,K,energy,jac,enabled,previous,tet,mat,eta,elastic_diag);
}
