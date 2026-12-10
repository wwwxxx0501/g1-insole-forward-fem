#include <cuda_runtime.h>
// Same 300 pairs. F-bar couples patches through two gradients (S and mean J).
// Local Hessians only touch tetrahedra incident to both row and column vertices.
extern "C" __global__ void tactile_g1_g1_pair_sparse_pairs_sparse(int n,const int*ids,const float*G,const float*V,const int*mat,const int*slots,const unsigned char*mask,const double*q,float*K,float*minJ,const int*on){
 int p=blockIdx.x,l=threadIdx.x;if(p>=n||!*on)return;
 __shared__ float h[6][8][3],f[6][9],co[6][9],cg[6][24],fg[6][24],gJ[24],gS[24],U[6],D[6],J[6],ic[6],v[6],vb,jb,mixed,curv;
 __shared__ int good;float mu=(mat[p]?.330f:.1601f)/2.98f;
 for(int t=l;t<144;t+=128)h[t/24][(t%24)/3][t%3]=G[144*p+t];__syncthreads();
 if(l<54){int e=l/9,a=(l%9)/3,b=l%3;float x=a==b;for(int k=0;k<8;k++){int i=ids[p*8+k];if(i>=0)x=fmaf((float)q[i*3+a],h[e][k][b],x);}f[e][l%9]=x;}
 __syncthreads();
 if(l<54){int e=l/9,a=(l%9)/3,b=l%3;float*F=f[e];int i=(a+1)%3,j=(a+2)%3,k=(b+1)%3,m=(b+2)%3;
 co[e][l%9]=F[3*i+k]*F[3*j+m]-F[3*i+m]*F[3*j+k];}
 __syncthreads();
 if(l<6){float a=0,b=0;for(int j=0;j<3;j++)a=fmaf(f[l][j],co[l][j],a);for(int j=0;j<9;j++)b=fmaf(f[l][j],f[l][j],b);J[l]=a;ic[l]=b;v[l]=V[6*p+l];}
 for(int t=l;t<144;t+=128){int e=t/24,i=t%24,j=i%3;float a=0,b=0;for(int k=0;k<3;k++){a=fmaf(co[e][j*3+k],h[e][i/3][k],a);b=fmaf(f[e][j*3+k],h[e][i/3][k],b);}cg[e][i]=a;fg[e][i]=b;}
 __syncthreads();
 if(!l){good=1;float w=0,j=0,m=1e30f;for(int e=0;e<6;e++){if(!(J[e]>0)){good=0;m=J[e];break;}w+=v[e];j+=v[e]*J[e];m=fminf(m,J[e]);}minJ[p]=m;vb=w;jb=j/w;}
 __syncthreads();if(!good)return;
 if(l<6){float c=cbrtf(jb/J[l]);U[l]=mu*c*c;}
 __syncthreads();
 if(!l){float sum=0;for(int e=0;e<6;e++)sum+=v[e]*U[e]*ic[e];float L=logf(jb);
 mixed=1.f/(3*jb);curv=(-sum/9+vb*mu*(50-49*L))/(jb*jb);
 float ej=(sum/3+vb*mu*(49*L-1))/(vb*jb);for(int e=0;e<6;e++)D[e]=v[e]*(ej-U[e]*ic[e]/(3*J[e]))/J[e];}
 if(l<24){float a=0,b=0;for(int e=0;e<6;e++){a+=v[e]*cg[e][l];b+=2*v[e]*U[e]*(fg[e][l]-ic[e]*cg[e][l]/(3*J[e]));}gJ[l]=a/vb;gS[l]=b;}
 __syncthreads();
 for(int t=l;t<300;t+=128){int r=(int)((sqrtf(8.f*t+1)-1)*.5f),k=t-r*(r+1)/2,a=r/3,c=k/3,i=r%3,j=k%3,s=slots[64*p+8*a+c];if(s<0)continue;
 float z=mixed*(gS[r]*gJ[k]+gS[k]*gJ[r])+curv*gJ[r]*gJ[k];int bits=mask[64*p+8*a+c];
 while(bits){int e=__ffs(bits)-1;bits&=bits-1;float gg=0;if(i==j)for(int h0=0;h0<3;h0++)gg=fmaf(h[e][a][h0],h[e][c][h0],gg);
 float cc=cg[e][r]*cg[e][k],jinv=1/J[e];z+=v[e]*U[e]*(gg-(2.f/3)*jinv*(fg[e][r]*cg[e][k]+fg[e][k]*cg[e][r])+(5.f/9)*ic[e]*jinv*jinv*cc)+D[e]*(cc-cg[e][3*a+j]*cg[e][3*c+i]);}
 atomicAdd(K+9*s+3*i+j,z);if(r!=k)atomicAdd(K+9*slots[64*p+8*c+a]+3*j+i,z);}
}
