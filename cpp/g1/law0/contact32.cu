#include <cuda_runtime.h>
extern "C" __global__ void tactile_g1_contact32_contact(int nt,const int *top,const double *X,const double *area,const double *pose,const double *hist,const double *vn,const double *alpha,double slope,double cn,const double *u,float *r,float *blk,const int *di,int mode,int law,double *out,double *gaps,const double *lag,const int *enabled){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nt||!enabled[0])return;
 int id=top[i];double pt[3],ww[3];const double *R=pose,*n=R+6;
 for(int a=0;a<3;a++)pt[a]=X[3*i+a]+u[3*id+a];
 for(int a=0;a<3;a++){ww[a]=pose[9+a];for(int b=0;b<3;b++)ww[a]+=R[3*a+b]*pt[b];}
 float gap=ww[2],bias=-cn*vn[i],p,k,dual=alpha[i]-slope*gap;
 if(bias>0){p=10*fmaxf(-gap,0.f)+fminf(bias,fmaxf(0.f,dual));k=10*(gap<0)+slope*(dual>0&&dual<bias);}
 else{p=fmaxf(0.f,-10*gap+bias);k=10*(p>0);}
 float dx=ww[0]-hist[3*i],dy=ww[1]-hist[3*i+1],dd=hypotf(dx,dy),t[2]={0.f,0.f},Jt[4]={0.f,0.f,0.f,0.f},dn[2]={0.f,0.f};
 if(hist[3*i+2]>0 && (law ? lag[i]>0 : p>0)){
   if(dd>1e-18f){
  float cap=.3f*p, s=2*dd/cap,w=0.2f,t0=s-1+w;
  float f,d,gd;
  if(s<=1-w){f=s;d=1;gd=0;}
  else if(s>=1+w){f=1;d=0;gd=1;}
  else{f=1-w+t0-t0*t0/(4*w);d=1-t0/(2*w);gd=f-s*d;}
  float v[2]={dx/dd,dy/dd};for(int a=0;a<2;a++){t[a]=-cap*f*v[a];dn[a]=-.3f*k*gd*v[a];
   for(int b=0;b<2;b++)Jt[2*a+b]=2*d*v[a]*v[b]+cap*f/dd*((a==b)-v[a]*v[b]);}
 }else{Jt[0]=Jt[3]=2;}
 
 }
 if(!mode){gaps[i]=gap;for(int a=0;a<3;a++)atomicAdd(r+3*id+a,-area[i]*(t[0]*R[a]+t[1]*R[3+a]+p*n[a]));
   out[3*i]=area[i]*t[0];out[3*i+1]=area[i]*t[1];out[3*i+2]=area[i]*p;
 }else for(int a=0;a<3;a++)for(int b=0;b<3;b++){
   float z=k*n[a]*n[b];for(int j=0;j<2;j++){if(mode==1)z+=dn[j]*R[3*j+a]*n[b];for(int l=0;l<2;l++)z+=Jt[2*j+l]*R[3*j+a]*R[3*l+b];}
   atomicAdd(blk+9LL*di[id]+3*a+b,(float)(area[i]*z));
 }
}
