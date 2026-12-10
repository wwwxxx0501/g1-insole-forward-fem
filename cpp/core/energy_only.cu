// Each eight-lane group evaluates a six-tetrahedron F-bar patch in SI units.
// Double is confined to geometry/energy acceptance; no residual or tangent assembly.
extern "C" __global__ void energy_patch(int count,const int*ids,const int*loc,const double*grad,const double*vol,const double*mu,const double*lam,const double*q,double*energy,double*jac,int enabled) {
 if(!enabled)return;
 int lane=threadIdx.x&7, p=(blockIdx.x*blockDim.x+threadIdx.x)>>3;
 if(p>=count)return;
 int e=6*p+lane;double j=1.,ic=0.,v=0.;
 if(lane<6){
  double f[9];
  for(int a=0;a<9;a++){
   int row=a/3,col=a%3;double x=row==col;
   for(int b=0;b<4;b++){int node=ids[8*p+loc[4*e+b]];if(node>=0)x+=q[3*node+row]*grad[12*e+3*b+col];}
   f[a]=x;ic+=x*x;
  }
  j=f[0]*(f[4]*f[8]-f[5]*f[7])+f[1]*(f[5]*f[6]-f[3]*f[8])+f[2]*(f[3]*f[7]-f[4]*f[6]);
  jac[e]=j;v=vol[e];
 }
 unsigned mask=__activemask();double s=v*j,w=v;
 for(int k=4;k;k>>=1){s+=__shfl_xor_sync(mask,s,k,8);w+=__shfl_xor_sync(mask,w,k,8);}
 double a=0.;
 if(lane<6){
  double avg=s/w;
  if(!(!(j>0.) || !(avg>0.))){
   double l=log(avg),b=cbrt(avg/j),u=2.*j-1.;
   a=v*(.5*mu[e]*(b*b*ic-3.)-mu[e]*l+.5*lam[e]*l*l);
   if(j<.5)a-=v*2.5*mu[e]*u*u*log(2.*j);
  }else a=1.e100;
 }
 for(int k=4;k;k>>=1)a+=__shfl_xor_sync(mask,a,k,8);
 if(!lane)energy[p]=a;
}
extern "C" __global__ void energy_sphere(int n,const int*id,const double*X,const double*b,const double*w,const double*q,const double*center,double*energy,double*gap,const double* rad,UnitConstants units,int enabled){
 const double radius=*rad;
 if(!enabled)return;
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double sq=0.;
 for(int j=0;j<3;j++){double x=X[3*i+j]-center[j];for(int k=0;k<3;k++)x+=b[3*i+k]*q[3*id[3*i+k]+j];sq+=x*x;}
 double d=sqrt(sq)-radius,t=fmax(d/units.dhat,1.e-15),u=t-1.;
 gap[i]=d;energy[i]=t<1.?-w[i]*units.gamma*units.dhat*units.dhat*u*u*log(t):0.;
}
