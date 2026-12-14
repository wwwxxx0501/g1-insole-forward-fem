// Independent FP64 gradient of the archived physical potential. Eight lanes per patch.
extern "C" __global__ void witness_el(int n,const int*ids,const int*loc,const double*grad,const double*vol,const double*mu,const double*lam,const double*q,double*r,double*energy,double*jac,int enabled) {
 if(!enabled)return;
 int lane=threadIdx.x&7;int p=(blockIdx.x*blockDim.x+threadIdx.x)/8;
 const unsigned mask=0xffu<<(threadIdx.x&24);if(p>=n)return;
 int t=p*6+lane;double F[9],C[9],J=1,I=0,V=0,mu0=0,la=0;
 if(lane<6){
  for(int i=0;i<9;i++){double f=i/3==i%3;for(int l=0;l<4;l++){int v=ids[p*8+loc[t*4+l]];if(v>=0)f+=q[3*v+i/3]*grad[t*12+l*3+i%3];}F[i]=f;I+=f*f;}
  for(int a=0;a<9;a++){int i=a/3,j=a%3,i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;C[a]=F[3*i1+j1]*F[3*i2+j2]-F[3*i1+j2]*F[3*i2+j1];}
  J=0;for(int j=0;j<3;j++)J=fma(F[j],C[j],J);jac[t]=J;V=vol[t];mu0=mu[t];la=lam[t];
 }
 double a=0,b=0;for(int k=0;k<6;k++){double v=__shfl_sync(mask,V,k,8),j=__shfl_sync(mask,J,k,8);a=fma(v,j,a);b+=v;}
 double jb=a/b;if(__any_sync(mask,!(J>0))||!(jb>0)){if(!lane)energy[p]=__longlong_as_double(0x7ff0000000000000ULL);return;}
 double lg=log(jb),s=cbrt(jb/J);s*=s;double mean=V*(mu0*(s*I/3.-1)+la*lg);
 for(int k=4;k;k/=2)mean+=__shfl_xor_sync(mask,mean,k,8);mean/=a;
 double E=V*(.5*mu0*(s*I-3)-mu0*lg+.5*la*lg*lg),inv=0;
 if(J<.5){double x=2*J,y=x-1;E-=V*2.5*mu0*y*y*log(x);inv=-5*mu0*(2*y*log(x)+y*y/x);}
 for(int k=4;k;k/=2)E+=__shfl_xor_sync(mask,E,k,8);
 if(!lane)energy[p]=E;if(lane>=6)return;
 for(int i=0;i<3;i++){double P[3];for(int j=0;j<3;j++)P[j]=V*(mu0*s*F[3*i+j]+(mean+inv-mu0*s*I/(3*J))*C[3*i+j]);
  for(int l=0;l<4;l++){int v=ids[p*8+loc[4*t+l]];if(v>=0){double w=0;for(int j=0;j<3;j++)w+=P[j]*grad[12*t+3*l+j];r[(4*t+l)*3+i]=w;}}}
}

// Independent FP64 gradient of the archived physical potential. Eight lanes per patch.
extern "C" __global__ void prism_witness_el(int n,const int*ids,const int*loc,const double*grad,const double*vol,const double*mu,const double*lam,const double*q,double*r,double*energy,double*jac,int enabled) {
 if(!enabled)return;
 int lane=threadIdx.x&7;int p=(blockIdx.x*blockDim.x+threadIdx.x)/8;
 const unsigned mask=0xffu<<(threadIdx.x&24);if(p>=n)return;
 int t=p*6+lane;double F[9],C[9],J=1,I=0,V=0,mu0=0,la=0;
 if(lane<6){
  for(int i=0;i<9;i++){double f=i/3==i%3;for(int l=0;l<4;l++){int v=ids[p*8+loc[t*4+l]];if(v>=0)f+=q[3*v+i/3]*grad[t*12+l*3+i%3];}F[i]=f;I+=f*f;}
  for(int a=0;a<9;a++){int i=a/3,j=a%3,i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;C[a]=F[3*i1+j1]*F[3*i2+j2]-F[3*i1+j2]*F[3*i2+j1];}
  J=0;for(int j=0;j<3;j++)J=fma(F[j],C[j],J);jac[t]=J;V=vol[t];mu0=mu[t];la=lam[t];
 }
 double a=0,b=0;for(int k=0;k<6;k++){double v=__shfl_sync(mask,V,k,8),j=__shfl_sync(mask,J,k,8);if(k/3==(lane%6)/3){a=fma(v,j,a);b+=v;}}
 double jb=a/b;if(__any_sync(mask,!(J>0))||!(jb>0)){if(!lane)energy[p]=__longlong_as_double(0x7ff0000000000000ULL);return;}
 double lg=log(jb),s=cbrt(jb/J);s*=s;double mean=V*(mu0*(s*I/3.-1)+la*lg);
 {
  double sum=0.;
  for(int k=0;k<6;k++){double m=__shfl_sync(mask,mean,k,8);if(k/3==(lane%6)/3)sum+=m;}
  mean=sum;
 }
 mean/=a;
 double E=V*(.5*mu0*(s*I-3)-mu0*lg+.5*la*lg*lg),inv=0;
 if(J<.5){double x=2*J,y=x-1;E-=V*2.5*mu0*y*y*log(x);inv=-5*mu0*(2*y*log(x)+y*y/x);}
 for(int k=4;k;k/=2)E+=__shfl_xor_sync(mask,E,k,8);
 if(!lane)energy[p]=E;if(lane>=6)return;
 for(int i=0;i<3;i++){double P[3];for(int j=0;j<3;j++)P[j]=V*(mu0*s*F[3*i+j]+(mean+inv-mu0*s*I/(3*J))*C[3*i+j]);
  for(int l=0;l<4;l++){int v=ids[p*8+loc[4*t+l]];if(v>=0){double w=0;for(int j=0;j<3;j++)w+=P[j]*grad[12*t+3*l+j];r[(4*t+l)*3+i]=w;}}}
}
