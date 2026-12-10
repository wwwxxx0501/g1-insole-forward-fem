// Earliest approaching sphere intersection. Per-block reduction, infinity means no hit.
extern "C" __global__ void ccd(int n,const int* id,const double* X,const double* bary,
 const double* q,const double* dir,const double* center,double* roots,const double* rad,UnitConstants units,int enabled) {
 const double radius=*rad;
 if(!enabled)return;
 int i=blockIdx.x*blockDim.x+threadIdx.x; double root=__longlong_as_double(0x7ff0000000000000ULL);
 if(i<n){
  double a=0,b=0,c=-radius*radius;
  for(int j=0;j<3;j++){
   double s=X[3*i+j]-center[j],v=0;
   for(int k=0;k<3;k++){int t=3*id[3*i+k]+j;double w=bary[3*i+k];s+=w*q[t];v+=w*dir[t];}
   a+=v*v;b+=s*v;c+=s*s;
  }
  double disc=b*b-a*c;
  if(c<=0)root=0;else if(a>0 && b<0 && disc>=0)root=c/(-b+sqrt(disc));
 }
 __shared__ double v[128];v[threadIdx.x]=root;__syncthreads();
 for(int k=64;k>0;k/=2){if(threadIdx.x<k)v[threadIdx.x]=fmin(v[threadIdx.x],v[threadIdx.x+k]);__syncthreads();}
 if(!threadIdx.x)roots[blockIdx.x]=v[0];
}
