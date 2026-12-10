template<class T,bool Tangent>
__global__ void sphere_ipc(int n,const int* ids,const int* slots,const T* X,const T* bary,const T* weights,const T* q,const double* center,T* res,T* K,T* en,T* gap,T* force,const double* rad,UnitConstants units,int enabled){
 const double radius=*rad;
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(!enabled||i>=n)return;
 double v[3];
 for(int j=0;j<3;j++){v[j]=double(X[3*i+j])-T(center[j]);for(int a=0;a<3;a++)v[j]+=double(bary[3*i+a])*q[3*ids[3*i+a]+j];}
 double xy=v[0]*v[0]+v[1]*v[1],r=sqrt(xy+v[2]*v[2]);
 double d=(xy+(v[2]-radius)*(v[2]+radius))/(r+radius);
 if constexpr(!Tangent){gap[i]=d;en[i]=!(d>0.)?INFINITY:0;for(int j=0;j<3;j++)force[3*i+j]=0;}
 if(!(d>0.)||d>=units.dhat)return;
 double t=d/units.dhat,y=t-1,w=double(weights[i])*units.gamma,lg=log(t);
 T p=-w*units.dhat*(2*y*lg+y*y/t),k=-w*(2*lg+4*y/t-y*y/(t*t)),normal[3];
 for(int j=0;j<3;j++)normal[j]=v[j]/r;
 if constexpr(!Tangent)en[i]=-w*units.dhat*units.dhat*y*y*lg;
 for(int j=0;j<3;j++){
  if constexpr(!Tangent)force[3*i+j]=p*normal[j];
  for(int a=0;a<3;a++){
   if constexpr(!Tangent){}
   else for(int b=0;b<3;b++)for(int l=0;l<3;l++)atomicAdd(K+9*slots[i*9+3*a+b]+3*j+l,bary[3*i+a]*bary[3*i+b]*k*normal[j]*normal[l]);
  }
 }
}
