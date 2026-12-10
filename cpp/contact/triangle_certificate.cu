__device__ double dp(double3 a,double3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double3 minusv(double3 a,double3 b){return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ double3 crossv(double3 a,double3 b){return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
extern "C" __global__ void triangle_check(int n,const int*ids,const double*ref,const double*q,const double*c,double*gap,const double* rad,UnitConstants units,int enabled) {
 const double radius=*rad;
 if(!enabled)return;
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 double3 x[3];for(int k=0;k<3;k++){int id=ids[3*i+k];const double*v=ref+3*id,*u=q+3*id;
 x[k]=make_double3(v[0]+u[0]-c[0],v[1]+u[1]-c[1],v[2]+u[2]-c[2]);}
 for(auto a:x) if(!isfinite(a.x)||!isfinite(a.y)||!isfinite(a.z)){gap[i]=NAN;return;}
 double3 normal=crossv(minusv(x[1],x[0]),minusv(x[2],x[0]));double best=INFINITY;bool inside=true;
 for(int k=0;k<3;k++){double3 a=x[k],v=minusv(x[(k+1)%3],a);double t=fmin(1.,fmax(0.,-dp(a,v)/fmax(1.e-35*units.area,dp(v,v))));double3 h=make_double3(a.x+t*v.x,a.y+t*v.y,a.z+t*v.z);best=fmin(best,dp(h,h));inside=inside&&dp(crossv(v,a),normal)<=0.;}
 if(inside && dp(normal,normal)>1.e-30*units.area*units.area){double t=dp(normal,x[0]);best=fmin(best,t*t/fmax(1.e-40*units.area*units.area,dp(normal,normal)));}
 gap[i]=sqrt(fmax(best,0.))-radius;
}
