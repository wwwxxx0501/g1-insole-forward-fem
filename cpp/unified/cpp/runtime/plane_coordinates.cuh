#pragma once
namespace graph_search {
// Search in the monotone normal coordinate d-p(d)/k on plane contact.
// Only trial positions change. The production residual, witness, history and
// actual straight segment from the last iterate retain their usual checks.
__device__ float plane_pressure(float d,float dh){
 if(d>=dh)return 0.f;
 float t=d/dh,y=t-1.f;
 return 1000.f*dh*(2.f*y*logf(t)+y*y/t);
}
__device__ float normal_increment(float d,float dn,float dh,float k){
   float t=fminf(1.f,d/dh),y=t-1.f;
   float stiffness=-1000.f*(2.f*logf(t)+4.f*y/t-y*y/(t*t));
   float target=d-plane_pressure(d,dh)/k+(1.f+stiffness/k)*dn;
   float adjusted=target;
   if(target<dh){
    float lo=0.f,hi=dh;
    for(int j=0;j<22;++j){
     float mid=.5f*(lo+hi);
     if(mid-plane_pressure(mid,dh)/k<target)lo=mid;else hi=mid;
    }
    adjusted=.5f*(lo+hi);
   }
   return fminf(2.f*fabsf(dn),fmaxf(-2.f*fabsf(dn),adjusted-d));
}
// Shared by device-conditional and exception-path line searches.
__device__ inline void plane_trial_node(int i,Layout a,const float* dx,float alpha,double* out,float k){
 int node=a.free_id[i],surf=a.surface_of_free[i];
 float move[3];for(int j=0;j<3;++j)move[j]=alpha*dx[3*i+j];
 if(surf>=0){
  // Offline witnesses do not populate compact FP32 samples. Compute their
  // current gap in their original FP64 coordinate system.
  double gap=0.;
  if(!a.fast_witness)for(int j=0;j<3;++j)gap=fma(a.pose[6+j],(a.X[3*node+j]-a.pose[9+j])+a.u[3*node+j],gap);
  float d=a.fast_witness?a.plane_samples[28*surf+26]:float(gap),dn=0.f,n[3],dh=float(a.dh_mm);
  for(int j=0;j<3;++j){
   n[j]=float(a.pose[6+j]);
   if(a.fast_witness)d=fmaf(n[j],float(a.u[3*node+j]-a.previous[3*node+j]),d);
   dn=fmaf(n[j],move[j],dn);
  }
  if(d>0.f && dn!=0.f && fminf(d,d+dn)<dh){
   float displacement=normal_increment(d,dn,dh,k);
   for(int j=0;j<3;++j)move[j]=fmaf(n[j],displacement-dn,move[j]);
  }
 }
 for(int j=0;j<3;++j)out[3*node+j]=a.u[3*node+j]+double(move[j]);
}

__global__ void plane_host_trial(Layout a,const float* dx,float alpha,double* out,float k){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<a.nf)plane_trial_node(i,a,dx,alpha,out,k);
}
__global__ void max_move(int n,const double* u,const double* v,double* maximum){
 double d=0.;
 for(int i=blockIdx.x*128+threadIdx.x;i<n;i+=gridDim.x*128)d=fmax(d,fabs(v[i]-u[i]));
 for(int j=16;j;j/=2)d=fmax(d,__shfl_down_sync(0xffffffff,d,j));
 if(!(threadIdx.x%32))atomicMax(reinterpret_cast<unsigned long long*>(maximum),__double_as_longlong(d));
}
}
