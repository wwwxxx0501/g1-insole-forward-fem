#include <initializer_list>
#include "film_view.cuh"
using namespace tactile;
__device__ float3 add3(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 mul3(float s,float3 a){return make_float3(s*a.x,s*a.y,s*a.z);}
__device__ float inner(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 transform(const float* m,float3 a){
 return make_float3(m[0]*a.x+m[1]*a.y+m[2]*a.z,m[3]*a.x+m[4]*a.y+m[5]*a.z,m[6]*a.x+m[7]*a.y+m[8]*a.z);
}
__device__ float det_cof(const float* F,float* C){
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){
  int a=(i+1)%3,b=(i+2)%3,c=(j+1)%3,d=(j+2)%3;
  C[3*i+j]=F[a*3+c]*F[b*3+d]-F[a*3+d]*F[b*3+c];
 }
 return F[0]*C[0]+F[1]*C[1]+F[2]*C[2];
}
// Per-tet orientation and F are shared by all 14 source points.
extern "C" __global__ void film_sources(int n,const float3* X,const int4* T,const float* G,const float* V,
 const float* rule,const float3* U,FilmSource source,float3* locations,float3* moments,int* invalid){
 int e=blockDim.x*blockIdx.x+threadIdx.x;if(e>=n)return;
 int4 el=T[e];int ids[4]={el.x,el.y,el.z,el.w};float F[9]={1,0,0,0,1,0,0,0,1},C[9];
 float3 x[4],u[4];for(int a=0;a<4;a++){x[a]=X[ids[a]];u[a]=U[ids[a]];for(int j=0;j<3;j++){
  float g=G[12*e+a*3+j];F[j]+=u[a].x*g;F[3+j]+=u[a].y*g;F[6+j]+=u[a].z*g;}}
 float J=det_cof(F,C);if(!(J>0)){atomicExch(invalid,1);return;}
 if(source.polar_rotation){
  for(int it=0;it<12;it++){float delta=0;J=det_cof(F,C);if(!(J>0)){atomicExch(invalid,1);return;}
   for(int j=0;j<9;j++){float h=.5f*(C[j]/J-F[j]);F[j]+=h;delta=fmaxf(delta,fabsf(h));}
   if(delta<1e-6f)break;
   if(it==11){atomicExch(invalid,1);return;}
  }
 }
 for(int k=0;k<14;k++){const float* w=rule+5*k;float3 ref={},def={};
  for(int a=0;a<4;a++){ref=add3(ref,mul3(w[a],x[a]));def=add3(def,mul3(w[a],add3(x[a],u[a])));}
  float sn,cs;sincosf(6.283185307179586f*(ref.x*source.direction_x+ref.y*source.direction_y)/source.period_mm+source.phase_rad,&sn,&cs);
  const auto* a=source.amplitudes_T;
  float along=fmaf(sn,a[0],cs*a[1]), normal=fmaf(sn,a[2],cs*a[3]), transverse=fmaf(sn,a[4],cs*a[5]);
  float3 reference=make_float3(along*source.direction_x-transverse*source.direction_y,
                               along*source.direction_y+transverse*source.direction_x,normal);
  float scale=V[e]*w[4]*1e6f/12.56637061435917f;
  int i=14*e+k;locations[i]=def;moments[i]=mul3(scale,transform(F,reference));
 }
}
__device__ inline float3 field_at(int idx,FilmDipoleView film,const RelativePose& pose,float3 sensor){
 if(idx>=film.count)return {};
 float3 r=add3(sensor,mul3(-1.f,transform(pose.r,film.centers_mm[idx])));
 r.x-=pose.t_mm[0];r.y-=pose.t_mm[1];r.z-=pose.t_mm[2];
 float3 m=transform(pose.r,film.moments_uT_mm3[idx]);
 float inv=rsqrtf(inner(r,r)),k=3.f*inner(m,r)*inv*inv;
 return mul3(inv*inv*inv,add3(mul3(k,r),mul3(-1.f,m)));
}
template<bool paired>
__global__ void field_tiles(FilmDipoleView a,FilmDipoleView b,const float3* sensors,RelativePose x,RelativePose y,float3* pa,float3* pb){
 int chip=blockIdx.y,t=threadIdx.x,idx=128*blockIdx.x+t;
 __shared__ float3 work_a[128],work_b[paired?128:1];
 work_a[t]=field_at(idx,a,x,sensors[chip]);
 if constexpr(paired)work_b[t]=field_at(idx,b,y,sensors[chip]);
 __syncthreads();
 for(int stride=64;stride;stride/=2){
  if(t<stride){
   work_a[t]=add3(work_a[t],work_a[t+stride]);
   if constexpr(paired)work_b[t]=add3(work_b[t],work_b[t+stride]);
  }
  __syncthreads();
 }
 if(t==0){
  int na=(a.count+127)/128;
  if(blockIdx.x<na)pa[chip*na+blockIdx.x]=work_a[0];
  if constexpr(paired){int nb=(b.count+127)/128;if(blockIdx.x<nb)pb[chip*nb+blockIdx.x]=work_b[0];}
 }
}
extern "C" __global__ void pair_sum(int a_count,int b_count,const float3* a,const float3* b,float3* out_T){
 int c=blockIdx.x;float3 v={};
 for(int i=threadIdx.x;i<a_count;i+=128)v=add3(v,a[c*a_count+i]);
 for(int i=threadIdx.x;i<b_count;i+=128)v=add3(v,b[c*b_count+i]);
 __shared__ float3 w[128];w[threadIdx.x]=v;__syncthreads();
 for(int stride=64;stride;stride/=2){if(threadIdx.x<stride)w[threadIdx.x]=add3(w[threadIdx.x],w[threadIdx.x+stride]);__syncthreads();}
 if(!threadIdx.x)out_T[c]=mul3(1e-6f,w[0]);
}
extern "C" cudaError_t paired_readout(FilmDipoleView a,FilmDipoleView b,RelativePose x,RelativePose y,
 const float3* sensors,int receivers,float3* scratch_a,float3* scratch_b,float3* output_T,cudaStream_t stream){
 if(receivers<=0||a.count<=0||b.count<=0)return cudaErrorInvalidValue;
 for(cudaEvent_t e:{a.ready,b.ready})if(e){auto s=cudaStreamWaitEvent(stream,e,0);if(s!=cudaSuccess)return s;}
 int na=(a.count+127)/128,nb=(b.count+127)/128;
 field_tiles<true><<<dim3(na>nb?na:nb,receivers),128,0,stream>>>(a,b,sensors,x,y,scratch_a,scratch_b);
 pair_sum<<<receivers,128,0,stream>>>(na,nb,scratch_a,scratch_b,output_T);
 return cudaGetLastError();
}


extern "C" cudaError_t single_readout(FilmDipoleView a,RelativePose pose,const float3* sensors,int receivers,float3* scratch,float3* out,cudaStream_t s){
 if(a.count<=0 || receivers<=0)return cudaErrorInvalidValue;
 cudaError_t status=cudaStreamWaitEvent(s,a.ready,0);if(status!=cudaSuccess)return status;
 int blocks=(a.count+127)/128;
 field_tiles<false><<<dim3(blocks,receivers),128,0,s>>>(a,{},sensors,pose,{},scratch,nullptr);
 pair_sum<<<receivers,128,0,s>>>(blocks,0,scratch,nullptr,out);
 return cudaGetLastError();
}

__device__ inline float3 dipole_field(float3 r,float3 m){
 float h=rsqrtf(inner(r,r));float k=3.f*inner(m,r)*h*h;
 return mul3(h*h*h,add3(mul3(k,r),mul3(-1.f,m)));
}
// A single block loads each 128-source tile once, then its warps serve
// nearby sensors. The emitted moments already use the configured F or R law.
__global__ void tile_readout(tactile::LocalHall bin,const float3* pos,const float3* moment,
                             const float3* sensors,float3* out){
 __shared__ float3 x[128],m[128],x0[128],m0[128];
 int tile=blockIdx.x,t=threadIdx.x,count=bin.size[tile];
 if(t<count){int i=bin.order[bin.start[tile]+t];x[t]=pos[i];m[t]=moment[i];x0[t]=bin.rest[i];m0[t]=bin.rest_moment[i];}
 __syncthreads();
 for(int h=bin.ptr[tile]+(t>>5);h<bin.ptr[tile+1];h+=4){
  int chip=bin.chips[h];auto center=sensors[chip];float3 total{};
  for(int j=t&31;j<count;j+=32){
   auto r0=add3(center,mul3(-1.f,x0[j]));if(inner(r0,r0)>1600.f)continue;
   auto r=add3(center,mul3(-1.f,x[j]));
   total=add3(total,add3(dipole_field(r,m[j]),mul3(-1.f,dipole_field(r0,m0[j]))));
  }
  for(int n=16;n;n/=2){total.x+=__shfl_down_sync(~0u,total.x,n);total.y+=__shfl_down_sync(~0u,total.y,n);total.z+=__shfl_down_sync(~0u,total.z,n);}
  if(!(t&31) && bin.partials)bin.partials[h]=mul3(1.e-6f,total);
  else if(!(t&31)){atomicAdd(&out[chip].x,1.e-6f*total.x);atomicAdd(&out[chip].y,1.e-6f*total.y);atomicAdd(&out[chip].z,1.e-6f*total.z);}
 }
}
__global__ void gather_hall_tiles(tactile::LocalHall bin,int n,float3* out){
 int chip=blockIdx.x*blockDim.x+threadIdx.x;
 if(chip>=n)return;
 float3 sum=bin.baseline_T[chip];
 for(int j=bin.chip_offsets[chip];j<bin.chip_offsets[chip+1];++j)
  sum=add3(sum,bin.partials[bin.chip_entries[j]]);
 out[chip]=sum;
}
extern "C" cudaError_t local_readout(tactile::LocalHall bin,FilmDipoleView a,const float3* sensors,int n,float3* out,cudaStream_t s){
 if(!bin.partials){auto rc=cudaMemcpyAsync(out,bin.baseline_T,n*sizeof(float3),cudaMemcpyDeviceToDevice,s);if(rc!=cudaSuccess)return rc;}
 tile_readout<<<bin.tiles,128,0,s>>>(bin,a.centers_mm,a.moments_uT_mm3,sensors,out);
 if(bin.partials)gather_hall_tiles<<<(n+127)/128,128,0,s>>>(bin,n,out);
 return cudaGetLastError();
}
