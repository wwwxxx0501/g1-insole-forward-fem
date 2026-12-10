#include "film_view.cuh"
using namespace tactile;
extern "C" __global__ void film_sources(int,const float3*,const int4*,const float*,const float*,const float*,const float3*,FilmSource,float3*,float3*,int*);
extern "C" cudaError_t emit_film_source(int n,const float3* X,const int4* T,const float* G,const float* V,const float* rule,const float3* U,FilmSource source,float3* loc,float3* mom,int* invalid,cudaStream_t stream){
 film_sources<<<(n+127)/128,128,0,stream>>>(n,X,T,G,V,rule,U,source,loc,mom,invalid);
 return cudaGetLastError();
}

extern "C" cudaError_t emit_film(int n,const float3* X,const int4* T,const float* G,const float* V,const float* rule,const float3* U,float period,float Br,float phase,int law,float3* loc,float3* mom,int* invalid,cudaStream_t stream){
 FilmSource src{period,1.f,0.f,phase,{Br,0.f,0.f,Br,0.f,0.f},law};
 return emit_film_source(n,X,T,G,V,rule,U,src,loc,mom,invalid,stream);
}
