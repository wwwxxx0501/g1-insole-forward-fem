#pragma once
#include "unified/cpp/magnetics/film_view.cuh"
using tactile::FilmDipoleView;
using tactile::RelativePose;
// Bootstrap supplies per-data GPU allocations. No device pointer is shared by two mjData.
struct HallBindings {
 int nt;
 const float3* X; const int4* tet; const float *grad,*volume,*rule; const float3* sensors;
 float3 *u,*locations,*moments,*scratch_self,*scratch_other,*out;
 int* invalid; cudaEvent_t ready;
};
extern "C" cudaError_t emit_film(int,const float3*,const int4*,const float*,const float*,const float*,const float3*,float,float,float,int,float3*,float3*,int*,cudaStream_t);
extern "C" cudaError_t emit_film_source(int,const float3*,const int4*,const float*,const float*,const float*,const float3*,tactile::FilmSource,float3*,float3*,int*,cudaStream_t);
extern "C" cudaError_t paired_readout(FilmDipoleView,FilmDipoleView,RelativePose,RelativePose,const float3*,int,float3*,float3*,float3*,cudaStream_t);
__global__ void hall_cast(int n,const double* x,float* y){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<n)y[j]=static_cast<float>(x[j]);
}

