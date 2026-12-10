#include <cuda_runtime.h>
#include <cstddef>
#include "tactile_sim/g1_pair.hpp"

extern "C" cudaError_t pair_step(const tactile::PairedGraphSession *p, const void *pose, void *result,
                                  int hall, cudaEvent_t *stages, cudaEvent_t *done) {
    if (!p || !pose || !result || !stages || !done) return cudaErrorInvalidValue;
    #define CUDA_TRY(expr) do { auto rc=(expr); if (rc!=cudaSuccess) return rc; } while (0)
    CUDA_TRY(cudaEventRecord(stages[0],p->main));
    CUDA_TRY(cudaMemcpyAsync(p->pose_device,pose,24*sizeof(float),cudaMemcpyHostToDevice,p->main));
    CUDA_TRY(cudaEventRecord(stages[1],p->main));
    for (int foot=0;foot<2;++foot) {
        CUDA_TRY(cudaStreamWaitEvent(p->feet[foot],stages[1]));
        CUDA_TRY(cudaGraphLaunch(p->support[foot],p->feet[foot]));
        if (hall) CUDA_TRY(cudaGraphLaunch(p->hall[foot],p->feet[foot]));
        CUDA_TRY(cudaEventRecord(done[foot],p->feet[foot]));
    }
    for (int foot=0;foot<2;++foot) CUDA_TRY(cudaStreamWaitEvent(p->main,done[foot]));
    CUDA_TRY(cudaEventRecord(stages[2],p->main));
    CUDA_TRY(cudaMemcpyAsync(result,p->result_device,(hall?710:38)*sizeof(double),cudaMemcpyDeviceToHost,p->main));
    CUDA_TRY(cudaEventRecord(stages[3],p->main));
    return cudaEventSynchronize(stages[3]);
    #undef CUDA_TRY
}

// Capture the precompiled G1 kernels from this library into the caller's stream.
extern "C" cudaError_t tactile_g1_capture_kernel(const void* kernel, unsigned grid,
        unsigned block, void** args, size_t shared, cudaStream_t stream) {
    if (!kernel || !grid || !block || !args) return cudaErrorInvalidValue;
    return cudaLaunchKernel(kernel, dim3(grid), dim3(block), args, shared, stream);
}
extern "C" cudaError_t tactile_g1_dynamic_shared(const void* kernel, int bytes) {
    return cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
}

extern "C" cudaError_t tactile_g1_cooperative_kernel(const void* kernel,unsigned grid,
 unsigned block,void** args,size_t shared,cudaStream_t stream){
 int dev=0,sm=0,resident=0;
 auto err=cudaGetDevice(&dev);if(err!=cudaSuccess)return err;
 err=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev);if(err!=cudaSuccess)return err;
 err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,block,shared);if(err!=cudaSuccess)return err;
 if(!resident || !grid)return cudaErrorInvalidConfiguration;
 unsigned max_grid=static_cast<unsigned>(sm*resident);
 return cudaLaunchCooperativeKernel(kernel,dim3(grid<max_grid?grid:max_grid),dim3(block),args,shared,stream);
}
