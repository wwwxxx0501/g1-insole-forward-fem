// A private cuDSS handler owns complete CUDA allocations. During capture it
// reuses only allocations first requested during symbolic/numeric warm-up.
#include <cuda_runtime_api.h>
#include <cudss.h>
#include <cstdio>
#include <new>
#include <vector>
#include <mutex>
struct FactorPool {
 struct Block {void* ptr;size_t bytes;bool in_use;};
 std::vector<Block> blocks;
 std::mutex mutex;
 size_t capacity{},allocated{};
 ~FactorPool(){for(const auto& block:blocks)cudaFree(block.ptr);}
};
static int allocate(void* context,void** out,size_t bytes,cudaStream_t stream){
 auto& pool=*static_cast<FactorPool*>(context);
 std::lock_guard<std::mutex> guard(pool.mutex);
 *out=nullptr;
 if(!bytes)return 0;
 size_t best=pool.blocks.size();
 for(size_t i=0;i<pool.blocks.size();++i){
  const auto& block=pool.blocks[i];
  if(!block.in_use && block.bytes>=bytes && (best==pool.blocks.size() || block.bytes<pool.blocks[best].bytes))best=i;
 }
 if(best<pool.blocks.size()){
  auto& block=pool.blocks[best];block.in_use=true;*out=block.ptr;return 0;
 }
 cudaStreamCaptureStatus status{};
 if(cudaStreamIsCapturing(stream,&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone || bytes>pool.capacity-pool.allocated){
  std::fprintf(stderr,"cuDSS workspace unavailable: request=%zu allocated=%zu capture=%d\n",bytes,pool.allocated,int(status));return 1;
 }
 if(cudaMalloc(out,bytes)!=cudaSuccess)return 1;
 pool.blocks.push_back({*out,bytes,true});pool.allocated+=bytes;return 0;
}
static int release(void* context,void* ptr,size_t,cudaStream_t){
 if(!ptr)return 0;
 auto& pool=*static_cast<FactorPool*>(context);std::lock_guard<std::mutex> guard(pool.mutex);
 for(auto& block:pool.blocks)if(block.ptr==ptr && block.in_use){block.in_use=false;return 0;}
 return 1;
}
extern "C" void* tactile_bind_factor_pool(cudssHandle_t handle,size_t bytes){
 auto* pool=new(std::nothrow) FactorPool;if(!pool)return nullptr;pool->capacity=bytes;
 cudssDeviceMemHandler_t handler{};handler.ctx=pool;handler.device_alloc=allocate;handler.device_free=release;
 std::snprintf(handler.name,sizeof(handler.name),"tactile_private_workspace");
 if(cudssSetDeviceMemHandler(handle,&handler)!=CUDSS_STATUS_SUCCESS){delete pool;return nullptr;}return pool;
}
extern "C" void tactile_release_factor_pool(void* pool){delete static_cast<FactorPool*>(pool);}
extern "C" int tactile_factor_pool_config(cudssConfig_t config){
 int enabled=0;return int(cudssConfigSet(config,CUDSS_CONFIG_USE_CUDA_REGISTER_MEMORY,&enabled,sizeof(enabled)));
}
