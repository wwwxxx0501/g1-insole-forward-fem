#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace tactile_graph {
inline void require(CUresult result) {
 if(result==CUDA_SUCCESS)return;
 const char *name=nullptr;
 cuGetErrorName(result,&name);
 throw std::runtime_error(std::string("building CUDA graph leaf: ")+(name?name:"unknown driver error"));
}

// The 620.70.06 driver can segfault instantiating child graphs inside nested
// conditionals on sm_120. Inline the original single-stream capture in order.
// Keep attributes (including cooperative launches) and immutable cuDSS copies.
inline cudaGraphNode_t append(cudaGraph_t graph,cudaGraphNode_t last,cudaGraph_t source) {
 CUdevice dev;
 int major=0,minor=0;
 require(cuCtxGetDevice(&dev));
 require(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev));
 require(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev));
 CUgraphNode node{};
 if(major!=12 || minor!=0){
  require(cuGraphAddChildGraphNode(&node,graph,last?&last:nullptr,last?1:0,source));
  return node;
 }
 CUcontext ctx{};
 require(cuCtxGetCurrent(&ctx));
 size_t size=0,roots=0;
 require(cuGraphGetNodes(source,nullptr,&size));
 if(!size){
  // A disabled optional phase can record no operations.
  require(cuGraphAddEmptyNode(&node,graph,last?&last:nullptr,last?1:0));
  return node;
 }
 require(cuGraphGetRootNodes(source,nullptr,&roots));
 if(roots!=1)throw std::runtime_error("expected one CUDA graph leaf root");
 require(cuGraphGetRootNodes(source,&node,&roots));
 while(node){
  CUgraphNodeType type;
  require(cuGraphNodeGetType(node,&type));
  CUgraphNode out{};
  auto deps=last?&last:nullptr;
  size_t count=last?1:0;
  if(type==CU_GRAPH_NODE_TYPE_KERNEL){
   CUDA_KERNEL_NODE_PARAMS p{};
   require(cuGraphKernelNodeGetParams(node,&p));
   require(cuGraphAddKernelNode(&out,graph,deps,count,&p));
   require(cuGraphKernelNodeCopyAttributes(out,node));
  }else if(type==CU_GRAPH_NODE_TYPE_MEMSET){
   CUDA_MEMSET_NODE_PARAMS p{};
   require(cuGraphMemsetNodeGetParams(node,&p));
   require(cuGraphAddMemsetNode(&out,graph,deps,count,&p,ctx));
  }else if(type==CU_GRAPH_NODE_TYPE_MEMCPY){
   CUDA_MEMCPY3D p{};
   require(cuGraphMemcpyNodeGetParams(node,&p));
   require(cuGraphAddMemcpyNode(&out,graph,deps,count,&p,ctx));
  }else if(type==CU_GRAPH_NODE_TYPE_EMPTY){
   require(cuGraphAddEmptyNode(&out,graph,deps,count));
  }else throw std::runtime_error("unsupported graph leaf node "+std::to_string(int(type)));
  last=out;
  --size;
  size_t children=0;
  require(cuGraphNodeGetDependentNodes(node,nullptr,&children));
  if(children>1)throw std::runtime_error("expected a single-stream CUDA graph leaf");
  CUgraphNode next{};
  if(children)require(cuGraphNodeGetDependentNodes(node,&next,&children));
  node=next;
 }
 if(size)throw std::runtime_error("incomplete CUDA graph leaf");
 return last;
}
}
