#include "graph_leaf.cuh"
#include <cstdio>
#include <cuda_runtime_api.h>
extern "C" int tactile_mg_make_handle(cudaStream_t s,cudaGraphConditionalHandle *h){
 cudaStreamCaptureStatus st;cudaGraph_t g;auto rv=cudaStreamGetCaptureInfo_v3(s,&st,nullptr,&g,nullptr,nullptr,nullptr);return rv?rv:cudaGraphConditionalHandleCreate(h,g,0,0);
}
extern "C" int tactile_mg_begin_body(cudaStream_t parent,cudaStream_t child,cudaGraphConditionalHandle h,int loop,cudaGraph_t* created){
 cudaStreamCaptureStatus st;cudaGraph_t g;const cudaGraphNode_t *deps;size_t n;const cudaGraphEdgeData *edges;
 auto rv=cudaStreamGetCaptureInfo_v3(parent,&st,nullptr,&g,&deps,&edges,&n);if(rv)return rv;
 cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=h;p.conditional.type=loop?cudaGraphCondTypeWhile:cudaGraphCondTypeIf;p.conditional.size=1;
 cudaGraphNode_t node;rv=cudaGraphAddNode(&node,g,deps,n,&p);if(rv)return rv;
 rv=cudaStreamUpdateCaptureDependencies(parent,&node,1,cudaStreamSetCaptureDependencies);if(rv)return rv;
 if(!created)return cudaErrorInvalidValue;
 *created=p.conditional.phGraph_out[0];
 return cudaStreamBeginCaptureToGraph(child,p.conditional.phGraph_out[0],nullptr,nullptr,0,cudaStreamCaptureModeRelaxed);
}
extern "C" int tactile_mg_end_body(cudaStream_t child){cudaGraph_t out;return cudaStreamEndCapture(child,&out);}

extern "C" int tactile_mg_add_leaf(cudaStream_t stream,cudaGraph_t leaf){
 cudaStreamCaptureStatus status;cudaGraph_t parent=nullptr;const cudaGraphNode_t *deps=nullptr;size_t n=0;const cudaGraphEdgeData *edges=nullptr;
 auto rc=cudaStreamGetCaptureInfo_v3(stream,&status,nullptr,&parent,&deps,&edges,&n);if(rc)return rc;
 if(n>1)return cudaErrorInvalidValue;
 cudaGraphNode_t node;
 try{node=tactile_graph::append(parent,n?deps[0]:nullptr,leaf);}
 catch(const std::exception& error){
  std::fprintf(stderr,"MG graph: %s\n",error.what());
  return cudaErrorInvalidValue;
 }
 return cudaStreamUpdateCaptureDependencies(stream,&node,1,cudaStreamSetCaptureDependencies);
}
extern "C" __global__ void tactile_mg_predicate(cudaGraphConditionalHandle h, const int* live) {
    cudaGraphSetConditional(h, *live);
}
extern "C" int tactile_mg_launch_predicate(cudaGraphConditionalHandle h, const int* live, cudaStream_t stream) {
    tactile_mg_predicate<<<1,1,0,stream>>>(h, live);
    return cudaGetLastError();
}

#include <vector>
#include <cuda.h>
struct GraphCounts {int nodes,host,memcpy_nodes,conditional,child;};
static CUresult count_graph(CUgraph graph,GraphCounts& totals){
 size_t n=0;
 auto rc=cuGraphGetNodes(graph,nullptr,&n);
 if(rc!=CUDA_SUCCESS)return rc;
 std::vector<CUgraphNode> nodes(n);
 if(n && (rc=cuGraphGetNodes(graph,nodes.data(),&n))!=CUDA_SUCCESS)return rc;
 for(auto node:nodes){
  CUgraphNodeType type;
  if((rc=cuGraphNodeGetType(node,&type))!=CUDA_SUCCESS)return rc;
  ++totals.nodes;
  if(type==CU_GRAPH_NODE_TYPE_HOST)++totals.host;
  if(type==CU_GRAPH_NODE_TYPE_MEMCPY)++totals.memcpy_nodes;
  if(type==CU_GRAPH_NODE_TYPE_GRAPH){
   CUgraph child;
   if((rc=cuGraphChildGraphNodeGetGraph(node,&child))!=CUDA_SUCCESS)return rc;
   ++totals.child;
   if((rc=count_graph(child,totals))!=CUDA_SUCCESS)return rc;
  }
  if(type==CU_GRAPH_NODE_TYPE_CONDITIONAL)++totals.conditional;
 }
 return CUDA_SUCCESS;
}
extern "C" int tactile_mg_audit(cudaGraph_t graph,GraphCounts* out){
 if(!out || !graph)return cudaErrorInvalidValue;
 *out={};return count_graph(graph,*out);
}
