#pragma once
#include "mesh_target_build.h"
#include "cpp/contact/mesh_context.cuh"
#include <cuda_runtime.h>
#include <memory>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace tactile { namespace mesh {
struct DeviceOwner {
 MeshView view;BuildReport report;std::vector<void*> memory;
 template<class T>T* allocate(size_t count){
  T* p=nullptr;auto e=cudaMalloc(&p,count*sizeof(T));
  if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));memory.push_back(p);return p;
 }
 template<class T>const T* copy(const std::vector<T>& src){
  T* p=allocate<T>(src.size());auto e=cudaMemcpy(p,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice);
  if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));return p;
 }
 explicit DeviceOwner(const HostMesh& h){
  try{
   report=h.report;view=h.view();view.vertices=copy(h.vertices);view.triangles=copy(h.triangles);
   view.nodes=copy(h.nodes);view.order=copy(h.order);view.face_normal=copy(h.face_normal);
   view.edge_normal=copy(h.edge_normal);view.vertex_normal=copy(h.vertex_normal);
   view.edge_other_vertex=copy(h.edge_other_vertex);view.edge_key=copy(h.edge_key);
   view.vertex_offsets=copy(h.vertex_offsets);view.vertex_neighbors=copy(h.vertex_neighbors);view.face_patch=copy(h.face_patch);view.vertex_flat=copy(h.vertex_flat);
   if(!h.support_normal.empty()){view.support_normal=copy(h.support_normal);view.support_offset=copy(h.support_offset);}
  }catch(...){for(void* p:memory)cudaFree(p);throw;}
 }
 ~DeviceOwner(){for(void* p:memory)cudaFree(p);}
 DeviceOwner(const DeviceOwner&)=delete;DeviceOwner& operator=(const DeviceOwner&)=delete;
};
struct ContextOwner {
 std::shared_ptr<DeviceOwner> geometry;DeviceContext host,*device=nullptr;std::vector<void*> memory;
 template<class T>T* allocate(size_t count){
  T* p=nullptr;auto e=cudaMalloc(&p,count*sizeof(T));if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
  memory.push_back(p);return p;
 }
 ContextOwner(std::shared_ptr<DeviceOwner> g,int faces,bool cap=true):geometry(std::move(g)){
  try{
   host.mesh=geometry->view;host.face_count=faces;host.cap_curvature=cap;
   host.linear_scan=std::getenv("TACTILE_MESH_LINEAR_SCAN") && std::string(std::getenv("TACTILE_MESH_LINEAR_SCAN"))=="1";
   host.faces=allocate<FaceCache>(faces);
   if(cudaMemset(host.faces,0,faces*sizeof(FaceCache))!=cudaSuccess)throw std::runtime_error("mesh cache initialization failed");host.candidate_capacity=geometry->view.nf;
   host.candidates=allocate<int>(size_t(faces)*host.candidate_capacity);
   host.failure=allocate<int>(faces);
   host.pair_stats=allocate<int>(3*faces);
   if(cudaMemset(host.pair_stats,0,3*faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("mesh pair diagnostic initialization failed");
   if(cudaMemset(host.failure,0,faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("mesh failure initialization failed");
   device=allocate<DeviceContext>(1);
   auto e=cudaMemcpy(device,&host,sizeof(host),cudaMemcpyHostToDevice);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
   auto address=reinterpret_cast<unsigned long long>(device);
   if(!(address<(1ull<<53)))throw std::runtime_error("mesh handle exceeds exact Shape.half representation");
  }catch(...){for(void* p:memory)cudaFree(p);throw;}
 }
 ~ContextOwner(){for(void* p:memory)cudaFree(p);}
 double handle()const{return double(reinterpret_cast<unsigned long long>(device));}
};
} }

