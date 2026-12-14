#pragma once
#include "mesh_target_build.h"
#include "cpp/contact/mesh_context.cuh"
#include <cuda_runtime.h>
#include <memory>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <map>
#include <algorithm>
#include <limits>
namespace tactile { namespace mesh {
struct DeviceOwner {
 MeshView view;BuildReport report;std::vector<double> tri_area,vertex_area,edge_area;std::vector<void*> memory;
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
   report=h.report;view=h.view();
   tri_area.resize(h.triangles.size());vertex_area.assign(h.vertices.size(),INFINITY);edge_area.assign(view.edge_count,INFINITY);
   for(size_t f=0;f<h.triangles.size();++f){auto t=h.triangles[f];double area=.5*length(cross(sub(h.vertices[t.v[1]],h.vertices[t.v[0]]),sub(h.vertices[t.v[2]],h.vertices[t.v[0]])));tri_area[f]=area;for(int k=0;k<3;k++){vertex_area[t.v[k]]=std::min(vertex_area[t.v[k]],area);int e=h.edge_key[3*f+k];edge_area[e]=std::min(edge_area[e],area);}}
view.vertices=copy(h.vertices);view.triangles=copy(h.triangles);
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
 ContextOwner(std::shared_ptr<DeviceOwner> g,int faces,bool cap=true,const int* skin_tri=nullptr,bool projected_face_gap=false):geometry(std::move(g)){
  host.projected_face_gap=projected_face_gap;
  try{
   host.mesh=geometry->view;host.face_count=faces;host.cap_curvature=cap;
   host.linear_scan=std::getenv("TACTILE_MESH_LINEAR_SCAN") && std::string(std::getenv("TACTILE_MESH_LINEAR_SCAN"))=="1";
   host.faces=allocate<FaceCache>(faces);
   if(cudaMemset(host.faces,0,faces*sizeof(FaceCache))!=cudaSuccess)throw std::runtime_error("mesh cache initialization failed");host.candidate_capacity=geometry->view.nf;
   host.candidates=allocate<int>(size_t(faces)*host.candidate_capacity);
   host.first_overflow=allocate<unsigned long long>(1);
   if(cudaMemset(host.first_overflow,0xff,sizeof(unsigned long long))!=cudaSuccess)throw std::runtime_error("mesh overflow latch allocation failed");
   host.failure=allocate<int>(faces);
   host.pair_stats=allocate<int>(3*faces);
   if(cudaMemset(host.pair_stats,0,3*faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("mesh pair diagnostic initialization failed");
   if(cudaMemset(host.failure,0,faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("mesh failure initialization failed");
   host.pure_ipc=std::getenv("TACTILE_MESH_PURE_IPC") && std::string(std::getenv("TACTILE_MESH_PURE_IPC"))=="1";
   host.exact_ipc=host.pure_ipc || std::getenv("TACTILE_MESH_EXACT_IPC") && std::string(std::getenv("TACTILE_MESH_EXACT_IPC"))=="1";
   if(host.pure_ipc){
    host.pure_large_count=allocate<int>(1);if(cudaMemset(host.pure_large_count,0,sizeof(int))!=cudaSuccess)throw std::runtime_error("pure overflow count");
    host.pure_large_faces=allocate<int>(faces);if(cudaMemset(host.pure_large_faces,0,faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("pure residual overflow flags");
    auto coefficient=[](const char*key,double fallback){double value=std::getenv(key)?std::stod(std::getenv(key)):fallback;if(!(value>0.)||!std::isfinite(value))throw std::runtime_error("invalid pure IPC coefficient");return value;};
    host.c_fv=coefficient("TACTILE_PURE_C_FV",.5);host.c_vf=coefficient("TACTILE_PURE_C_VF",.5);host.c_ee=coefficient("TACTILE_PURE_C_EE",.35);
    host.pure_edge_areas=allocate<double>(size_t(faces)*PureMaxPerFace);
    host.pure_counts=allocate<int>(3ull*faces);if(cudaMemset(host.pure_counts,0,3ull*faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("pure scratch initialization");
    host.pure_vertices=allocate<int>(size_t(faces)*PureMaxPerFace);
    host.pure_edges=allocate<unsigned long long>(size_t(faces)*PureMaxPerFace);
    host.pure_fvkeys=allocate<unsigned long long>(size_t(faces)*PureMaxPerFace);
    host.prim_fric=allocate<FrozenFrictionPrim>(size_t(faces)*PureFrictionCap);
    host.prim_fric_count=allocate<int>(faces);
    if(cudaMemset(host.prim_fric_count,0,faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("pure friction initialization");
   }
   if(host.exact_ipc){
    host.exact_weight=std::getenv("TACTILE_MESH_EXACT_IPC_WEIGHT")?std::stod(std::getenv("TACTILE_MESH_EXACT_IPC_WEIGHT")):1.e-4;
    if(!(host.exact_weight>0.)||!std::isfinite(host.exact_weight)||!skin_tri)throw std::runtime_error("invalid exact IPC binding");
    std::vector<int> tri(3*faces),vv(3*faces),ev(3*faces);
    std::copy_n(skin_tri,tri.size(),tri.data());
    std::map<int,int> vertices;std::map<std::pair<int,int>,int> edges;
    for(int f=0;f<faces;f++)for(int k=0;k<3;k++){vertices[tri[3*f+k]]++;int a=tri[3*f+k],b=tri[3*f+(k+1)%3];edges[std::minmax(a,b)]++;}
    for(int f=0;f<faces;f++)for(int k=0;k<3;k++){vv[3*f+k]=vertices[tri[3*f+k]];int a=tri[3*f+k],b=tri[3*f+(k+1)%3];ev[3*f+k]=edges[std::minmax(a,b)];}
    auto copied=[&](const auto& values){using T=typename std::decay_t<decltype(values)>::value_type;T*p=allocate<T>(values.size());if(cudaMemcpy(p,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice)!=cudaSuccess)throw std::runtime_error("exact IPC binding copy");return p;};
    host.skin_vertex_valence=copied(vv);host.skin_edge_valence=copied(ev);
    host.triangle_area=copied(geometry->tri_area);host.vertex_area=copied(geometry->vertex_area);host.edge_area=copied(geometry->edge_area);
    host.prim_hess_stamp=allocate<double>(19ull*faces);host.prim_hess_valid=allocate<int>(faces);if(cudaMemset(host.prim_hess_valid,0,faces*sizeof(int))!=cudaSuccess)throw std::runtime_error("exact Hessian cache initialization");
    host.prim_fatal_face=copied(std::vector<int>{std::numeric_limits<int>::max()});
    host.prim_nodal=allocate<double>(9ull*faces);host.prim_hess=allocate<float>(81ull*faces);host.prim_energy=allocate<double>(faces);host.prim_wrench=allocate<double>(6ull*faces);
    const std::pair<void*,size_t> outputs[]={{host.prim_nodal,9ull*faces*sizeof(double)},{host.prim_hess,81ull*faces*sizeof(float)},{host.prim_energy,faces*sizeof(double)},{host.prim_wrench,6ull*faces*sizeof(double)}};
    for(auto output:outputs)if(cudaMemset(output.first,0,output.second)!=cudaSuccess)throw std::runtime_error("exact IPC output initialization");
   }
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

