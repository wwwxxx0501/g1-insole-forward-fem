#include <cuda_runtime.h>
#include "mesh_fixtures.h"
#include "mesh_device_owner.cuh"
#include "cpp/runtime/assembly_layout.cuh"
#include "cpp/contact/mesh_pure_ipc.cuh"
#include "nlohmann-3.11.3.hpp"
#include <climits>
#include <fstream>
#include <iostream>
using namespace tactile::mesh;
extern "C" __global__ void mesh_pure_primitives_residual(Layout);
extern "C" __global__ void mesh_pure_primitives_residual_overflow(Layout);
void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv)try{
 setenv("TACTILE_MESH_PURE_IPC","1",1);nlohmann::json rows=nlohmann::json::array();
 for(int grid:{20,48}){
  std::vector<std::array<int,3>>cells;for(int x=0;x<grid;x++)for(int y=0;y<grid;y++)cells.push_back({x,y,0});auto in=mesh_test::voxels(cells,1./grid);auto host=build_mesh(in.v,in.t);auto geo=std::make_shared<DeviceOwner>(host);int tri[3]={0,1,2};ContextOwner c(geo,1,true,tri);
  Vec skin[3]={{{.02,.02,1./grid+.003}},{{.98,.02,1./grid+.003}},{{.02,.98,1./grid+.003}}};std::vector<int> ids(host.triangles.size());auto face=build_face_cache(host.view(),skin,.005,ids.data(),ids.size());require(face.valid&&!face.overflow,"residual fixture invalid");cudaMemcpy(c.host.faces,&face,sizeof(face),cudaMemcpyHostToDevice);cudaMemcpy(c.host.candidates,ids.data(),ids.size()*sizeof(int),cudaMemcpyHostToDevice);
  std::vector<double>X(9),zero(9),pose={1,0,0,0,1,0,0,0,1,0,0,0},shape={0,c.handle(),0,0,0,0},area={.5*length(cross(sub(skin[1],skin[0]),sub(skin[2],skin[0])))};for(int j=0;j<9;j++)X[j]=skin[j/3][j%3];std::vector<int>T={0,1,2};
  Layout a{};a.kind=6;a.nf=3;a.nface=1;a.tri=geo->copy(T);a.X=geo->copy(X);a.u=geo->copy(zero);a.previous=a.u;a.pose=geo->copy(pose);a.previous_pose=a.pose;a.shape=geo->copy(shape);a.area=geo->copy(area);a.dh_mm=.005;a.friction_eps_mm=.05;a.mesh_pure_ipc=a.mesh_exact_ipc=true;
  mesh_pure_primitives_residual<<<1,32>>>(a);mesh_pure_primitives_residual_overflow<<<1,32>>>(a);require(cudaDeviceSynchronize()==cudaSuccess,"residual kernel failure");int flag=0,fatal=INT_MAX,failure=0,count[3]{};cudaMemcpy(&flag,c.host.pure_large_faces,sizeof(flag),cudaMemcpyDeviceToHost);cudaMemcpy(&fatal,c.host.prim_fatal_face,sizeof(fatal),cudaMemcpyDeviceToHost);cudaMemcpy(&failure,c.host.failure,sizeof(failure),cudaMemcpyDeviceToHost);cudaMemcpy(count,c.host.pure_counts,sizeof(count),cudaMemcpyDeviceToHost);
  require(flag==1,"64-slot fallback not exercised");
  if(grid==48){require(fatal==0&&failure==3,"512-slot overflow not fatal");rows.push_back({{"grid",grid},{"fallback",true},{"persistent_fatal",true}});continue;}
  require(fatal==INT_MAX,"unexpected fatal latch");require(count[0]>64,"large-key fixture did not exceed64");
  DeviceContext ref=c.host;ref.mesh=host.view();ref.faces=&face;ref.candidates=ids.data();ref.vertex_area=geo->vertex_area.data();ref.edge_area=geo->edge_area.data();int valence[3]={1,1,1},counts[3]{},fric_count=0;std::vector<int>vertices(512);std::vector<unsigned long long>edges(512),fv(512);std::vector<double>edgearea(512);ref.skin_vertex_valence=ref.skin_edge_valence=valence;ref.pure_counts=counts;ref.pure_vertices=vertices.data();ref.pure_edges=edges.data();ref.pure_fvkeys=fv.data();ref.pure_edge_areas=edgearea.data();ref.prim_fric_count=&fric_count;
  auto cpu=pure::evaluate(ref,0,skin,area[0],.005,0.,.05,X.data(),zero.data(),pose.data(),nullptr,tri,false,false);require(cpu.valid,"CPU primitive reference failed");double force[9],energy;cudaMemcpy(force,c.host.prim_nodal,sizeof(force),cudaMemcpyDeviceToHost);cudaMemcpy(&energy,c.host.prim_energy,sizeof(energy),cudaMemcpyDeviceToHost);double error=std::abs(energy-cpu.energy);for(int i=0;i<9;i++)error=std::max(error,std::abs(force[i]-cpu.force[i]));require(error<1.e-10,"64/512 routing changed residual/energy");rows.push_back({{"grid",grid},{"fallback",true},{"active_vertices",count[0]},{"max_abs",error}});
 }
 nlohmann::json out={{"pass",true},{"scope","routing/capacity unit; full independent NumPy FEM witness is separate"},{"rows",rows}};if(argc>1)std::ofstream(argv[1])<<out.dump(2);std::cout<<out.dump(2)<<"\n";return 0;
}catch(std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
