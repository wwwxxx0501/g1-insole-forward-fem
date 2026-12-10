#include "mesh_mujoco_import.h"
#include "cpp/contact/mesh_bvh.cuh"
#include "nlohmann-3.11.3.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace tactile::mesh;
int main(int argc,char** argv)try {
 const char* xml=R"(<mujoco>
 <asset>
 <mesh name="unused" vertex="0 0 0 1 0 0 0 1 0 0 0 1" face="0 2 1 0 1 3 0 3 2 1 2 3" scale=".001 .001 .001"/>
 <mesh name="target" vertex="0 0 0 1 0 0 0 2 0 0 0 3" face="0 2 1 0 1 3 0 3 2 1 2 3" scale=".01 .02 .03"/>
 </asset><worldbody><geom name="first" type="mesh" mesh="unused"/>
 <body name="payload" pos=".1 .2 .3"><freejoint/><geom name="target" type="mesh" mesh="target" mass=".1" contype="0" conaffinity="0"/></body>
 </worldbody></mujoco>)";
 mjVFS vfs;mj_defaultVFS(&vfs);
 if(mj_addBufferVFS(&vfs,"import.xml",xml,strlen(xml)))throw std::runtime_error("VFS");
 char error[1024]={};mjModel* model=mj_loadXML("import.xml",&vfs,error,sizeof error);mj_deleteVFS(&vfs);
 if(!model)throw std::runtime_error(error);
 mjData* data=mj_makeData(model);mj_forward(model,data);
 int geom=mj_name2id(model,mjOBJ_GEOM,"target");
 ModelSource source;auto mesh=mesh_from_model(model,geom,&source);
 double copy_error=0;
 int adr=model->mesh_vertadr[source.asset];
 for(int i=0;i<int(mesh.vertices.size());++i)for(int a=0;a<3;++a)
  copy_error=std::max(copy_error,std::abs(mesh.vertices[i][a]-1000.*double(model->mesh_vert[3*(adr+i)+a])));
 const double input[4][3]={{0,0,0},{.01,0,0},{0,.04,0},{0,0,.09}};
 double world_error=0,double_scaled_error=0;
 for(int i=0;i<4;++i)for(int a=0;a<3;++a){
  double w=data->geom_xpos[3*geom+a],bad=w;
  for(int j=0;j<3;++j){w+=data->geom_xmat[9*geom+3*a+j]*mesh.vertices[i][j]/1000.;
   bad+=data->geom_xmat[9*geom+3*a+j]*mesh.vertices[i][j]/1000.*source.supplied_scale[j];}
  double expected=input[i][a]+.1*(a+1);
  world_error=std::max(world_error,std::abs(w-expected)*1000.);
  double_scaled_error=std::max(double_scaled_error,std::abs(bad-expected)*1000.);
 }
 // Rigid-frame roundtrip at a displaced/rotated pose.
 data->qpos[0]+=.017;data->qpos[3]=cos(.3);data->qpos[4]=0;data->qpos[5]=sin(.3);data->qpos[6]=0;
 mj_forward(model,data);
 Vec p=add(mesh.vertices[0],{{-2,-3,-4}}),world{},local{};
 for(int a=0;a<3;++a){world[a]=1000.*data->geom_xpos[3*geom+a];
  for(int j=0;j<3;++j)world[a]+=data->geom_xmat[9*geom+3*a+j]*p[j];}
 for(int a=0;a<3;++a)for(int j=0;j<3;++j)
  local[a]+=data->geom_xmat[9*geom+3*j+a]*(world[j]-1000.*data->geom_xpos[3*geom+j]);
 auto ref=closest(mesh.view(),p),got=closest(mesh.view(),local);
 double frame_error=std::abs(ref.d-got.d);
 bool ok=copy_error==0&&world_error<5.e-6&&frame_error<1.e-10&&source.asset==1&&double_scaled_error>50.;
 nlohmann::json report={{"pass",ok},{"mujoco_version",mj_versionString()},{"mesh_asset",source.asset},
 {"compiled_vertex_copy_error_mm",copy_error},{"world_coordinate_error_mm",world_error},
 {"rigid_pose_distance_roundtrip_error_mm",frame_error},{"incorrect_repeated_scale_error_mm",double_scaled_error},
 {"source","mjModel compiled triangles; no STL parser and no convex hull"},
 {"scope","geometry import only; production plugin binding remains gated"}};
 if(argc>1){std::ofstream out(argv[1]);out<<report.dump(2)<<"\n";}
 std::cout<<report.dump(2)<<std::endl;mj_deleteData(data);mj_deleteModel(model);return ok?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}

