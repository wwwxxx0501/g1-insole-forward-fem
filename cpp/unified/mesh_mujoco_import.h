#pragma once
#include "mesh_target_build.h"
#include <mujoco/mujoco.h>
namespace tactile { namespace mesh {
struct ModelSource {
 int geom=-1,asset=-1;double supplied_scale[3]={};
 bool scale_already_compiled=true;
};
HostMesh mesh_from_model(const mjModel* model,int geom,ModelSource* source=nullptr);
} }

