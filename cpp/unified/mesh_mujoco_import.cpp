#include "mesh_mujoco_import.h"
#include <stdexcept>
namespace tactile { namespace mesh {
HostMesh mesh_from_model(const mjModel* m,int geom,ModelSource* source){
 if(!m||geom<0||geom>=m->ngeom||m->geom_type[geom]!=mjGEOM_MESH)
  throw std::invalid_argument("target must be a MuJoCo mesh geom");
 int asset=m->geom_dataid[geom];
 if(asset<0||asset>=m->nmesh)throw std::invalid_argument("invalid mesh asset id");
 int nv=m->mesh_vertnum[asset],nf=m->mesh_facenum[asset],va=m->mesh_vertadr[asset],fa=m->mesh_faceadr[asset];
 std::vector<Vec> vertices(nv);std::vector<Triangle> triangles(nf);
 for(int i=0;i<nv;++i)for(int a=0;a<3;++a)
  vertices[i][a]=1000.*double(m->mesh_vert[3*(va+i)+a]);
 for(int i=0;i<nf;++i)for(int a=0;a<3;++a)
  triangles[i].v[a]=m->mesh_face[3*(fa+i)+a];
 // mjModel vertices are ALREADY scaled and recentered/reoriented by the
 // compiler. geom_xpos/geom_xmat include that transform. Multiplying by
 // mesh_scale or undoing mesh_pos/mesh_quat here applies the transform twice.
 if(source){source->geom=geom;source->asset=asset;for(int a=0;a<3;++a)source->supplied_scale[a]=m->mesh_scale[3*asset+a];}
 return build_mesh(std::move(vertices),std::move(triangles));
}
} }

