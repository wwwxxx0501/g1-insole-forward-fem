#pragma once
#include "mesh_pairs.cuh"
#include <cstddef>
namespace tactile { namespace mesh {
constexpr int PairSlots=8;
constexpr int FaceCandidates=256;
// One context per pad; MeshView buffers may be shared by the two pads.
// Its address occupies Shape.half without changing Shape ABI or device globals.
constexpr int PureMaxPerFace=512, PureFrictionCap=256;
struct FrozenFrictionPrim {double bary[3]{},lambda_lag=0.,n_lag[3]{},x_prev_obj[3]{};};
struct DeviceContext {
 MeshView mesh; // ABI prefix used by primitives.cuh
 // Optional independent rigid targets expressed in the pad frame. Each
 // rotation maps a material point from the previous pad frame to this one.
 int *vertex_body=nullptr,body_stride=0;
 double *motion=nullptr,*body_anchor=nullptr;
 bool exact_ipc=false;double exact_weight=0.;
 bool pure_ipc=false;double c_fv=.5,c_vf=.5,c_ee=.35;
 int*pure_large_faces=nullptr;int*pure_large_count=nullptr;
 double*pure_edge_areas=nullptr;int*pure_counts=nullptr;int* pure_vertices=nullptr;unsigned long long *pure_edges=nullptr,*pure_fvkeys=nullptr;
 FrozenFrictionPrim*prim_fric=nullptr;int*prim_fric_count=nullptr;
 const int *skin_vertex_valence=nullptr,*skin_edge_valence=nullptr;
 const double *triangle_area=nullptr,*vertex_area=nullptr,*edge_area=nullptr;
 double *prim_nodal=nullptr,*prim_energy=nullptr,*prim_wrench=nullptr;
 float *prim_hess=nullptr;double*prim_hess_stamp=nullptr;int*prim_hess_valid=nullptr;int*prim_fatal_face=nullptr;
 FaceCache* faces=nullptr;int* candidates=nullptr;
 unsigned long long* first_overflow=nullptr;
 int* failure=nullptr;int* pair_stats=nullptr;int face_count=0;int candidate_capacity=0;bool cap_curvature=true;bool linear_scan=false;bool projected_face_gap=false;
};
TM_HD Vec map_history(const double* motion,Vec x){
 Vec y{};
 for(int i=0;i<3;++i){
  y[i]=motion[9+i];
  for(int j=0;j<3;++j)y[i]+=motion[3*i+j]*x[j];
 }
 return y;
}
static_assert(offsetof(DeviceContext,mesh)==0,"Shape.half must point at MeshView");
// Derived activity flag: invalid/overflow/frozen branches must never skip work.
TM_HD bool no_current_pairs(const double* shape,int face){
 if(!shape)return false;
 const auto* c=reinterpret_cast<const DeviceContext*>(static_cast<unsigned long long>(shape[1]));
 if(!c||c->linear_scan||face<0||face>=c->face_count)return false;
 const auto& f=c->faces[face];return f.valid&&!f.overflow&&f.count==0;
}
// A corresponding-vertex displacement bounds the convex-hull Hausdorff move.
// Return zero on unavailable/nonfinite evidence; caller retains exact fallback.
template<class Point> TM_HD double cached_sweep_lower(const DeviceContext* c,int face,const Point* points,int count=6,bool separation_only=false){
 if(!c||face<0||face>=c->face_count||count!=6)return 0.;
 const FaceCache& b=c->faces[face];
 if(!b.valid||b.overflow||!(b.continuous_lower>0.)||!finite(b.continuous_lower))return 0.;
 double disp=0.,coord=0.;
 for(int i=0;i<6;++i){Vec delta{};
  for(int j=0;j<3;++j){double x=points[i][j],old=b.face[i%3][j];
   if(!finite(x)||!finite(old))return 0.;
   delta[j]=x-old;coord=fmax(coord,fmax(fabs(x),fabs(old)));}
  double d=length(delta);if(!finite(d))return 0.;disp=fmax(disp,d);
 }
 double lower=b.continuous_lower-disp-2048*Epsilon*(1+2*coord+disp);
 return lower>0.?lower:0.;
}

template<class Point> TM_HD double cached_sweep_candidates_lower(const DeviceContext* c,int face,const Point* points,int count=6,bool separation_only=false){
 if(!c||face<0||face>=c->face_count||count<1||count>6)return 0.;
 const auto& b=c->faces[face];if(b.count<0||b.count>c->candidate_capacity)return 0.;
 Vec p[6];for(int i=0;i<count;i++)for(int j=0;j<3;j++)p[i][j]=points[i][j];
 return candidate_ball_lower(c->mesh,b,c->candidates+size_t(face)*c->candidate_capacity,p,count,separation_only);
}
} }

