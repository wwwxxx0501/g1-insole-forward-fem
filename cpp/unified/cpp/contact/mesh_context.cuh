#pragma once
#include "mesh_pairs.cuh"
namespace tactile { namespace mesh {
constexpr int PairSlots=8;
constexpr int FaceCandidates=256;
// One context per pad; MeshView buffers may be shared by the two pads.
// Its address occupies Shape.half without changing Shape ABI or device globals.
struct DeviceContext {
 MeshView mesh;
 FaceCache* faces=nullptr;int* candidates=nullptr;
 int* failure=nullptr;int* pair_stats=nullptr;int face_count=0;int candidate_capacity=0;bool cap_curvature=true;bool linear_scan=false;
};
// Derived activity flag: invalid/overflow/frozen branches must never skip work.
TM_HD bool no_current_pairs(const double* shape,int face){
 if(!shape)return false;
 const auto* c=reinterpret_cast<const DeviceContext*>(static_cast<unsigned long long>(shape[1]));
 if(!c||c->linear_scan||face<0||face>=c->face_count)return false;
 const auto& f=c->faces[face];return f.valid&&!f.overflow&&f.count==0;
}
// A corresponding-vertex displacement bounds the convex-hull Hausdorff move.
// Return zero on unavailable/nonfinite evidence; caller retains exact fallback.
template<class Point> TM_HD double cached_sweep_lower(const DeviceContext* c,int face,const Point* points,int count=6){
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

} }

