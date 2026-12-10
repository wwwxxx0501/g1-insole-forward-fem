#pragma once
#include "mesh_bounds.cuh"
namespace tactile { namespace mesh {
struct FaceCache {
 Vec face[3],center{};double radius=0,dh=0,continuous_lower=0;
 int count=0;bool valid=false,overflow=false;
 Vec candidate_center{};double candidate_radius=0;int reused=0;
};
// One BVH candidate traversal PER FACE; samples only scan this complete list.
// Cache lifetime is one geometry assessment until moving-face recertification.
TM_HD FaceCache build_face_cache(MeshView m,const Vec* face,double dh,int* ids,int capacity,const FaceCache* previous=nullptr){
 FaceCache c;c.dh=dh;
 for(int k=0;k<3;++k){c.face[k]=face[k];c.center=add(c.center,mul(face[k],1./3.));}
 for(int k=0;k<3;++k)c.radius=fmax(c.radius,length(sub(face[k],c.center)));
 c.radius+=256*Epsilon*(1+length(c.center)+c.radius);
 // A triangle's Hausdorff displacement is bounded by its largest vertex
 // displacement. Reuse a positive old certificate only after subtracting
 // this bound (outward guarded); it certifies the whole swept homotopy.
 bool reused_certificate=false;
 if(previous && previous->valid && !previous->overflow){
  double displacement=0.;for(int k=0;k<3;++k)displacement=fmax(displacement,length(sub(face[k],previous->face[k])));
  double guard=2048*Epsilon*(1+length(c.center)+c.radius+displacement);
  double lower=previous->continuous_lower-displacement-guard;
  if(displacement+guard<=.25*previous->continuous_lower && lower>0.){
   c.continuous_lower=lower;reused_certificate=true;
  }
 }
 if(!reused_certificate){
  auto cert=hull_mesh(m,face,3);c.continuous_lower=cert.lower;
  if(!cert.valid||!(cert.lower>0))return c;
 }
 // Only a positive continuous lower bound >= dh proves zero contribution.
 if(c.continuous_lower>=dh){c.valid=true;return c;}
 // Reuse only a proven complete candidate ball. Convexity of the ball
 // covers every point on the current skin face, not merely its vertices.
 if(previous && previous->valid && !previous->overflow){
  double reach=0;for(int k=0;k<3;++k)reach=fmax(reach,length(sub(face[k],previous->candidate_center)));
  double guard=1024*Epsilon*(1+reach+previous->candidate_radius);
  if(reach+guard<previous->candidate_radius && dh<=previous->dh){
   c.count=previous->count;c.candidate_center=previous->candidate_center;
   c.candidate_radius=previous->candidate_radius;c.reused=1;c.valid=true;return c;
  }
 }
 c.candidate_center=c.center;c.candidate_radius=c.radius+.05;

 int stack[64],sp=0;stack[sp++]=0;
 while(sp){
  const auto& node=m.nodes[stack[--sp]];
  double lb=box_distance(c.center,node);
  double guard=256*Epsilon*(1+length(c.center)+length(node.lo)+length(node.hi));
  if(lb-guard>c.candidate_radius+dh)continue;
  if(node.count){for(int k=0;k<node.count;++k){
   if(c.count>=capacity){c.overflow=true;return c;}
   ids[c.count++]=m.order[node.first+k];
  }}else{
   if(sp+2>64){c.overflow=true;return c;}
   stack[sp++]=node.left;stack[sp++]=node.right;
  }
 }
 c.valid=true;return c;
}
TM_HD Jet cached_sample(MeshView m,const FaceCache& c,const int* ids,Vec p){
 Jet invalid;if(!c.valid)return invalid;
 // The exterior certificate applies to the skin triangle, NOT its ball.
 auto projected=closest_triangle(p,c.face[0],c.face[1],c.face[2]);
 double guard=512*Epsilon*(1+length(p)+c.radius);
 if(projected.squared>guard*guard)return invalid;
 Closest best;int tested=0;
 for(int k=0;k<c.count;++k){
  int tid=ids[k];auto t=m.triangles[tid];auto q=closest_triangle(p,m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]);++tested;
  if(q.squared<best.squared||(q.squared==best.squared&&tid<best.triangle)){best=q;best.triangle=tid;}
 }
 if(!(best.squared<c.dh*c.dh)){
  Jet out;out.valid=true;out.d=c.dh;out.exact=false;out.triangles_tested=tested;return out;
 }
 auto out=signed_jet(m,p,best);out.triangles_tested=tested;return out;
}
} }

