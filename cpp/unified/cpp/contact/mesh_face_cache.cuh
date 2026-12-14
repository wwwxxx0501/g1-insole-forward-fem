#pragma once
#include "mesh_bounds.cuh"
namespace tactile { namespace mesh {
struct FaceCache {
 Vec face[3],center{};double radius=0,dh=0,continuous_lower=0;
 Vec cert_face[3];double cert_lower=0.;bool has_cert=false;
 int count=0;bool valid=false,overflow=false;
 Vec candidate_center{};double candidate_radius=0;int reused=0;
};
TM_HD bool candidate_ball_contains(const FaceCache& b,const Vec* points,int count){
 if(!b.valid||b.overflow||!(b.continuous_lower>0.)||!(b.candidate_radius>0.)||!(b.dh>0.)||!finite(b.candidate_radius)||count<1||count>6)return false;
 double reach=0.,coordinate=1.;
 for(int j=0;j<3;j++){if(!finite(b.candidate_center[j]))return false;coordinate=fmax(coordinate,fabs(b.candidate_center[j]));}
 for(int i=0;i<count;i++){for(int j=0;j<3;j++){if(!finite(points[i][j]))return false;coordinate=fmax(coordinate,fabs(points[i][j]));}reach=fmax(reach,length(sub(points[i],b.candidate_center)));}
 double guard=2048*Epsilon*(1+coordinate+reach+b.candidate_radius);return reach+guard<b.candidate_radius;
}
// Complete-ball certificate. Besides unsigned separation, prove connection
// to a previously certified exterior point (essential for3-point cache reuse).
TM_HD double candidate_ball_lower(MeshView m,const FaceCache& b,const int* ids,const Vec* points,int count,bool separation_only=false){
 if(!b.valid||b.overflow||!(b.continuous_lower>0.)||!(b.candidate_radius>0.)||!(b.dh>0.)||count<1||count>6||b.count<0||!finite(b.continuous_lower)||!finite(b.candidate_radius))return 0.;
 double reach=0.,coordinate=1.;
 for(int j=0;j<3;j++){if(!finite(b.candidate_center[j])||!finite(b.face[0][j]))return 0.;coordinate=fmax(coordinate,fabs(b.candidate_center[j]));}
 for(int i=0;i<count;i++){for(int j=0;j<3;j++){if(!finite(points[i][j]))return 0.;coordinate=fmax(coordinate,fabs(points[i][j]));}reach=fmax(reach,length(sub(points[i],b.candidate_center)));}
 reach=fmax(reach,length(sub(b.face[0],b.candidate_center)));
 double guard=2048*Epsilon*(1+coordinate+reach+b.candidate_radius);
 if(!(reach+guard<b.candidate_radius))return 0.;
 Vec join[2]={b.face[0],points[0]};
 bool exterior=length(sub(points[0],b.face[0]))+guard<b.continuous_lower;
 double lower=b.dh;
 for(int k=0;k<b.count;k++){
  int tid=ids[k];if(tid<0||tid>=m.nf)return 0.;auto t=m.triangles[tid];Vec tri[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};
  if(!exterior){auto bridge=hull_triangle(join,2,tri,96,1.e-300,true);if(!bridge.valid||!(bridge.lower>0.))return 0.;}
  auto g=hull_triangle(points,count,tri,96,separation_only?1.e-300:lower,true);if(!g.valid)return 0.;lower=fmin(lower,g.lower);if(!(lower>0.))return 0.;
 }
 return lower;
}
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
 if(previous && previous->valid && !previous->overflow && previous->has_cert){
  double displacement=0.;for(int k=0;k<3;++k)displacement=fmax(displacement,length(sub(face[k],previous->cert_face[k])));
  double guard=displacement==0.?0.:2048*Epsilon*(1+length(c.center)+c.radius+displacement);
  double lower=previous->cert_lower-displacement-guard;
  if(displacement+guard<=.25*previous->cert_lower && lower>0.){
   c.continuous_lower=lower;c.cert_lower=previous->cert_lower;c.has_cert=true;for(int k=0;k<3;++k)c.cert_face[k]=previous->cert_face[k];reused_certificate=true;
  }
 }
 if(!reused_certificate && previous && previous->valid && !previous->overflow && previous->count<=capacity && dh<=previous->dh){
  double lower=candidate_ball_lower(m,*previous,ids,face,3);
  if(lower>0.){
   c.continuous_lower=lower;c.has_cert=previous->has_cert;c.cert_lower=previous->cert_lower;
   for(int k=0;k<3;k++)c.cert_face[k]=previous->cert_face[k];
   c.count=previous->count;c.candidate_center=previous->candidate_center;c.candidate_radius=previous->candidate_radius;c.reused=1;c.valid=true;return c;
  }
 }
 if(!reused_certificate){
  auto cert=hull_mesh(m,face,3);c.continuous_lower=cert.lower;
  c.cert_lower=cert.lower;c.has_cert=cert.valid;for(int k=0;k<3;++k)c.cert_face[k]=face[k];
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

