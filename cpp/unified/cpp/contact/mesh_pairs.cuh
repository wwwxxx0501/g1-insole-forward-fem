#pragma once
#include "mesh_face_cache.cuh"
namespace tactile { namespace mesh {
struct ContactPair {Jet gap;int key=-1;};
struct PairResult {int count=0;bool valid=false,overflow=false;};
// A nearest point on an individual triangle is not necessarily a local
// minimum on the surface: a coplanar neighboring face may be closer.
// Test the complete incident surface tangent cone before accepting edges
// or vertices. In a concave corner this rejects the artificial edge and
// preserves the TWO independent face minima.
TM_HD bool surface_stationary(MeshView m,Vec p,const Closest& h){
 auto t=m.triangles[h.triangle];Vec delta=sub(p,h.point);
 double guard=128*Epsilon*(1+length(p)+length(h.point));
 if(h.feature==Feature::Edge){
  int other=m.edge_other_vertex[3*h.triangle+h.local];
  Vec direction=sub(m.vertices[other],h.point);
  return dot(delta,direction)<=guard*(1+length(direction));
 }
 if(h.feature==Feature::Vertex){
  int v=t.v[h.local];
  for(int k=m.vertex_offsets[v];k<m.vertex_offsets[v+1];++k){
   Vec direction=sub(m.vertices[m.vertex_neighbors[k]],h.point);
   if(dot(delta,direction)>guard*(1+length(direction)))return false;
  }
 }
 return true;
}
TM_HD int canonical_key(MeshView m,const Closest& h,const Jet& j){
 if(j.feature==Feature::Face)return m.face_patch[h.triangle];
 if(j.feature==Feature::Edge)return m.nf+m.edge_key[3*h.triangle+h.local];
 return m.nf+m.edge_count+m.triangles[h.triangle].v[h.local];
}
// Input candidates must include all triangles within dh, as certified by
// build_face_cache. No BVH traversal occurs here. Coplanar faces use a
// connected planar-patch key: seam duplicates are discarded, NOT averaged
// or assigned a user-tuned friction/force weight.
TM_HD PairResult contact_pairs(MeshView m,Vec p,const int* candidates,int count,double dh,ContactPair* out,int capacity){
 PairResult result;bool within_support=false;if(!m.face_patch||!(dh>0)||capacity<1)return result;
 for(int k=0;k<count;++k){
  int tid=candidates[k];if(tid<0||tid>=m.nf)return result;
  auto t=m.triangles[tid];auto h=closest_triangle(p,m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]);
  h.triangle=tid;
  if(!(h.squared<dh*dh))continue;within_support=true;
  if(!surface_stationary(m,p,h))continue;
  auto g=signed_jet(m,p,h);
  if(!g.valid)return result;
  if(!(g.d>0))continue; // back-facing solid boundary is not an exterior contact
  int key=canonical_key(m,h,g),duplicate=-1;
  for(int j=0;j<result.count;++j)if(out[j].key==key)duplicate=j;
  if(duplicate>=0){
   // Same physical local feature must have the same closest point/distance.
   // This also removes both triangles when the sample lies on their diagonal.
   double guard=2048*Epsilon*(1+length(p)+length(g.point));
   double normal_guard=8*CoplanarNormalTolerance+guard/(1+length(g.point));
   bool consistent=length(sub(out[duplicate].gap.point,g.point))<=guard &&
      length(sub(out[duplicate].gap.n,g.n))<=normal_guard;
   // A patch has one local minimum. Small normal/point discrepancies must
   // not create a second force or invalidate the entire material sample.
   // Deterministically retain the closer representative (then triangle id).
   if(g.d<out[duplicate].gap.d ||
      (g.d==out[duplicate].gap.d && g.triangle<out[duplicate].gap.triangle))out[duplicate]={g,key};
   (void)consistent;
   continue;
  }
  if(result.count>=capacity){result.overflow=true;return result;}
  out[result.count++]={g,key};
 }
 // Stable ordering preserves per-feature history as the BVH order changes.
 for(int i=1;i<result.count;++i){
  auto item=out[i];int j=i;while(j>0&&out[j-1].key>item.key){out[j]=out[j-1];--j;}out[j]=item;
 }
 if(within_support && result.count==0)return result;
 result.valid=true;return result;
}
TM_HD PairResult cached_pairs(MeshView m,const FaceCache& face,const int* candidates,Vec p,ContactPair* out,int capacity){
 PairResult invalid;if(!face.valid)return invalid;
 auto q=closest_triangle(p,face.face[0],face.face[1],face.face[2]);
 double guard=512*Epsilon*(1+length(p)+face.radius);
 if(q.squared>guard*guard)return invalid;
 return contact_pairs(m,p,candidates,face.count,face.dh,out,capacity);
}
} }

