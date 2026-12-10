#pragma once
#include "mesh_view.cuh"

namespace tactile { namespace mesh {
TM_HD Closest closest_triangle(Vec p,Vec a,Vec b,Vec c) {
 Closest out;Vec ab=sub(b,a),ac=sub(c,a),ap=sub(p,a);
 double d1=dot(ab,ap),d2=dot(ac,ap);
 if(d1<=0 && d2<=0){out.point=a;out.feature=Feature::Vertex;out.local=0;}
 else {
  Vec bp=sub(p,b);double d3=dot(ab,bp),d4=dot(ac,bp);
  if(d3>=0 && d4<=d3){out.point=b;out.feature=Feature::Vertex;out.local=1;}
  else {
   double vc=d1*d4-d3*d2;
   if(vc<=0 && d1>=0 && d3<=0){out.point=add(a,mul(ab,d1/(d1-d3)));out.feature=Feature::Edge;out.local=0;}
   else {
    Vec cp=sub(p,c);double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>=0 && d5<=d6){out.point=c;out.feature=Feature::Vertex;out.local=2;}
    else {
     double vb=d5*d2-d1*d6;
     if(vb<=0 && d2>=0 && d6<=0){out.point=add(a,mul(ac,d2/(d2-d6)));out.feature=Feature::Edge;out.local=2;}
     else {
      double va=d3*d6-d5*d4;
      if(va<=0 && d4-d3>=0 && d5-d6>=0){out.point=add(b,mul(sub(c,b),(d4-d3)/((d4-d3)+(d5-d6))));out.feature=Feature::Edge;out.local=1;}
      else {double inv=1/(va+vb+vc);out.point=add(a,add(mul(ab,vb*inv),mul(ac,vc*inv)));out.feature=Feature::Face;}
     }
    }
   }
  }
 }
 out.squared=dot(sub(p,out.point),sub(p,out.point));return out;
}
TM_HD double box_distance(Vec p,const Node& n){
 double q=0;for(int a=0;a<3;++a){double d=fmax(fmax(n.lo[a]-p[a],p[a]-n.hi[a]),0.);q+=d*d;}
 return sqrt(q);
}
TM_HD Jet signed_jet(MeshView m,Vec p,Closest hit){
 Jet out;out.point=hit.point;out.triangle=hit.triangle;out.feature=hit.feature;
 if(hit.triangle<0 || !(hit.squared>=0) || !finite(hit.squared))return out;
 Triangle t=m.triangles[hit.triangle];Vec pn=m.face_normal[hit.triangle];
 if(hit.feature==Feature::Edge)pn=m.edge_normal[3*hit.triangle+hit.local];
 if(hit.feature==Feature::Vertex)pn=m.vertex_normal[t.v[hit.local]];
 Vec delta=sub(p,hit.point);double dist=sqrt(hit.squared);
 double sign=dot(delta,pn)<0?-1.:1.;out.d=sign*dist;
 out.n=dist>0?mul(delta,sign/dist):unit(pn);
 bool flat=hit.feature==Feature::Face ||
  (hit.feature==Feature::Edge && length(sub(unit(pn),m.face_normal[hit.triangle]))<1.e-12) ||
  (hit.feature==Feature::Vertex && m.vertex_flat && m.vertex_flat[t.v[hit.local]]);
 // Coplanar triangulation edges/vertices are NOT physical curved features.
 if(flat){
  out.feature=Feature::Face;
  // A physical planar patch has an affine signed distance. Computing its
  // distance by subtracting two independently rounded closest-point
  // coordinates introduces amplified noise into the 5 um barrier.
  out.n=m.face_normal[hit.triangle];
  out.d=dot(sub(p,m.vertices[t.v[0]]),out.n);
  out.point=sub(p,mul(out.n,out.d));
 }
 if(dist>0 && out.feature!=Feature::Face){
  Vec radial=mul(delta,1/dist),e{};
  if(out.feature==Feature::Edge)e=unit(sub(m.vertices[t.v[(hit.local+1)%3]],m.vertices[t.v[hit.local]]));
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)
   out.H[3*i+j]=sign*((i==j)-radial[i]*radial[j]-
      (out.feature==Feature::Edge?e[i]*e[j]:0.))/dist;
 }
 out.valid=finite(out.d);out.exact=true;return out;
}
// Test/initialization reference query. Production samples must use a
// face-certified candidate list (P4), NOT call this global traversal.
TM_HD Jet closest(MeshView m,Vec p,int cached_triangle=-1,bool prune_children=true){
 Jet invalid;
 if(!m.nodes || m.nn<=0 || !finite(p[0]) || !finite(p[1]) || !finite(p[2]))return invalid;
 Closest best;int tested=0,visited=0;
 if(cached_triangle>=0 && cached_triangle<m.nf){
  auto t=m.triangles[cached_triangle];best=closest_triangle(p,m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]);
  best.triangle=cached_triangle;++tested;
 }
 // Median splitting with <=200k triangles has depth <32. Overflow fails
 // closed rather than silently dropping unvisited candidate nodes.
 int stack[64],sp=0;stack[sp++]=0;
 while(sp){
  int id=stack[--sp];if(id<0||id>=m.nn)return invalid;
  const Node& n=m.nodes[id];++visited;
  double lb=box_distance(p,n);
  double roundoff=64*Epsilon*(1+length(p)+length(n.lo)+length(n.hi));
  if(fmax(0.,lb-roundoff)>sqrt(best.squared))continue;
  if(n.count){
   for(int k=0;k<n.count;++k){
    int tid=m.order[n.first+k];auto t=m.triangles[tid];
    auto h=closest_triangle(p,m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]);++tested;
    if(h.squared<best.squared || (h.squared==best.squared && tid<best.triangle)){best=h;best.triangle=tid;}
   }
  }else{
   if(sp+2>64)return invalid;
   double dl=box_distance(p,m.nodes[n.left]),dr=box_distance(p,m.nodes[n.right]);
   bool left=true,right=true;
   if(prune_children){
    const Node& l=m.nodes[n.left];const Node& r=m.nodes[n.right];
    double bound=sqrt(best.squared);
    left=fmax(0.,dl-64*Epsilon*(1+length(p)+length(l.lo)+length(l.hi)))<=bound;
    right=fmax(0.,dr-64*Epsilon*(1+length(p)+length(r.lo)+length(r.hi)))<=bound;
   }
   if(dl<dr){if(right)stack[sp++]=n.right;if(left)stack[sp++]=n.left;}
   else {if(left)stack[sp++]=n.left;if(right)stack[sp++]=n.right;}
  }
 }
 auto out=signed_jet(m,p,best);out.nodes_visited=visited;out.triangles_tested=tested;return out;
}
// Only a proved exterior bounding-sphere rejection may skip signed query.
// An unsigned AABB distance alone cannot tell inside from outside.
TM_HD Jet band_query(MeshView m,Vec p,double dh){
 double lb=length(sub(p,m.center))-m.radius;
 double guard=64*Epsilon*(1+length(p)+length(m.center)+m.radius);
 if(lb-guard>=dh){Jet j;j.d=lb-guard;j.valid=true;j.exact=false;return j;}
 return closest(m,p);
}
// Search-Hessian modification is separate from the exact physical jet.
// Damping curvature never changes physical distance/normal/residual.
TM_HD Jet search_jet(Jet j,double dh,double distance_to_feature){
 double w=fmin(1.,fmax(0.,distance_to_feature/fmax(dh,1.e-30)));
 for(int i=0;i<9;++i)j.H[i]*=w;
 return j;
}
} }

