#include "mesh_target_build.h"
#include "cpp/contact/mesh_bvh.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <utility>
namespace tactile { namespace mesh {
MeshView HostMesh::view()const{
 return {vertices.data(),triangles.data(),nodes.data(),order.data(),
 face_normal.data(),edge_normal.data(),vertex_normal.data(),
 edge_other_vertex.data(),edge_key.data(),vertex_offsets.data(),vertex_neighbors.data(),face_patch.data(),vertex_flat.data(),edge_count,
 int(vertices.size()),int(triangles.size()),int(nodes.size()),center,radius,
 support_normal.data(),support_offset.data(),int(support_normal.size())};
}
namespace {
using Key=std::pair<int,int>;
struct Incidence{int face,edge,direction;};
Key key(int a,int b){return {std::min(a,b),std::max(a,b)};}
std::map<Key,std::vector<Incidence>> edges_of(const std::vector<Triangle>& ts){
 std::map<Key,std::vector<Incidence>> edges;
 for(int i=0;i<int(ts.size());++i)for(int e=0;e<3;++e){
  int a=ts[i].v[e],b=ts[i].v[(e+1)%3];edges[key(a,b)].push_back({i,e,a<b?1:-1});
 }return edges;
}
}
HostMesh build_mesh(std::vector<Vec> vertices,std::vector<Triangle> triangles){
 auto start=std::chrono::steady_clock::now();HostMesh m;
 m.report.input_vertices=vertices.size();m.report.input_faces=triangles.size();
 if(vertices.empty()||triangles.empty())throw std::invalid_argument("empty mesh");
 if(triangles.size()>200000)throw std::invalid_argument("triangle limit 200000; explicit decimation required");
 Vec lo=vertices[0],hi=lo;
 for(auto v:vertices)for(int a=0;a<3;++a){
  if(!std::isfinite(v[a]))throw std::invalid_argument("non-finite mesh vertex");
  lo[a]=std::min(lo[a],v[a]);hi[a]=std::max(hi[a],v[a]);
 }
 double size=std::max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]});
 if(size<1.)throw std::invalid_argument("mesh extent "+std::to_string(size)+" mm < 1 mm: possible metre STL. Confirm --unit m (1000 mm/m) and set MJCF scale explicitly.");
 if(size>500.)throw std::invalid_argument("mesh extent "+std::to_string(size)+" mm > 500 mm: possible micrometre STL or oversized scene. Confirm --unit um (0.001 mm/um) or split the target.");
 for(auto t:triangles){
  for(int j:t.v)if(j<0||j>=int(vertices.size()))throw std::invalid_argument("triangle index outside vertices");
  double area=.5*length(cross(sub(vertices[t.v[1]],vertices[t.v[0]]),sub(vertices[t.v[2]],vertices[t.v[0]])));
  if(!(area>=1.e-12)){++m.report.removed_degenerate;continue;}
  m.triangles.push_back(t);
 }
 if(m.triangles.empty())throw std::invalid_argument("only degenerate triangles");
 auto edges=edges_of(m.triangles);int boundary=0,nonmanifold=0;
 std::ostringstream detail;
 for(auto& entry:edges){auto count=entry.second.size();
  if(count==1){if(boundary<10)detail<<" ("<<entry.first.first<<","<<entry.first.second<<")";++boundary;}
  else if(count!=2)++nonmanifold;
 }
 if(boundary||nonmanifold)throw std::invalid_argument("invalid mesh: boundary_edges="+std::to_string(boundary)+
 " nonmanifold_edges="+std::to_string(nonmanifold)+" first_boundary="+detail.str());
 int nf=m.triangles.size();
 std::vector<std::vector<std::pair<int,int>>> adjacency(nf);
 for(auto& entry:edges){auto a=entry.second[0],b=entry.second[1];int flip=a.direction==b.direction;
  adjacency[a.face].push_back({b.face,flip});adjacency[b.face].push_back({a.face,flip});
 }
 std::vector<int> flip(nf,-1);std::vector<std::vector<int>> components;
 for(int root=0;root<nf;++root)if(flip[root]<0){
  components.emplace_back();std::queue<int> q;q.push(root);flip[root]=0;
  while(!q.empty()){int f=q.front();q.pop();components.back().push_back(f);
   for(auto [g,p]:adjacency[f]){int expected=flip[f]^p;
    if(flip[g]<0){flip[g]=expected;q.push(g);}
    else if(flip[g]!=expected)throw std::invalid_argument("non-orientable mesh");
   }
  }
 }
 for(int f=0;f<nf;++f)if(flip[f]){std::swap(m.triangles[f].v[1],m.triangles[f].v[2]);++m.report.repaired_faces;}
 m.report.components=components.size();
 // Nested shells represent cavities: orient by shell nesting parity instead
 // of blindly making every shell positive-volume.
 auto shell_contains=[&](Vec p,const std::vector<int>& fs){
  double angle=0.;
  for(int f:fs){auto t=m.triangles[f];Vec a=sub(vertices[t.v[0]],p),b=sub(vertices[t.v[1]],p),c=sub(vertices[t.v[2]],p);
   double la=length(a),lb=length(b),lc=length(c);
   angle+=2*atan2(dot(a,cross(b,c)),la*lb*lc+dot(a,b)*lc+dot(b,c)*la+dot(c,a)*lb);
  }return std::abs(angle)>6.;
 };
 for(size_t k=0;k<components.size();++k){
  auto& fs=components[k];double volume=0;Vec ref=vertices[m.triangles[fs[0]].v[0]];
  for(int f:fs){auto t=m.triangles[f];volume+=dot(sub(vertices[t.v[0]],ref),
   cross(sub(vertices[t.v[1]],ref),sub(vertices[t.v[2]],ref)))/6.;}
  if(std::abs(volume)<1.e-12)throw std::invalid_argument("zero enclosed volume");
  int depth=0;for(size_t j=0;j<components.size();++j)if(j!=k && shell_contains(ref,components[j]))++depth;
  bool reverse=(volume>0)!=(depth%2==0);
  if(reverse){for(int f:fs)std::swap(m.triangles[f].v[1],m.triangles[f].v[2]);volume=-volume;++m.report.reversed_components;}
  m.report.volume_mm3+=volume;
 }
 edges=edges_of(m.triangles);
 // Edge manifold is insufficient: reject two disjoint fans pinched at one vertex.
 std::vector<std::vector<int>> incident(vertices.size());
 for(int f=0;f<nf;++f)for(int v:m.triangles[f].v)incident[v].push_back(f);
 for(int v=0;v<int(vertices.size());++v)if(!incident[v].empty()){
  std::vector<int> todo{incident[v][0]};std::map<int,bool> seen;
  while(!todo.empty()){int f=todo.back();todo.pop_back();if(seen[f])continue;seen[f]=true;
   auto t=m.triangles[f];for(int e=0;e<3;++e)if(t.v[e]==v||t.v[(e+1)%3]==v)
    for(auto item:edges.at(key(t.v[e],t.v[(e+1)%3])))if(!seen[item.face])todo.push_back(item.face);
  }
  if(seen.size()!=incident[v].size())throw std::invalid_argument("nonmanifold vertex "+std::to_string(v));
 }
 m.vertices=std::move(vertices);m.face_normal.resize(nf);m.edge_normal.resize(3*nf);m.vertex_normal.resize(m.vertices.size());
 for(int f=0;f<nf;++f){auto t=m.triangles[f];
  m.face_normal[f]=unit(cross(sub(m.vertices[t.v[1]],m.vertices[t.v[0]]),sub(m.vertices[t.v[2]],m.vertices[t.v[0]])));
  for(int j=0;j<3;++j){Vec a=unit(sub(m.vertices[t.v[(j+1)%3]],m.vertices[t.v[j]]));
   Vec b=unit(sub(m.vertices[t.v[(j+2)%3]],m.vertices[t.v[j]]));
   double angle=atan2(length(cross(a,b)),dot(a,b));
   m.vertex_normal[t.v[j]]=add(m.vertex_normal[t.v[j]],mul(m.face_normal[f],angle));
  }
 }
 for(auto& e:edges){auto a=e.second[0],b=e.second[1];Vec n=add(m.face_normal[a.face],m.face_normal[b.face]);
  if(length(n)<1.e-14)throw std::invalid_argument("opposed coincident faces");
  m.edge_normal[3*a.face+a.edge]=n;m.edge_normal[3*b.face+b.edge]=n;
 }
 m.edge_other_vertex.resize(3*nf);m.edge_key.resize(3*nf);
 std::vector<std::vector<int>> neighbors(m.vertices.size());
 std::vector<std::vector<int>> planar(nf);
 int edge_number=0;
 for(auto& entry:edges){
  auto a=entry.second[0],b=entry.second[1];auto ta=m.triangles[a.face],tb=m.triangles[b.face];
  m.edge_key[3*a.face+a.edge]=m.edge_key[3*b.face+b.edge]=edge_number++;
  m.edge_other_vertex[3*a.face+a.edge]=tb.v[(b.edge+2)%3];
  m.edge_other_vertex[3*b.face+b.edge]=ta.v[(a.edge+2)%3];
  neighbors[entry.first.first].push_back(entry.first.second);
  neighbors[entry.first.second].push_back(entry.first.first);
  if(length(sub(m.face_normal[a.face],m.face_normal[b.face]))<CoplanarNormalTolerance){
   planar[a.face].push_back(b.face);planar[b.face].push_back(a.face);
  }
 }
 m.edge_count=edge_number;m.vertex_offsets.push_back(0);
 for(auto& list:neighbors){m.vertex_neighbors.insert(m.vertex_neighbors.end(),list.begin(),list.end());m.vertex_offsets.push_back(m.vertex_neighbors.size());}
 m.face_patch.assign(nf,-1);
 for(int root=0;root<nf;++root)if(m.face_patch[root]<0){
  std::vector<int> todo{root};m.face_patch[root]=root;
  while(!todo.empty()){int a=todo.back();todo.pop_back();for(int b:planar[a])if(m.face_patch[b]<0){m.face_patch[b]=root;todo.push_back(b);}}
 }
 m.vertex_flat.assign(m.vertices.size(),1);
 for(int v=0;v<int(incident.size());++v)if(!incident[v].empty()){
  Vec first=m.face_normal[incident[v][0]];
  for(int f:incident[v])if(length(sub(first,m.face_normal[f]))>=CoplanarNormalTolerance)m.vertex_flat[v]=0;
 }
 for(auto& n:m.vertex_normal){if(length(n)>0)n=unit(n);}
 m.center=mul(add(lo,hi),.5);for(auto v:m.vertices)m.radius=std::max(m.radius,length(sub(v,m.center)));
 m.radius=std::nextafter(m.radius,INFINITY);
 // Optional global support planes are ONLY separation certificates. They
 // never supply signed gaps/forces; concavities inside this envelope still
 // take the original-triangle BVH path. Maximum over all original vertices
 // plus an outward guard proves every accepted plane contains the mesh.
 std::vector<int> roots;
 for(int f=0;f<nf;++f)if(m.face_patch[f]==f)roots.push_back(f);
 int stride=std::max(1,int(roots.size()/64));
 for(int k=0;k<int(roots.size())&&m.support_normal.size()<64;k+=stride){
  int f=roots[k];Vec n=m.face_normal[f];double h=dot(n,m.vertices[m.triangles[f].v[0]]);
  double highest=-INFINITY;for(auto v:m.vertices)highest=std::max(highest,dot(n,v));
  double guard=2048*Epsilon*(1+length(m.center)+m.radius);
  if(highest<=h+guard){m.support_normal.push_back(n);m.support_offset.push_back(std::nextafter(highest+guard,INFINITY));}
 }

 // Uniform outer support planes enclose ALL original vertices, also for nonconvex solids.
 // They only certify separation; signed distance, contact pairs and forces stay original.
 for(int k=0;k<66;++k){
  const double z=1.-2.*(k+.5)/66.,radius=std::sqrt(std::max(0.,1.-z*z));
  const double azimuth=2.39996322972865332*k;
  Vec n{{radius*std::cos(azimuth),radius*std::sin(azimuth),z}};
  double highest=-INFINITY;for(auto v:m.vertices)highest=std::max(highest,dot(n,v));
  const double guard=2048*Epsilon*(1+length(m.center)+m.radius);
  m.support_normal.push_back(n);m.support_offset.push_back(std::nextafter(highest+guard,INFINITY));
 }

 m.order.resize(nf);std::iota(m.order.begin(),m.order.end(),0);
 std::function<int(int,int,int)> split=[&](int begin,int end,int depth){
  int id=m.nodes.size();m.nodes.push_back({});m.report.max_depth=std::max(m.report.max_depth,depth);
  Node node{};node.lo={{INFINITY,INFINITY,INFINITY}};node.hi={{-INFINITY,-INFINITY,-INFINITY}};
  for(int k=begin;k<end;++k)for(int v:m.triangles[m.order[k]].v)for(int a=0;a<3;++a){
   node.lo[a]=std::min(node.lo[a],m.vertices[v][a]);node.hi[a]=std::max(node.hi[a],m.vertices[v][a]);
  }
  for(int a=0;a<3;++a){node.lo[a]=std::nextafter(node.lo[a],-INFINITY);node.hi[a]=std::nextafter(node.hi[a],INFINITY);}
  if(end-begin<=4){node.first=begin;node.count=end-begin;node.left=node.right=-1;}
  else {int axis=0;for(int a=1;a<3;++a)if(node.hi[a]-node.lo[a]>node.hi[axis]-node.lo[axis])axis=a;
   auto centroid=[&](int f){double s=0;for(int v:m.triangles[f].v)s+=m.vertices[v][axis];return s;};
   int mid=(begin+end)/2;
   std::nth_element(m.order.begin()+begin,m.order.begin()+mid,m.order.begin()+end,[&](int a,int b){double x=centroid(a),y=centroid(b);return x==y?a<b:x<y;});
   node.left=split(begin,mid,depth+1);node.right=split(mid,end,depth+1);
  }m.nodes[id]=node;return id;
 };
 split(0,nf,1);
 // Reject intersecting non-adjacent shells/faces rather than applying the
 // pseudonormal sign theorem to a self-intersecting surface.
 auto separated_axis=[&](const Vec* a,const Vec* b,Vec axis){
  double norm=length(axis);if(!(norm>0))return false;
  axis=mul(axis,1/norm);
  double amin=INFINITY,amax=-INFINITY,bmin=INFINITY,bmax=-INFINITY;
  for(int i=0;i<3;++i){double x=dot(a[i],axis),y=dot(b[i],axis);
   amin=std::min(amin,x);amax=std::max(amax,x);bmin=std::min(bmin,y);bmax=std::max(bmax,y);}
  double guard=512*Epsilon*(1+std::max({std::abs(amin),std::abs(amax),std::abs(bmin),std::abs(bmax)}));
  return amin>bmax+guard||bmin>amax+guard;
 };
 auto forbidden_intersection=[&](int f,int g){
  auto tf=m.triangles[f],tg=m.triangles[g];
  Vec a[3],b[3];std::vector<int> common;
  for(int i=0;i<3;++i){a[i]=m.vertices[tf.v[i]];b[i]=m.vertices[tg.v[i]];
   for(int j=0;j<3;++j)if(tf.v[i]==tg.v[j])common.push_back(tf.v[i]);}
  Vec na=cross(sub(a[1],a[0]),sub(a[2],a[0])),nb=cross(sub(b[1],b[0]),sub(b[2],b[0]));
  Vec ea[3],eb[3];for(int i=0;i<3;++i){ea[i]=sub(a[(i+1)%3],a[i]);eb[i]=sub(b[(i+1)%3],b[i]);}
  if(separated_axis(a,b,na)||separated_axis(a,b,nb))return false;
  for(int i=0;i<3;++i){
   if(separated_axis(a,b,cross(na,ea[i]))||separated_axis(a,b,cross(nb,eb[i])))return false;
   for(int j=0;j<3;++j)if(separated_axis(a,b,cross(ea[i],eb[j])))return false;
  }
  if(common.empty())return true;
  double guard=1024*Epsilon*(1+m.radius);
  if(common.size()==2){
   if(length(cross(unit(na),unit(nb)))>1.e-12)return false;
   Vec e=sub(m.vertices[common[1]],m.vertices[common[0]]),oa{},ob{};
   for(int i=0;i<3;++i){if(tf.v[i]!=common[0]&&tf.v[i]!=common[1])oa=sub(a[i],m.vertices[common[0]]);
    if(tg.v[i]!=common[0]&&tg.v[i]!=common[1])ob=sub(b[i],m.vertices[common[0]]);}
   return dot(cross(e,oa),cross(e,ob))>guard*guard;
  }
  if(common.size()>2)return true;
  Vec shared=m.vertices[common[0]];
  // Coplanar faces sharing just one vertex intersect elsewhere exactly
  // when their two planar angle sectors share a ray. Translate to the
  // common vertex first so endpoint roundoff cannot manufacture a crossing.
  if(length(cross(na,nb))==0.){
   int drop=0;for(int j=1;j<3;++j)if(std::abs(na[j])>std::abs(na[drop]))drop=j;
   int u=(drop+1)%3,v=(drop+2)%3;
   auto orient=[&](Vec x,Vec y){return (long double)x[u]*y[v]-(long double)x[v]*y[u];};
   auto rays=[&](Triangle face){
    std::array<Vec,2> r;int n=0;
    for(int i:face.v)if(i!=common[0])r[n++]=sub(m.vertices[i],shared);
    if(orient(r[0],r[1])<0)std::swap(r[0],r[1]);
    return r;
   };
   auto x=rays(tf),y=rays(tg);
   auto inside=[&](const std::array<Vec,2>& r,Vec q){return orient(r[0],q)>=0 && orient(q,r[1])>=0;};
   return inside(x,y[0]) || inside(x,y[1]) || inside(y,x[0]) || inside(y,x[1]);
  }
  // Noncoplanar edge/face crossings away from the permitted shared vertex.
  auto crosses=[&](const Vec* x,const Vec* y){
   Vec normal=unit(cross(sub(y[1],y[0]),sub(y[2],y[0])));
   for(int i=0;i<3;++i){
    Vec v=x[i],w=x[(i+1)%3];double h0=dot(sub(v,y[0]),normal),h1=dot(sub(w,y[0]),normal);
    // A topologically shared vertex lies EXACTLY on both triangles. A tiny
    // dot-product cancellation error divided by a near-coplanar edge slope
    // must not manufacture an intersection a nanometre away from that vertex.
    if(length(sub(v,shared))==0.)h0=0.;
    if(length(sub(w,shared))==0.)h1=0.;
    if(std::abs(h0-h1)>guard){
     double t=h0/(h0-h1);if(t<0||t>1)continue;
     Vec p=add(v,mul(sub(w,v),t));auto q=closest_triangle(p,y[0],y[1],y[2]);
     if(q.squared<=guard*guard&&length(sub(p,shared))>guard)return true;
    }else if(std::abs(h0)<=guard){
     for(Vec p:{v,w}){auto q=closest_triangle(p,y[0],y[1],y[2]);
      if(q.squared<=guard*guard&&length(sub(p,shared))>guard)return true;}
     int drop=0;for(int j=1;j<3;++j)if(std::abs(normal[j])>std::abs(normal[drop]))drop=j;
     int u=(drop+1)%3,z=(drop+2)%3;Vec e=sub(w,v);
     for(int j=0;j<3;++j){Vec s=y[j],r=sub(y[(j+1)%3],s),d=sub(s,v);
      double det=e[u]*r[z]-e[z]*r[u];if(std::abs(det)<=guard*(1+length(e)+length(r)))continue;
      double t=(d[u]*r[z]-d[z]*r[u])/det,k=(d[u]*e[z]-d[z]*e[u])/det;
      if(t>=0&&t<=1&&k>=0&&k<=1&&length(sub(add(v,mul(e,t)),shared))>guard)return true;
     }
    }
   }return false;
  };
  return crosses(a,b)||crosses(b,a);
 };
 for(int f=0;f<nf;++f){
  Vec flo{{INFINITY,INFINITY,INFINITY}},fhi{{-INFINITY,-INFINITY,-INFINITY}};
  for(int v:m.triangles[f].v)for(int a=0;a<3;++a){flo[a]=std::min(flo[a],m.vertices[v][a]);fhi[a]=std::max(fhi[a],m.vertices[v][a]);}
  std::vector<int> todo{0};
  while(!todo.empty()){
   const Node& node=m.nodes[todo.back()];todo.pop_back();bool overlap=true;
   for(int a=0;a<3;++a)overlap&=!(flo[a]>node.hi[a]||fhi[a]<node.lo[a]);
   if(!overlap)continue;
   if(node.count){for(int k=0;k<node.count;++k){int g=m.order[node.first+k];
    if(g>f && forbidden_intersection(f,g))throw std::invalid_argument("self-intersection between triangles "+std::to_string(f)+" and "+std::to_string(g));
   }}else {todo.push_back(node.left);todo.push_back(node.right);}
  }
 }

 if(m.report.max_depth>32)throw std::invalid_argument("BVH exceeds fixed traversal depth");
 m.report.build_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 return m;
}
} }


// CPU-only check shared by the STL preflight and the compiled MuJoCo importer.
extern "C" int tactile_audit_triangles(const double* xyz,int nv,const int* indices,int nf,
                                        int* normal_edits,char* error,int capacity){
 using namespace tactile::mesh;
 try{
  if(!xyz || !indices || nv<1 || nf<1 || !normal_edits)throw std::invalid_argument("empty triangle input");
  std::vector<Vec> vertices(nv);std::vector<Triangle> faces(nf);
  for(int i=0;i<nv;++i)std::copy_n(xyz+3*i,3,vertices[i].x);
  for(int i=0;i<nf;++i)std::copy_n(indices+3*i,3,faces[i].v);
  auto mesh=build_mesh(std::move(vertices),std::move(faces));
  *normal_edits=mesh.report.repaired_faces+mesh.report.reversed_components;
  return 0;
 }catch(const std::exception& e){if(error && capacity>0)std::snprintf(error,capacity,"%s",e.what());return -1;}
}
