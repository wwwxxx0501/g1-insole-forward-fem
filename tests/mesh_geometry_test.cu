#include <cuda_runtime.h>
#include "mesh_fixtures.h"
#include "cpp/contact/mesh_bvh.cuh"
#include "cpp/contact/mesh_bounds.cuh"
#include "cpp/contact/mesh_face_cache.cuh"
#include "cpp/contact/mesh_context.cuh"
#include "cpp/contact/primitives.cuh"
#include "nlohmann-3.11.3.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <functional>
#include <stdexcept>
#include <string>
using namespace tactile::mesh;
using nlohmann::json;
static void require(bool ok,const std::string& why){if(!ok)throw std::runtime_error(why);}
static void cuda_ok(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct DeviceMesh {
 MeshView v;std::vector<void*> memory;
 template<class T>const T* copy(const std::vector<T>& x){T* p=nullptr;cuda_ok(cudaMalloc(&p,x.size()*sizeof(T)));memory.push_back(p);
  cuda_ok(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
 explicit DeviceMesh(const HostMesh& h){v=h.view();v.vertices=copy(h.vertices);v.triangles=copy(h.triangles);
  v.nodes=copy(h.nodes);v.order=copy(h.order);v.face_normal=copy(h.face_normal);v.edge_normal=copy(h.edge_normal);v.vertex_normal=copy(h.vertex_normal);
  v.edge_other_vertex=copy(h.edge_other_vertex);v.edge_key=copy(h.edge_key);
  v.vertex_offsets=copy(h.vertex_offsets);v.vertex_neighbors=copy(h.vertex_neighbors);
  v.face_patch=copy(h.face_patch);v.vertex_flat=copy(h.vertex_flat);
  if(!h.support_normal.empty()){v.support_normal=copy(h.support_normal);v.support_offset=copy(h.support_offset);}}
 ~DeviceMesh(){for(void* p:memory)cudaFree(p);}
};
__global__ void queries(MeshView m,int n,const Vec* p,Jet* out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=closest(m,p[i]);}
__global__ void bounds_kernel(MeshView m,const Vec* p,Interval* out){if(threadIdx.x==0)*out=hull_mesh(m,p,6);}
__global__ void advance_kernel(MeshView m,const Vec* p,const Vec* delta,Advance* out){if(threadIdx.x==0)*out=conservative_advance(m,p,delta);}
static HostMesh built(mesh_test::Input x){return build_mesh(std::move(x.v),std::move(x.t));}
static json report;
static void run(const std::string& name,std::function<void(json&)> f){
 json row;try{f(row);row["pass"]=true;}catch(const std::exception& e){row["pass"]=false;row["error"]=e.what();}
 report["tests"][name]=row;std::cout<<name<<": "<<(row["pass"].get<bool>()?"PASS":"FAIL")<<std::endl;
}
int main(int argc,char** argv)try {
 report["scope"]="P0/P1 standalone original-surface geometry; NOT plugin/FEM grasp certification";
 run("reserved_kind_rejects_unbound",[](json& j){
  tactile::Shape s{tactile::Mesh,0,0,0,{}};tactile::V p{{2,3,4}};
  require(!std::isfinite(tactile::sdf(s,p).d),"unbound mesh became analytic geometry");
  require(!std::isfinite(tactile::hull_gap(s,&p,1).lo),"unbound hull accepted");
 });
 auto box=built(mesh_test::box());
 run("input_rejections_and_orientation",[](json& j){
  auto rejects=[&](std::string name,mesh_test::Input x){
   try{built(std::move(x));throw std::runtime_error("input accepted: "+name);}
   catch(const std::invalid_argument& e){j[name]=e.what();}
  };
  rejects("empty",{});
  auto x=mesh_test::box();x.t.pop_back();rejects("open_mesh",x);
  x=mesh_test::box();x.t.push_back(x.t[0]);rejects("nonmanifold_edge",x);
  x=mesh_test::box();x.v[0][0]=NAN;rejects("nan",x);
  x=mesh_test::box();x.t[0].v[0]=999;rejects("bad_index",x);
  x=mesh_test::box();for(auto& v:x.v)v=mul(v,1.e6);rejects("scale",x);
  x=mesh_test::box();x.t.resize(200001,x.t[0]);rejects("triangle_cap",x);
  x=mesh_test::box();x.t={{{0,0,0}}};rejects("only_degenerate",x);
  x=mesh_test::box();x.t={x.t[0]};rejects("single_triangle",x);
  x=mesh_test::box();for(auto& t:x.t)std::swap(t.v[1],t.v[2]);auto reversed=built(x);
  require(reversed.report.reversed_components==1,"inward component not repaired");
  require(std::abs(reversed.report.volume_mm3-8)<1.e-12,"reversed volume");
  x=mesh_test::box();std::swap(x.t[0].v[1],x.t[0].v[2]);auto one=built(x);
  require(one.report.repaired_faces>0,"local winding not repaired");
  x=mesh_test::box();x.t.push_back({{0,0,0}});auto clean=built(x);
  require(clean.report.removed_degenerate==1 && clean.triangles.size()==12,"degenerate accounting");
  x=mesh_test::box();auto other=mesh_test::box();
  for(auto v:other.v)x.v.push_back(add(v,{{.5,.2,.1}}));
  for(auto t:other.t){for(int& v:t.v)v+=8;x.t.push_back(t);}
  rejects("intersecting_closed_shells",x);
  x=mesh_test::box(2,2,2);other=mesh_test::box();
  for(auto v:other.v)x.v.push_back(v);
  for(auto t:other.t){for(int& v:t.v)v+=8;x.t.push_back(t);}
  auto cavity=built(x);
  require(std::abs(cavity.report.volume_mm3-56)<1.e-10,"nested cavity orientation/volume");
  require(closest(cavity.view(),{{0,0,0}}).d>0,"cavity sign wrong");
  require(closest(cavity.view(),{{1.5,0,0}}).d<0,"solid shell sign wrong");
  j["nested_cavity_volume_mm3"]=cavity.report.volume_mm3;
  j["degenerate_removed"]=1;
 });
 std::mt19937_64 rng(20261209);std::uniform_real_distribution<double> random(-3,3);
 std::vector<Vec> points(10000);for(auto& p:points)p={{random(rng),random(rng),random(rng)}};
 run("box_10000_signed_distance_normal", [&](json& j){
  tactile::Shape s{tactile::Box,0,0,0,{{1,1,1}}};double de=0,ne=0,he=0;
  for(Vec p:points){auto x=closest(box.view(),p);auto a=tactile::sdf(s,tactile::V{{p[0],p[1],p[2]}});
   require(x.valid,"invalid query");de=std::max(de,std::abs(x.d-a.d));
   for(int k=0;k<3;++k)ne=std::max(ne,std::abs(x.n[k]-a.n[k]));
   for(int k=0;k<9;++k)he=std::max(he,std::abs(x.H[k]-a.H[k]));
  }
  j["max_d_mm"]=de;j["max_normal_abs"]=ne;j["max_hessian_abs"]=he;
  require(de<1.e-9&&ne<1.e-12,"box analytic distance/normal mismatch");
  require(he<1.e-9,"box analytic Hessian mismatch");
 });
 run("nonconvex_L_and_through_hole",[](json& j){
  auto l=built(mesh_test::voxels({{0,0,0},{1,0,0},{0,1,0}}));
  auto q=closest(l.view(),{{1.25,1.25,.5}});
  require(q.valid && q.d>0,"L notch filled");
  // Convex hull of this L prism has x+y<=3. p is inside that hull.
  require(1.25+1.25<3,"L convex-hull witness");
  std::vector<std::array<int,3>> cells;
  for(int a=0;a<3;++a)for(int b=0;b<3;++b)if(a!=1||b!=1)cells.push_back({a,b,0});
  auto ring=built(mesh_test::voxels(cells));auto h=closest(ring.view(),{{1.5,1.5,.5}});
  require(h.valid&&std::abs(h.d-.5)<1.e-12,"hole sealed");
  j["L_notch_d_mm"]=q.d;j["hole_d_mm"]=h.d;j["hull_contains_both_witnesses"]=true;
 });
 run("quantized_rotated_polar_sphere_shared_vertices",[](json& j){
  auto input=mesh_test::sphere(192);
  double c=cos(.371),s=sin(.371);
  for(auto& v:input.v){
   Vec t={{c*v[0]-s*v[1],s*v[0]+c*v[1],v[2]}};
   for(int k=0;k<3;++k)v[k]=1000.*double(float(t[k]*.001));
  }
  auto mesh=built(std::move(input));
  require(mesh.report.components==1&&mesh.report.volume_mm3>0,"valid float-quantized sphere rejected");
  require(closest(mesh.view(),{{10,0,0}}).d>0,"sphere sign after validation");
  j["triangles"]=mesh.triangles.size();j["host_build_ms"]=mesh.report.build_ms;
 });
 run("feature_hessian_finite_difference", [&](json& j){
  std::vector<Vec> p={{{.2,.3,1.5}},{{1.5,1.7,.2}},{{1.5,1.7,1.9}},{{.2,.3,-.5}}};
  double maxerr=0;json types=json::array();
  for(Vec a:p){auto base=closest(box.view(),a);double err2=0,ref2=0;
   for(int k=0;k<3;++k){Vec plus=a,minus=a;plus[k]+=1.e-3;minus[k]-=1.e-3;
    auto hi=closest(box.view(),plus),lo=closest(box.view(),minus);
    for(int i=0;i<3;++i){double fd=(hi.n[i]-lo.n[i])/.002,h=base.H[3*i+k];err2+=(fd-h)*(fd-h);ref2+=h*h;}
   }
   double e=std::sqrt(ref2)>1.e-12?std::sqrt(err2)/std::sqrt(ref2):std::sqrt(err2);maxerr=std::max(maxerr,e);
   types.push_back(int(base.feature));
  }
  j["feature_types"]=types;j["max_relative_error_h_1e3_mm"]=maxerr;
  require(maxerr<1.e-6,"Hessian central difference gate");
 });
 run("coplanar_triangulation_has_zero_curvature",[&](json& j){
  double maxnormal=0,maxH=0;
  // Cross the triangulation diagonal on the top box face.
  for(int k=0;k<=200;++k){Vec p{{-.8+1.6*k/200.,-.8+1.6*k/200.,1.003}};
   auto x=closest(box.view(),p);require(x.valid,"invalid seam");
   maxnormal=std::max(maxnormal,length(sub(x.n,{{0,0,1}})));
   for(double h:x.H)maxH=std::max(maxH,std::abs(h));
  }
  j["normal_error"]=maxnormal;j["max_curvature"]=maxH;
  require(maxnormal<1.e-12&&maxH<1.e-10,"artificial diagonal ridge");
 });
 run("cached_triangle_is_only_upper_bound",[&](json& j){
  double e=0;for(auto p:points){auto a=closest(box.view(),p),b=closest(box.view(),p,0);e=std::max(e,std::abs(a.d-b.d));}
  j["max_d_difference_mm"]=e;require(e<1.e-12,"cache skipped better feature");
 });
 run("sphere_8_16_32_convergence",[](json& j){
  std::vector<double> errors;
  for(int n:{8,16,32}){
   auto s=built(mesh_test::sphere(n));double sagitta=0,max_error=0;
   for(auto t:s.triangles){
    auto origin=closest_triangle(Vec{},s.vertices[t.v[0]],s.vertices[t.v[1]],s.vertices[t.v[2]]);
    sagitta=std::max(sagitta,5.-sqrt(origin.squared));
   }
   std::mt19937_64 rng(20261209);std::uniform_real_distribution<double> u(-1,1),r(0,8);
   for(int k=0;k<1000;++k){
    Vec d=unit(Vec{{u(rng),u(rng),u(rng)}}),p=mul(d,r(rng));
    auto got=closest(s.view(),p);require(got.valid,"sphere invalid signed query");
    max_error=std::max(max_error,std::abs(got.d-(length(p)-5.)));
   }
   errors.push_back(sagitta);j[std::to_string(n)]={{"actual_max_sagitta_mm",sagitta},{"max_1000_signed_query_error_mm",max_error}};
   require(max_error<=sagitta+1.e-12,"sphere error exceeds actual chordal surface deviation");
  }
  j["ratio_8_to_16"]=errors[0]/errors[1];j["ratio_16_to_32"]=errors[1]/errors[2];
  j["criterion"]="User-approved: error <= actual maximum sagitta + 1e-12 mm, with second-order convergence.";
  require(errors[0]/errors[1]>3.5&&errors[1]/errors[2]>3.5,"no second-order sphere convergence");
 });
 run("cylinder_planar_side_and_rim",[](json& j){
  auto c=built(mesh_test::cylinder(32));double pi=acos(-1.),phi=pi/32.;
  Vec n{{cos(phi),sin(phi),0}},edge{{3*cos(phi)*cos(phi),3*cos(phi)*sin(phi),2}};
  Vec p=add(edge,add(mul(n,.7),{{0,0,.8}}));auto x=closest(c.view(),p);
  double expected=hypot(.7,.8);j["rim_error_mm"]=std::abs(x.d-expected);j["feature"]=int(x.feature);
  require(std::abs(x.d-expected)<1.e-12&&x.feature==Feature::Edge,"polygonal cylinder rim");
  auto side=closest(c.view(),add(mul(n,3*cos(phi)),mul(n,.5)));
  require(side.feature==Feature::Face&&std::abs(side.d-.5)<1.e-12,"polygonal planar side");
 });
 run("hull_triangle_interval_and_reverse_features",[&](json& j){
  Vec tri[3]={{{-2,-2,0}},{{2,-2,0}},{{0,2,0}}};
  Vec p[6]={{{-.5,-.5,1}},{{.5,-.5,1}},{{0,.5,1}},{{-.5,-.5,2}},{{.5,-.5,2}},{{0,.5,2}}};
  auto b=hull_triangle(p,6,tri);j["lower"]=b.lower;j["upper"]=b.upper;
  require(b.valid&&b.lower<=1&&b.upper>=1&&b.upper-b.lower<1.e-9,"distance not enclosed");
  // Object triangle pierces a large skin triangle while skin vertices are far.
  Vec skin[3]={{{-5,-5,0}},{{5,-5,0}},{{0,5,0}}};
  Vec needle[3]={{{0,0,-1}},{{.1,0,1}},{{0,.1,1}}};
  auto hit=hull_triangle(skin,3,needle);
  require(hit.valid&&hit.lower==0&&hit.upper<1.e-9,"reverse feature crossing missed");
  j["crossing_lower"]=hit.lower;j["crossing_upper"]=hit.upper;
 });
 run("mesh_hull_and_thin_wall_advancement",[](json& j){
  auto wall=built(mesh_test::box(.075,2,2));
  Vec p[3]={{{-1,-.1,-.1}},{{-1,.1,-.1}},{{-1,0,.1}}},delta[3]={{{2,0,0}},{{2,0,0}},{{2,0,0}}};
  auto a=conservative_advance(wall.view(),p,delta);double toi=(1.-.075)/2;
  j["debug_alpha"]=a.alpha;j["debug_valid"]=a.valid;j["debug_full"]=a.full;j["debug_iterations"]=a.iterations;
  require(a.valid&&!a.full&&a.alpha<toi&&a.alpha>toi-1.e-8,"blade CCD unsafe or ineffective");
  Vec swept[6];for(int k=0;k<3;++k){swept[k]=p[k];swept[k+3]=add(p[k],delta[k]);}
  auto crossing=hull_mesh(wall.view(),swept,6);
  require(crossing.valid&&!(crossing.lower>0),"swept crossing certified safe");
  DeviceMesh device(wall);

  auto gp=device.copy(std::vector<Vec>(p,p+3)),gd=device.copy(std::vector<Vec>(delta,delta+3));
  auto gs=device.copy(std::vector<Vec>(swept,swept+6));
  Advance *ga;Interval *gb;
  cuda_ok(cudaMalloc(&ga,sizeof(Advance)));cuda_ok(cudaMalloc(&gb,sizeof(Interval)));
  advance_kernel<<<1,32>>>(device.v,gp,gd,ga);

  bounds_kernel<<<1,32>>>(device.v,gs,gb);

  cuda_ok(cudaDeviceSynchronize());
  Advance actual;Interval actual_cross;
  cuda_ok(cudaMemcpy(&actual,ga,sizeof(actual),cudaMemcpyDeviceToHost));
  cuda_ok(cudaMemcpy(&actual_cross,gb,sizeof(actual_cross),cudaMemcpyDeviceToHost));
  cudaFree(ga);cudaFree(gb);
  require(actual.valid&&!actual.full&&actual.alpha<toi&&actual.alpha>toi-1.e-8,"GPU blade CCD");
  require(actual_cross.valid&&!(actual_cross.lower>0),"GPU swept blade falsely separated");
  j["gpu_blade_safe_alpha"]=actual.alpha;j["gpu_swept_lower"]=actual_cross.lower;
  j["blade_width_mm"]=.15;j["safe_alpha"]=a.alpha;j["exact_toi"]=toi;j["iterations"]=a.iterations;
  auto rotated_input=mesh_test::box(.25,2,2);
  const double cs=sqrt(.5);
  auto rotate=[&](Vec v){return Vec{{cs*(v[0]-v[2]),v[1],cs*(v[0]+v[2])}};};
  for(auto& v:rotated_input.v)v=rotate(v);
  auto rotated=built(rotated_input);Vec rp[3],rd[3];
  for(int i=0;i<3;++i){rp[i]=rotate(p[i]);rd[i]=rotate(delta[i]);}
  auto inclined=conservative_advance(rotated.view(),rp,rd);
  require(inclined.valid&&!inclined.full&&inclined.alpha<.375&&inclined.alpha>.375-1.e-8,"45-degree wall CCD");
  j["inclined_45_safe_alpha"]=inclined.alpha;
  auto thick=built(mesh_test::box(.25,2,2));auto t=conservative_advance(thick.view(),p,delta);
  require(t.valid&&!t.full&&t.alpha<.375&&t.alpha>.375-1.e-8,"0.5mm wall");
  for(auto& d:delta)d={{-.1,0,0}};
  auto clear=conservative_advance(wall.view(),p,delta);require(clear.valid&&clear.full&&clear.alpha==1,"clear sweep rejected");
 });

 run("per_face_candidate_cache_and_overflow",[&](json& j){
  Vec face[3]={{{-.8,-.8,1.003}},{{.8,-.8,1.003}},{{0,.8,1.003}}};int ids[128];
  auto cache=build_face_cache(box.view(),face,.005,ids,128);
  require(cache.valid,"face not certified");
  double de=0,ne=0;
  for(int a=0;a<=20;++a)for(int b=0;b<=20-a;++b){
   Vec p=add(mul(face[0],a/20.),add(mul(face[1],b/20.),mul(face[2],1.-(a+b)/20.)));
   auto ref=closest(box.view(),p),got=cached_sample(box.view(),cache,ids,p);
   require(got.valid,"cache invalid on face");
   de=std::max(de,std::abs(ref.d-got.d));ne=std::max(ne,length(sub(ref.n,got.n)));
  }
  j["candidates"]=cache.count;j["max_d_mm"]=de;j["max_normal_error"]=ne;
  require(de<1.e-12&&ne<1.e-12,"candidate list incomplete");
  Vec shifted[3];for(int k=0;k<3;++k)shifted[k]=add(face[k],{{.001,0,0}});
  auto reused=build_face_cache(box.view(),shifted,.005,ids,128,&cache);
  require(reused.valid&&reused.reused==1,"covered candidate cache was not reused");
  for(int k=0;k<3;++k)shifted[k]=add(face[k],{{.2,0,0}});
  auto refreshed=build_face_cache(box.view(),shifted,.005,ids,128,&cache);
  require(refreshed.valid&&refreshed.reused==0,"uncovered candidate cache was reused");
  j["safe_reuse"]=true;j["movement_forced_refresh"]=true;
  for(int k=0;k<3;++k)shifted[k]=add(face[k],{{0,0,-.0001}});
  auto safe=build_face_cache(box.view(),shifted,.005,ids,128,&cache);
  auto exact=hull_mesh(box.view(),shifted,3);
  require(safe.valid && safe.continuous_lower<=exact.upper,"cached certificate exceeds actual separation");
  for(int k=0;k<3;++k)shifted[k]=add(face[k],{{0,0,-.004}});
  auto crossing=build_face_cache(box.view(),shifted,.005,ids,128,&cache);
  require(!crossing.valid,"cached certificate accepted a crossing face");
  j["lipschitz_certificate_safe"]=true;j["cached_crossing_rejected"]=true;

  int one[1];auto overflow=build_face_cache(box.view(),face,.005,one,1);
  require(overflow.overflow&&!overflow.valid,"cache overflow silently accepted");
  auto stale=cached_sample(box.view(),cache,ids,{{0,0,.5}});
  require(!stale.valid,"stale/inside point inherited exterior certificate");
 });
 run("feature_seed_interval_and_intersection",[](json& j){
  Vec a[3]={{{0,0,0}},{{1,0,0}},{{0,1,0}}};
  int checked=0;
  for(double z:{1.e-9,1.e-6,.001,.1,.5}){
   Vec b[3]={{{.15,.1,z}},{{1.15,.1,z}},{{.15,1.1,z}}};
   auto old=hull_triangle(a,3,b),now=hull_triangle(a,3,b,96,INFINITY,true);
   require(old.valid&&now.valid,"invalid seeded separated interval");
   require(now.lower>0&&now.lower<=z&&now.upper>=z,"seed interval excludes exact parallel distance");
   ++checked;
  }
  Vec b[3]={{{.15,.1,0}},{{1.15,.1,0}},{{.15,1.1,0}}};
  auto coplanar=hull_triangle(a,3,b,96,INFINITY,true);
  require(!(coplanar.lower>0),"coplanar intersection got positive certificate");
  Vec c[3]={{{.25,.25,-.5}},{{.25,.25,.5}},{{.75,.25,.1}}};
  auto crossing=hull_triangle(a,3,c,96,INFINITY,true);
  require(!(crossing.lower>0),"crossing triangles got positive certificate");
  j["exact_parallel_gaps_checked"]=checked;j["intersection_cases"]=2;
 });
 run("cached_swept_Hausdorff_guard",[](json& j){
  FaceCache face;face.valid=true;face.continuous_lower=1.;
  face.face[0]={{-.1,-.1,2}};face.face[1]={{.1,-.1,2}};face.face[2]={{0,.1,2}};
  DeviceContext c;c.faces=&face;c.face_count=1;Vec points[6];
  for(int i=0;i<6;++i){points[i]=face.face[i%3];if(i>=3)points[i][2]-=.2;}
  double b=cached_sweep_lower(&c,0,points);require(b>0.&&b<=.8,"invalid swept lower bound");
  points[5][2]=.5;require(!(cached_sweep_lower(&c,0,points)>0.),"crossing sweep incorrectly reused certificate");
  points[5]={{NAN,0,2}};require(!(cached_sweep_lower(&c,0,points)>0.),"NaN sweep certified");
  j["positive_lower"]=b;j["crossing_and_nonfinite_fail_closed"]=true;
 });
 run("100k_triangle_build_stress",[](json& j){
  auto s=built(mesh_test::sphere(160));
  j["faces"]=s.triangles.size();j["vertices"]=s.vertices.size();
  j["build_ms"]=s.report.build_ms;j["max_depth"]=s.report.max_depth;
  j["half_second_build_goal_met"]=s.report.build_ms<500.;
  auto q=closest(s.view(),{{0,0,5.003}});
  require(q.valid&&std::abs(q.d-.003)<1.e-12,"large BVH wrong query");
 });
 run("GPU_10000_queries_and_event_timing",[&](json& j){
  DeviceMesh d(box);Vec* p=nullptr;Jet* out=nullptr;
  cuda_ok(cudaMalloc(&p,points.size()*sizeof(Vec)));cuda_ok(cudaMalloc(&out,points.size()*sizeof(Jet)));
  cuda_ok(cudaMemcpy(p,points.data(),points.size()*sizeof(Vec),cudaMemcpyHostToDevice));
  queries<<<(points.size()+127)/128,128>>>(d.v,points.size(),p,out);cuda_ok(cudaDeviceSynchronize());
  cudaEvent_t start,stop;cuda_ok(cudaEventCreate(&start));cuda_ok(cudaEventCreate(&stop));
  cuda_ok(cudaEventRecord(start));for(int k=0;k<100;++k)queries<<<(points.size()+127)/128,128>>>(d.v,points.size(),p,out);
  cuda_ok(cudaEventRecord(stop));cuda_ok(cudaEventSynchronize(stop));float ms;cuda_ok(cudaEventElapsedTime(&ms,start,stop));
  std::vector<Jet> actual(points.size());cuda_ok(cudaMemcpy(actual.data(),out,actual.size()*sizeof(Jet),cudaMemcpyDeviceToHost));
  double error=0;for(size_t k=0;k<points.size();++k){auto ref=closest(box.view(),points[k]);
   require(actual[k].valid,"GPU invalid");error=std::max(error,std::abs(ref.d-actual[k].d));
  }
  j["max_host_device_distance_error_mm"]=error;j["CUDA_Event_10000_queries_ms"]=ms/100.;
  j["timing_scope"]="standalone geometry kernel, excludes transfer; NOT FEM step or grasp";
  cudaEventDestroy(start);cudaEventDestroy(stop);cudaFree(p);cudaFree(out);
  require(error<1.e-12,"host/device mismatch");
 });
 report["passed"]=0;report["failed"]=0;
 for(auto& item:report["tests"].items()){if(item.value()["pass"].get<bool>())report["passed"]=report["passed"].get<int>()+1;else report["failed"]=report["failed"].get<int>()+1;}
 if(argc>1){std::ofstream file(argv[1]);file<<report.dump(2)<<"\n";}
 std::cout<<report.dump(2)<<std::endl;return report["failed"].get<int>()?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}

