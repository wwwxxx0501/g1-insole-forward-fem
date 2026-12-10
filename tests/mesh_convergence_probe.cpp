// Local elastic Schur-response diagnostic, NOT a replacement FEM solver.
// Reuses the production IPC barrier and exact triangle-surface geometry.
// Demonstrates whether the proposed single-nearest-surface residual can have
// a stationary point under simultaneous concave-wall contact.
#include "mesh_fixtures.h"
#include "cpp/contact/mesh_bvh.cuh"
#include "cpp/contact/primitives.cuh"
#include "nlohmann-3.11.3.hpp"
#include <fstream>
#include <iostream>
using namespace tactile::mesh;
using nlohmann::json;
int main(int argc,char** argv){
 auto in=mesh_test::voxels({{0,0,0},{1,0,0},{0,1,0}});
 auto mesh=build_mesh(in.v,in.t);
 const double gap=.003,dh=.005,area=.01,elastic_k=1.;
 auto load=tactile::barrier(gap,area,dh);
 Vec expected{{1+gap,1+gap,.5}};
 Vec rest{{expected[0]-load.pressure/elastic_k,expected[1]-load.pressure/elastic_k,.5}};
 auto evaluate=[&](Vec p){
  auto g=closest(mesh.view(),p);auto b=tactile::barrier(g.d,area,dh);
  Vec r=sub(mul(sub(p,rest),elastic_k),mul(g.n,b.pressure));
  return std::make_pair(g,r);
 };
 Vec p=expected;
 json rows=json::array();
 for(int k=0;k<32;++k){
  auto [g,r]=evaluate(p);auto b=tactile::barrier(g.d,area,dh);
  double energy=.5*elastic_k*dot(sub(p,rest),sub(p,rest))+b.energy;
  // In this notch each active nearest feature is a flat face (H=0).
  Vec d=mul(r,-1./elastic_k);
  double normal_part=dot(g.n,r),ratio=b.kn/(elastic_k*(elastic_k+b.kn));
  d=add(d,mul(g.n,ratio*normal_part));
  double alpha=1.;int bt=0;Vec next=p;bool accepted=false;
  for(;bt<32;++bt){
   Vec trial=add(p,mul(d,alpha));auto [t,rr]=evaluate(trial);
   auto barrier=tactile::barrier(t.d,area,dh);
   double e=.5*elastic_k*dot(sub(trial,rest),sub(trial,rest))+barrier.energy;
   // Local basin, positive signed gap, and the original potential.
   if(trial[0]>1 && trial[1]>1 && t.d>0 && e<energy){
    accepted=true;next=trial;break;
   }alpha*=.5;
  }
  rows.push_back({{"iteration",k},{"gap_mm",g.d},{"max_N",std::max(std::abs(r[0]),std::abs(r[1]))},
  {"normal",{g.n[0],g.n[1],g.n[2]}},{"du_inf_mm",std::max(std::abs(next[0]-p[0]),std::abs(next[1]-p[1]))},
  {"alpha",accepted?alpha:0.},{"backtracks",bt},{"accepted",accepted}});
  if(!accepted)break;p=next;
 }
 auto [final_g,final_r]=evaluate(p);
 // With min(gap_x,gap_y), exactly one wall supplies force. On the other axis
 // r = k*(p-rest) >= k*(1-rest), strictly above 1e-3 for every local feasible p.
 double residual_floor=elastic_k*(1-rest[0]);
 // A two-independent-wall assembly has a zero residual at 'expected'.
 double summed_r=std::abs(elastic_k*(expected[0]-rest[0])-load.pressure);
 json result={
 {"scope","local condensed elastic response; not a full three-dimensional FEM acceptance"},
 {"single_nearest_surface_p1b_gate",false},
 {"reason","Single nearest-surface IPC has a nonsmooth energy minimum in simultaneous concave-wall contact; Hessian-only smoothing cannot create a zero of its unchanged residual."},
 {"dh_mm",dh},{"area_mm2",area},{"elastic_diagonal_N_per_mm",elastic_k},
 {"desired_gap_mm",gap},{"rest_xy_mm",{rest[0],rest[1]}},
 {"proven_local_single_surface_residual_floor_N",residual_floor},
 {"required_max_N",.001},{"final_max_N",std::max(std::abs(final_r[0]),std::abs(final_r[1]))},
 {"two_independent_wall_residual_at_symmetric_state_N",summed_r},{"trace",rows},
 {"p2_production_binding_enabled",false}
 };
 if(argc>1){std::ofstream out(argv[1]);out<<result.dump(2)<<"\n";}
 std::cout<<result.dump(2)<<std::endl;
 return residual_floor>.001&&summed_r<1.e-12?0:1;
}

