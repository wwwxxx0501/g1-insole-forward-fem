#include <cuda_runtime.h>
#include "mesh_fixtures.h"
#include "mesh_device_owner.cuh"
#include "nlohmann-3.11.3.hpp"
#include "cpp/runtime/assembly_layout.cuh"
#include "cpp/runtime/ccd_step.cuh"
#include <random>
#include <cstring>
#include <fstream>
#include <iostream>
using namespace tactile::mesh;
struct Query{Vec p[6];};struct Result{double local,lo,hi,fast;};
__global__ void verify_gpu(DeviceContext c,const Query*q,Result*r,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){auto all=hull_mesh(c.mesh,q[i].p,6);r[i]={cached_sweep_candidates_lower(&c,i,q[i].p,6),all.lower,all.upper,cached_sweep_candidates_lower(&c,i,q[i].p,6,true)};}}
void check(bool x,const char*s){if(!x)throw std::runtime_error(s);}
int main(int argc,char**argv)try{
 std::mt19937_64 rng(20261210);std::uniform_real_distribution<double> uni(-1,1);nlohmann::json rows=nlohmann::json::array();int total=0,hits=0,nonpositive=0;
 std::vector<mesh_test::Input> fixtures={mesh_test::box(),mesh_test::cylinder(32),mesh_test::sphere(12),mesh_test::voxels({{0,0,0},{1,0,0},{0,1,0}})};
 int fixture_id=0;for(auto input:fixtures){auto host=build_mesh(input.v,input.t);auto m=host.view();const int n=384,cap=m.nf;std::vector<FaceCache> cache(n);std::vector<int> ids(size_t(n)*cap);std::vector<Query>q(n);
  for(int i=0;i<n;i++){
   int t=i%m.nf;auto tri=m.triangles[t];Vec center=mul(add(add(m.vertices[tri.v[0]],m.vertices[tri.v[1]]),m.vertices[tri.v[2]]),1./3.);Vec normal=m.face_normal[t];Vec u=unit(cross(normal,fabs(normal[0])<.8?Vec{{1,0,0}}:Vec{{0,1,0}})),v=cross(normal,u);
   double gap=.0001+.0045*(.5+.5*uni(rng));Vec c=add(center,mul(normal,gap));Vec base[3]={add(c,mul(u,.002)),add(c,mul(v,.002)),sub(c,mul(add(u,v),.002))};cache[i]=build_face_cache(m,base,.005,ids.data()+size_t(i)*cap,cap);
   if(fixture_id==3 && i%2==0){
    Vec anchor{{1.001+.002*(.5+.5*uni(rng)),1.001+.002*(.5+.5*uni(rng)),.5}};
    base[0]=anchor;base[1]=add(anchor,{{.0004,0,0}});base[2]=add(anchor,{{0,.0004,.0004}});
    cache[i]=build_face_cache(m,base,.005,ids.data()+size_t(i)*cap,cap);
   }
   Vec shift=add(mul(normal,.018*uni(rng)),add(mul(u,.009*uni(rng)),mul(v,.009*uni(rng))));
   for(int j=0;j<3;j++){q[i].p[j]=base[j];q[i].p[j+3]=add(base[j],shift);}
   if(i%19==0){cache[i].candidate_radius=0.;} // Valid early-exit cache has no list proof.
   if(i%23==0){cache[i].overflow=true;}
   if(i%29==0){for(int j=3;j<6;j++)q[i].p[j]=add(q[i].p[j],mul(u,.2));} // Ball containment failure.
  }
  DeviceOwner device(host);auto dc=device.copy(cache);auto di=device.copy(ids);auto dq=device.copy(q);auto dr=device.allocate<Result>(n);DeviceContext ctx{};ctx.mesh=device.view;ctx.faces=const_cast<FaceCache*>(dc);ctx.candidates=const_cast<int*>(di);ctx.face_count=n;ctx.candidate_capacity=cap;
  verify_gpu<<<(n+63)/64,64>>>(ctx,dq,dr,n);check(cudaDeviceSynchronize()==cudaSuccess,"GPU sweep test failed");std::vector<Result>r(n);check(cudaMemcpy(r.data(),dr,n*sizeof(Result),cudaMemcpyDeviceToHost)==cudaSuccess,"result copy failed");int nh=0,np=0;
  for(int i=0;i<n;i++){
   double cpu=candidate_ball_lower(m,cache[i],ids.data()+size_t(i)*cap,q[i].p,6);check(std::abs(cpu-r[i].local)<1.e-10,"CPU/GPU local certificate mismatch");
   if(!(r[i].lo>0.)){np++;check(!(r[i].fast>0.),"CCD-only certificate false positive");check(!(r[i].local>0.),"local certificate false positive vs full BVH");}
   if(r[i].fast>0. && std::isfinite(r[i].hi))check(r[i].fast<=r[i].hi+1.e-10,"CCD-only lower exceeded upper");
   if(r[i].local>0.){nh++;check(r[i].local<=.005+1.e-12,"candidate lower exceeded cap");if(std::isfinite(r[i].hi))check(r[i].local<=r[i].hi+1.e-10,"local lower exceeded global feasible upper");}
  }
  std::vector<Vec> start(3*n),delta(3*n),zero(3*n);std::vector<int> surface(3*n);std::vector<double> distances(n);
  for(int i=0;i<n;i++){auto bound=hull_mesh(m,q[i].p,3);check(bound.lower>0.,"invalid CCD starting fixture");distances[i]=bound.lower;for(int j=0;j<3;j++){start[3*i+j]=q[i].p[j];delta[3*i+j]=sub(q[i].p[j+3],q[i].p[j]);surface[3*i+j]=3*i+j;}}
  auto cx=device.allocate<DeviceContext>(1);cudaMemcpy(cx,&ctx,sizeof(ctx),cudaMemcpyHostToDevice);
  std::vector<double> pose={1,0,0,0,1,0,0,0,1,0,0,0},shape={0,double(reinterpret_cast<unsigned long long>(cx)),0,0,0,0};
  Layout a{};a.kind=tactile::Mesh;a.nface=n;a.nf=3*n;a.tri=device.copy(surface);a.X=reinterpret_cast<const double*>(device.copy(start));a.u=reinterpret_cast<const double*>(device.copy(zero));a.pose=device.copy(pose);a.shape=device.copy(shape);a.dh_mm=.005;
  auto alpha=device.allocate<double>(1);double one=1.;cudaMemcpy(alpha,&one,sizeof(one),cudaMemcpyHostToDevice);auto trial=reinterpret_cast<const double*>(device.copy(delta));
  step_ccd::contact(a,trial,alpha,0,device.copy(distances));check(cudaDeviceSynchronize()==cudaSuccess,"mesh root GPU failure");double step=0.;cudaMemcpy(&step,alpha,sizeof(step),cudaMemcpyDeviceToHost);check(step>0.&&step<=1.,"mesh roots returned invalid prefix");
  for(int i=0;i<n;i++){Vec swept[6];for(int j=0;j<3;j++){swept[j]=q[i].p[j];swept[j+3]=add(swept[j],mul(delta[3*i+j],step));}check(hull_mesh(m,swept,6).lower>0.,"CCD prefix failed full BVH proof");}
  // The mesh result must not depend on which other block lowered alpha first.
  // Simulate different arrival orders by pre-seeding other, non-winning limits.
  a.mesh_pure_ipc=a.mesh_exact_ipc=true;
  auto gaps=device.copy(distances);
  double reference=0.;
  for(double seed:{1.,1.,.37,.29,.53}){
   check(cudaMemcpy(alpha,&seed,sizeof(seed),cudaMemcpyHostToDevice)==cudaSuccess,"seed copy");
   step_ccd::contact(a,trial,alpha,0,gaps);
   double value=0.;
   check(cudaMemcpy(&value,alpha,sizeof(value),cudaMemcpyDeviceToHost)==cudaSuccess,"Pure mesh CCD");
   if(!reference)reference=value;
   check(reference>0. && reference<seed,"nontrivial limiting face required");
   if(std::memcmp(&reference,&value,sizeof(value))){
    std::cerr<<std::hexfloat<<"seed "<<seed<<" reference "<<reference<<" observed "<<value<<"\n";
    throw std::runtime_error("Pure mesh CCD depends on alpha arrival order");
   }
  }
  for(int i=0;i<n;i++){
   Vec swept[6];
   for(int j=0;j<3;j++){swept[j]=q[i].p[j];swept[j+3]=add(swept[j],mul(delta[3*i+j],reference));}
   check(hull_mesh(m,swept,6).lower>0.,"Pure CCD prefix failed full BVH proof");
  }
  check(nh>20,"local certificate never used");total+=n;hits+=nh;nonpositive+=np;fixture_id++;rows.push_back({{"mesh_triangles",m.nf},{"queries",n},{"pure_alpha",reference},{"local_hits",nh},{"full_nonpositive",np},{"false_positives",0}});
 }
 // A wholly interior query must not inherit an exterior cache's unsigned distance.
 auto box=build_mesh(mesh_test::box().v,mesh_test::box().t);auto m=box.view();std::vector<int>ids(m.nf);Vec skin[3]={{{1.002,0,0}},{{1.002,.002,0}},{{1.002,0,.002}}};auto b=build_face_cache(m,skin,.005,ids.data(),m.nf);Vec inside[3]={{{.99,0,0}},{{.99,.002,0}},{{.99,0,.002}}};check(candidate_ball_lower(m,b,ids.data(),inside,3)==0.,"unsigned interior cache reuse");
 nlohmann::json out={{"pass",true},{"queries",total},{"local_hits",hits},{"full_nonpositive",nonpositive},{"false_positives",0},{"interior_bridge_rejected",true},{"rows",rows}};if(argc>1)std::ofstream(argv[1])<<out.dump(2);std::cout<<out.dump(2)<<"\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
