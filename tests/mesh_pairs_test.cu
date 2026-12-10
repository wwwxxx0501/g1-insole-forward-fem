#include <cuda_runtime.h>
#include "mesh_fixtures.h"
#include "mesh_device_owner.cuh"
#include "cpp/contact/mesh_pairs.cuh"
#include "cpp/contact/primitives.cuh"
#include "cpp/contact/friction_potential.cuh"
#include "nlohmann-3.11.3.hpp"
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace tactile::mesh;
using nlohmann::json;
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Field {Vec force{};double K[9]={},energy=0,min_gap=INFINITY;int pairs=0;bool valid=false;};
TM_HD Field contact_field(MeshView m,Vec p,const int* candidates,int count,double area=.01,double curvature_radius=0.){
 ContactPair pairs[16];auto result=contact_pairs(m,p,candidates,count,.005,pairs,16);
 Field out;out.valid=result.valid;if(!result.valid)return out;out.pairs=result.count;
 for(int k=0;k<result.count;++k){
  auto g=pairs[k].gap;auto b=tactile::barrier(g.d,area);
  out.force=add(out.force,mul(g.n,b.pressure));out.energy+=b.energy;out.min_gap=fmin(out.min_gap,g.d);
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)
   out.K[3*i+j]+=b.kn*g.n[i]*g.n[j]-b.pressure*g.H[3*i+j]*(curvature_radius>0?fmin(1.,g.d/curvature_radius):1.);
 }return out;
}
static Vec solve3(const double* input,Vec b){
 double a[3][4];for(int i=0;i<3;++i){for(int j=0;j<3;++j)a[i][j]=input[3*i+j];a[i][3]=b[i];}
 for(int k=0;k<3;++k){int pivot=k;for(int i=k+1;i<3;++i)if(std::abs(a[i][k])>std::abs(a[pivot][k]))pivot=i;
  check(std::abs(a[pivot][k])>1.e-15,"singular local tangent");
  for(int j=k;j<4;++j)std::swap(a[k][j],a[pivot][j]);
  double v=a[k][k];for(int j=k;j<4;++j)a[k][j]/=v;
  for(int i=0;i<3;++i)if(i!=k){double c=a[i][k];for(int j=k;j<4;++j)a[i][j]-=c*a[k][j];}
 }return {{a[0][3],a[1][3],a[2][3]}};
}
static double inf(Vec v){return std::max({std::abs(v[0]),std::abs(v[1]),std::abs(v[2])});}
static json newton(MeshView m,const std::vector<int>& ids,Vec initial,Vec desired,bool analytic_box=false,bool curvature_cap=false){
 auto desired_contact=contact_field(m,desired,ids.data(),ids.size());check(desired_contact.valid,"invalid desired state");
 const double stiffness=1.;Vec rest=sub(desired,mul(desired_contact.force,1./stiffness)),p=initial;
 json trace=json::array();double final=INFINITY;bool done=false;
 for(int k=0;k<=32;++k){
  Field contact;
  if(analytic_box){
   auto g=tactile::sdf(tactile::Shape{tactile::Box,0,0,0,{{1,1,1}}},tactile::V{{p[0],p[1],p[2]}});
   auto b=tactile::barrier(g.d,.01);contact.valid=g.d>0;contact.min_gap=g.d;contact.energy=b.energy;contact.pairs=1;
   for(int i=0;i<3;++i){contact.force[i]=b.pressure*g.n[i];for(int j=0;j<3;++j)contact.K[3*i+j]=b.kn*g.n[i]*g.n[j]-b.pressure*g.H[3*i+j];}
  }else contact=contact_field(m,p,ids.data(),ids.size(),.01,curvature_cap?.005:0.);
  check(contact.valid,"invalid contact field");
  Vec r=sub(mul(sub(p,rest),stiffness),contact.force);final=inf(r);
  json row={{"iteration",k},{"max_N",final},{"pairs",contact.pairs},{"min_gap_mm",contact.min_gap}};
  if(final<=1.e-3){row["du_inf_mm"]=0;trace.push_back(row);done=true;break;}
  if(k==32){trace.push_back(row);break;}
  double K[9];for(int i=0;i<9;++i)K[i]=contact.K[i]+(i%4==0?stiffness:0.);
  Vec direction=solve3(K,mul(r,-1.));double scale=std::min(1.,.05/std::max(inf(direction),1.e-30));direction=mul(direction,scale);
  auto safe=conservative_advance(m,&p,&direction,1);
  check(safe.valid,"CCD rejected starting state");
  double alpha=safe.full?1.:.8*safe.alpha;
  double energy=.5*stiffness*dot(sub(p,rest),sub(p,rest))+contact.energy;
  bool accepted=false;int bt=0;
  for(;bt<32;++bt){
   Vec trial=add(p,mul(direction,alpha));
   auto c=contact_field(m,trial,ids.data(),ids.size());auto signed_gap=closest(m,trial);
   double E=.5*stiffness*dot(sub(trial,rest),sub(trial,rest))+c.energy;
   if(c.valid&&signed_gap.valid&&signed_gap.d>0&&E<=energy+1.e-4*alpha*dot(r,direction)){
    p=trial;accepted=true;break;
   }alpha*=.5;
  }
  row["du_inf_mm"]=accepted?alpha*inf(direction):0.;row["alpha"]=alpha;row["backtracks"]=bt;trace.push_back(row);
  if(!accepted)break;
 }
 return {{"pass",done},{"iterations",int(trace.size())-1},{"final_max_N",final},{"trace",trace}};
}
__global__ void pairs_gpu(MeshView m,Vec p,const int* ids,int count,Field* out){if(threadIdx.x==0)*out=contact_field(m,p,ids,count);}
int main(int argc,char** argv)try{
 json report;report["scope"]="P1 contact-assembly/local-elastic-response gates; whole-pad FEM/plugin/P3 sliding remain separate";
 auto build=[](mesh_test::Input x){return build_mesh(x.v,x.t);};
 auto all=[](const HostMesh& m){std::vector<int> ids(m.triangles.size());std::iota(ids.begin(),ids.end(),0);return ids;};
 auto box=build(mesh_test::box());auto ids=all(box);
 Vec edge{{1+.003/sqrt(2.),1+.003/sqrt(2.),.25}};
 report["convex_90_edge"]=newton(box.view(),ids,{{1.0045,1.0045,.25}},edge);
 report["analytic_box_same_geometry"]=newton(box.view(),ids,{{1.0045,1.0045,.25}},edge,true);
 auto L=build(mesh_test::voxels({{0,0,0},{1,0,0},{0,1,0}}));auto li=all(L);
 report["concave_90_two_wall"]=newton(L.view(),li,{{1.0045,1.004, .5}},{{1.003,1.003,.5}});
 auto at=contact_field(L.view(),{{1.003,1.003,.5}},li.data(),li.size());check(at.valid&&at.pairs==2,"concave faces missing or duplicated");
 std::vector<std::array<int,3>> vox;
 for(int x=0;x<2;++x)for(int y=0;y<2;++y)for(int z=0;z<2;++z)if(!(x==1&&y==1&&z==1))vox.push_back({x,y,z});
 auto notch=build(mesh_test::voxels(vox));auto ni=all(notch);
 report["concave_three_wall"]=newton(notch.view(),ni,{{1.0045,1.004,1.0042}},{{1.003,1.003,1.003}});
 auto nt=contact_field(notch.view(),{{1.003,1.003,1.003}},ni.data(),ni.size());check(nt.valid&&nt.pairs==3,"three-wall contact count");
 report["virtual_curvature_cap_convex"]=newton(box.view(),ids,{{1.0045,1.0045,.25}},edge,false,true);
 report["virtual_curvature_cap_concave"]=newton(L.view(),li,{{1.0045,1.004,.5}},{{1.003,1.003,.5}},false,true);
 report["near_tangential_face"]=newton(box.view(),ids,{{0,.2,1.0045}},{{.3,.2,1.003}});
 // Analytic derivative of the actual summed residual, not a projected search tangent.
 double max_j_error=0.;
 for(auto tuple:std::vector<std::pair<const HostMesh*,Vec>>{{&box,edge},{&L,{{1.003,1.003,.5}}},{&notch,{{1.003,1.003,1.003}}}}){
  auto list=all(*tuple.first);auto m=tuple.first->view();Vec p=tuple.second;auto f=contact_field(m,p,list.data(),list.size());double error=0,reference=0;
  for(int c=0;c<3;++c){Vec plus=p,minus=p;plus[c]+=1.e-7;minus[c]-=1.e-7;
   auto a=contact_field(m,plus,list.data(),list.size()),b=contact_field(m,minus,list.data(),list.size());
   for(int r=0;r<3;++r){double fd=-(a.force[r]-b.force[r])/2.e-7,h=f.K[3*r+c];error+=(fd-h)*(fd-h);reference+=h*h;}
  }max_j_error=std::max(max_j_error,sqrt(error/std::max(reference,1.e-30)));
 }
 report["summed_residual_jacobian_relative_error"]=max_j_error;check(max_j_error<1.e-6,"summed tangent is inconsistent");
 // A long triangulated planar patch: identical persistent friction history,
 // actual production cubic slip potential, no normal/force averaging.
 std::vector<std::array<int,3>> cells;for(int x=0;x<16;++x)for(int y=0;y<16;++y)cells.push_back({x,y,0});
 auto plate=build(mesh_test::voxels(cells));auto pi=all(plate);
 double worst=0.;int key=-1;Vec prev{{.25,7.371,1.003}},slip{};
 auto baseline=tactile::barrier(.003,.01);
 for(int k=0;k<=1000;++k){
  Vec p{{.25+15.5*k/1000.,7.371,1.003}};
  ContactPair pairs[16];auto found=contact_pairs(plate.view(),p,pi.data(),pi.size(),.005,pairs,16);
  check(found.valid&&found.count==1,"planar seam duplicate or missing contact");
  if(key<0)key=pairs[0].key;check(key==pairs[0].key,"planar seam changed friction key");
  slip=add(slip,sub(p,prev));slip[2]=0.;
  auto potential=cubic_stick_potential(dot(slip,slip),.001);
  auto actual=tactile::barrier(pairs[0].gap.d,.01);
  Vec f=sub(mul(pairs[0].gap.n,actual.pressure),mul(slip,.6*actual.pressure*potential.phi));
  Vec exact=sub(Vec{{0,0,baseline.pressure}},mul(slip,.6*baseline.pressure*potential.phi));
  worst=std::max(worst,length(sub(f,exact))/std::max(length(exact),1.e-30));
  slip=mul(slip,std::min(1.,.001/std::max(length(slip),1.e-30)));prev=p;
 }
 report["planar_sliding_1001_samples"]={{"pass",worst<.01},{"max_force_relative_error",worst},{"force_error_pct",100*worst},{"stable_patch_key",key},{"coplanar_top_triangles",512},
 {"scope","contact/friction assembly and persistent local material history; not full-pad sliding"}};
 bool passed=max_j_error<1.e-6;
 for(auto key:{"convex_90_edge","concave_90_two_wall","concave_three_wall","near_tangential_face","analytic_box_same_geometry","virtual_curvature_cap_convex","virtual_curvature_cap_concave"})
  passed=passed&&report[key]["pass"].get<bool>();
 int mesh_n=report["convex_90_edge"]["iterations"],analytic_n=report["analytic_box_same_geometry"]["iterations"];
 report["box_iteration_difference_fraction"]=double(std::abs(mesh_n-analytic_n))/std::max(analytic_n,1);
 passed=passed&&report["box_iteration_difference_fraction"].get<double>()<.2&&worst<.01;
 // Exercise the independent geometry owners on the actual RTX GPU and
 // capture both queries into a HOST-free graph.
 {
  auto ok=[](cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));};
  DeviceOwner dl(L),db(box);
  auto li_device=dl.copy(li),bi_device=db.copy(ids);
  auto* left=dl.allocate<Field>(1);auto* right=db.allocate<Field>(1);
  cudaStream_t stream;ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  cudaGraph_t graph;cudaGraphExec_t exec;
  ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  pairs_gpu<<<1,32,0,stream>>>(dl.view,Vec{{1.003,1.003,.5}},li_device,li.size(),left);
  pairs_gpu<<<1,32,0,stream>>>(db.view,edge,bi_device,ids.size(),right);
  ok(cudaStreamEndCapture(stream,&graph));ok(cudaGraphInstantiate(&exec,graph,0));
  ok(cudaGraphLaunch(exec,stream));ok(cudaStreamSynchronize(stream));
  Field a,b;ok(cudaMemcpy(&a,left,sizeof(a),cudaMemcpyDeviceToHost));ok(cudaMemcpy(&b,right,sizeof(b),cudaMemcpyDeviceToHost));
  auto ar=contact_field(L.view(),{{1.003,1.003,.5}},li.data(),li.size());
  auto br=contact_field(box.view(),edge,ids.data(),ids.size());
  double error=std::max(length(sub(a.force,ar.force)),length(sub(b.force,br.force)));
  size_t count=0;ok(cudaGraphGetNodes(graph,nullptr,&count));std::vector<cudaGraphNode_t> nodes(count);
  ok(cudaGraphGetNodes(graph,nodes.data(),&count));int host=0;
  for(auto node:nodes){cudaGraphNodeType type;ok(cudaGraphNodeGetType(node,&type));host+=type==cudaGraphNodeTypeHost;}
  check(a.valid&&b.valid&&a.pairs==2&&b.pairs==1&&error<1.e-12&&host==0,"GPU pairs/owner isolation/graph");
  report["GPU_pair_graph"]={{"pass",true},{"force_error_N",error},{"host_nodes",host},{"nodes",count},{"left_pairs",a.pairs},{"right_pairs",b.pairs}};
  cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaStreamDestroy(stream);
 }
 report["pass"]=passed;
 if(argc>1){std::ofstream file(argv[1]);file<<report.dump(2)<<"\n";}
 std::cout<<report.dump(2)<<std::endl;return passed?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}

