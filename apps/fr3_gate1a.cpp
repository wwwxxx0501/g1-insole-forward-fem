#include <tactile_sim/session.h>
#include "nlohmann-3.11.3.hpp"
#include <chrono>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <iomanip>
using namespace tactile_sim;
using json=nlohmann::json;
int main(int argc,char** argv)try{
 if(argc!=4)throw std::invalid_argument("fr3_gate1a CONFIG OUTPUT MODE");
 std::ifstream config(argv[1]);json cfg;config>>cfg;auto sess=Session::create({argv[1]});
 auto graph=sess->audit_graph();json doc={{"nodes",graph.nodes},{"host",graph.host},{"conditions",graph.conditions},{"rows",json::array()}};
 auto initial=sess->save_snapshot();auto mode=std::string(argv[3]);bool save=mode=="witness";
 for(int split:{0,1,2,4}){
  sess->reset();
  if(split){auto snap=initial;std::ifstream f(std::filesystem::path(argv[1]).parent_path()/("shock_"+cfg.at("head").get<std::string>()+".bin"),std::ios::binary);
   auto N=snap.q_comm_m.size();f.read((char*)snap.q_comm_m.data(),8*N);f.read((char*)snap.prev_delta_m.data(),8*N);if(!f)throw std::runtime_error("shock preload");snap.prev_targets[0].pose.pos_m[2]-=350e-6;sess->load_snapshot(snap);}
  for(int i=1;i<=(split?1:10);i++){
   int nsub=split?split:1;json sub=json::array();bool ok=true;
   double gpu=0,wall=0;int nf=0,ki=0;
   for(int j=1;j<=nsub;j++){
    StepInput in;in.sim_time_s=(split?5+i:i)*.001;in.targets[0]=initial.prev_targets[0];double travel=(split?350+220.*j/split:70*i)*1e-6;in.targets[0].pose.pos_m[2]-=travel;
    auto t=std::chrono::steady_clock::now();auto out=sess->step(in);auto end=std::chrono::steady_clock::now();auto& d=out.diag;
    double elapsed=std::chrono::duration<double,std::milli>(end-t).count();wall+=elapsed;gpu+=d.gpu_ms;nf+=d.primary_newton;ki+=d.krylov_iters;ok=ok&&d.ok;
    sub.push_back({{"ok",d.ok},{"target_m",travel},{"force",out.force_N},{"torque",out.torque_Nm},{"hall",out.hall_T},{"newton",d.primary_newton},{"krylov_iters",d.krylov_iters},{"max_node_N",d.max_node_residual_N},{"l2_N",d.global_l2_residual_N},{"min_J",d.min_J},{"min_triangle_d",d.min_triangle_d_m},{"min_d",d.min_gap_m},{"gpu_ms",d.gpu_ms},{"wall_ms",elapsed},{"gpu_compute_ms",d.gpu_compute_ms},{"h2d_ms",d.h2d_ms},{"d2h_ms",d.d2h_ms},{"lastbt",d.last_backtracks}});
    if(save){auto q=sess->export_displacement_m();auto path=std::string(argv[2])+"_"+std::to_string(split)+"_"+std::to_string(i)+"_"+std::to_string(j)+".bin";std::ofstream(path,std::ios::binary).write((const char*)q.data(),q.size()*sizeof(double));}
    if(!ok)break;
   }
   doc["rows"].push_back({{"scenario",split?"impact_"+std::to_string(split):"regular"},{"frame",i},{"newton",nf},{"krylov_iters",ki},{"substeps",sub},{"ok",ok},{"gpu_ms",gpu},{"wall_ms",wall}});
   std::ofstream(argv[2])<<std::setw(1)<<doc;std::cout<<split<<" "<<i<<" "<<nf<<" "<<ki<<" "<<ok<<" "<<wall<<std::endl;
   if(!ok)break;
  }
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
