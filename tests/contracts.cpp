#include "tactile_sim/session.h"
#include "nlohmann-3.11.3.hpp"
#include <fstream>
#include <iostream>
#include <cmath>
#include <stdexcept>
using namespace tactile_sim;
struct Trial {
 std::unique_ptr<Session> session;
 StepInput base;
 explicit Trial(const char* cfg):session(Session::create({cfg})){auto q=session->save_snapshot();base.targets[0]=q.prev_targets[0];}
 StepInput input(int frame){auto in=base;in.sim_time_s=.001*frame;in.targets[0].pose.pos_m[2]-=70e-6*frame;return in;}
 StepOutput step(int i){auto out=session->step(input(i));if(!out.diag.ok)throw std::runtime_error("failed equilibrium");return out;}
};
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void close(const StepOutput& a,const StepOutput& b){
 auto close3=[](const double* x,const double* y){double d=0,n=0;for(int i=0;i<3;i++){d+=std::pow(x[i]-y[i],2);n+=y[i]*y[i];}if(sqrt(d)>1e-12*sqrt(n))std::cerr<<"observed relative difference "<<sqrt(d/n)<<"\n";return sqrt(d)<=1e-12*sqrt(n);};
 check(a.diag.ok&&b.diag.ok,"equilibrium");check(close3(a.force_N,b.force_N),"restored force");check(close3(a.hall_T.data(),b.hall_T.data()),"restored Hall");
}
int main(int argc,char** argv)try{
 Trial a(argv[1]);std::string mode=argv[3];
 if(mode=="idempotent"){auto in=a.input(1);in.eval_mask=kEvalSupport;in.output_mask=kOutWrench|kOutDiagnostics;auto before=a.session->export_displacement_m();auto x=a.session->evaluate(in);for(int i=0;i<2;i++){auto y=a.session->evaluate(in);check(y.diag.cache_hit&&std::equal(x.force_N,x.force_N+3,y.force_N),"cache");}
 in.eval_mask|=kEvalHall;in.output_mask|=kOutHall;auto y=a.session->evaluate(in);check(y.hall_T.size()==3&&y.diag.cache_hit&&std::equal(x.force_N,x.force_N+3,y.force_N),"incremental Hall");
 check(before==a.session->export_displacement_m(),"evaluate changed committed state");a.session->commit();check(a.session->save_snapshot().committed_version==1,"version");}
 else if(mode=="snapshot"){auto first=a.step(1);a.step(2);a.step(3);auto s=a.session->save_snapshot();auto fourth=a.step(4),fifth=a.step(5);a.session->load_snapshot(s);close(fourth,a.step(4));close(fifth,a.step(5));a.session->reset();close(first,a.step(1));}
 else if(mode=="isolation"){Trial b(argv[2]);std::vector<StepOutput> x,y;for(int i=1;i<=3;i++){x.push_back(a.step(i));y.push_back(b.step(i));}a.session->reset();b.session->reset();for(int i=1;i<=3;i++){a.session->submit_evaluate(a.input(i));b.session->submit_evaluate(b.input(i));close(x[i-1],a.session->wait_evaluate());close(y[i-1],b.session->wait_evaluate());a.session->commit();b.session->commit();}}
 else if(mode=="graph"){auto g=a.session->audit_graph();std::cout<<g.nodes<<" "<<g.conditions<<" "<<g.host<<std::endl;check(g.conditions==4&&g.host==0,"unexpected graph");}
 else throw std::invalid_argument(mode);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
