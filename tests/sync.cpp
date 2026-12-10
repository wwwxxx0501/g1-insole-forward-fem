#include <cupti.h>
#include "tactile_sim/session.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include "nlohmann-3.11.3.hpp"
struct Counts {unsigned runtime=0,driver=0;bool enabled=false;};
static void CUPTIAPI callback(void* p,CUpti_CallbackDomain d,CUpti_CallbackId,const void* event){
 auto& c=*static_cast<Counts*>(p);if(!c.enabled)return;auto& info=*static_cast<const CUpti_CallbackData*>(event);
 if(info.callbackSite!=CUPTI_API_ENTER)return;const char* name=info.functionName;
 if(strstr(name,"EventSynchronize")||strstr(name,"DeviceSynchronize")||strstr(name,"StreamSynchronize")||strstr(name,"CtxSynchronize")){(d==CUPTI_CB_DOMAIN_RUNTIME_API?c.runtime:c.driver)++;}
}
static void check(CUptiResult r){if(r!=CUPTI_SUCCESS){const char* text;cuptiGetResultString(r,&text);throw std::runtime_error(text);}}
int main(int argc,char** argv)try{
 auto session=tactile_sim::Session::create({argv[1]});auto snap=session->save_snapshot();tactile_sim::StepInput in;in.targets[0]=snap.prev_targets[0];in.targets[0].pose.pos_m[2]-=70e-6;
 CUpti_SubscriberHandle sub;Counts c;check(cuptiSubscribe(&sub,callback,&c));check(cuptiEnableDomain(1,sub,CUPTI_CB_DOMAIN_RUNTIME_API));check(cuptiEnableDomain(1,sub,CUPTI_CB_DOMAIN_DRIVER_API));
 nlohmann::json log;auto test=[&](const char* label,auto fn){c={0,0,true};fn();c.enabled=false;log[label]={{"runtime",c.runtime},{"driver",c.driver}};};
 bool okay=true;
 test("evaluate",[&]{okay &=session->evaluate(in).diag.ok;});test("commit",[&]{session->commit();});in.targets[0].pose.pos_m[2]-=70e-6;test("step",[&]{okay &=session->step(in).diag.ok;});check(cuptiUnsubscribe(sub));std::ofstream(argv[2])<<log.dump(2);std::cout<<log<<std::endl;
 for(auto k:{"step","evaluate"})okay &=log[k]["runtime"]==1&&log[k]["driver"].get<int>()<=1;
 return okay&&log["commit"]["runtime"]==0&&log["commit"]["driver"]==0?0:1;
}catch(const std::exception& e){std::cerr<<e.what();return 2;}
