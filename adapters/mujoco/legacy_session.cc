#include <mujoco/mujoco.h>
#include "tactile_sim/session.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tactile_sim;
const char* const attributes[]={"config","pad","targets","ndof"};
const char* attr(const mjModel* m,int id,const char* key){return mj_getPluginConfig(m,id,key);}
int dofs(const mjModel* m,int id){
 const char* text=attr(m,id,"ndof");
 if (!text) return 0;
 char* end=nullptr;long count=std::strtol(text,&end,10);
 return end && !*end && count>0 && count<1000000 ? static_cast<int>(count) : 0;
}
// This ABI version serializes the sealed single-grid, sphere Session. Reject any
// unrepresentable state on export, so extending the backend cannot silently truncate a checkpoint.
constexpr int metadata=64;
struct Coordinator {
 std::unique_ptr<Session> session;
 int pad,dim; std::vector<int> geom;
 SessionSnapshot initial;
 std::vector<double> image;
 bool valid=false;
 Coordinator(const mjModel* m,int id):session(Session::create({attr(m,id,"config")})),
     pad(mj_name2id(m,mjOBJ_SITE,attr(m,id,"pad"))),dim(dofs(m,id)),initial(session->save_snapshot()),
     image(2*dim+metadata) {
  if(pad<0||int(initial.q_comm_m.size())!=dim)throw std::runtime_error("invalid pad or ndof");
  std::istringstream list(attr(m,id,"targets"));std::string name;
  while(list>>name){int target=mj_name2id(m,mjOBJ_GEOM,name.c_str());
   if(target<0)throw std::runtime_error("unknown target "+name);
   geom.push_back(target);}
  if(geom.empty()||geom.size()>kMaxContactTargets)throw std::runtime_error("invalid target count");
 }
 void serialize(double* data,const SessionSnapshot& s){
  if(s.q_comm_m.size()!=size_t(dim)||s.prev_delta_m.size()!=size_t(dim)||s.prev_num_targets!=1||
     !s.friction_anchors_m.empty()||!s.observer_q_comm_m.empty()||!s.observer_friction_anchors_m.empty()||
     s.last_hall_T.size()>3)throw std::runtime_error("snapshot requires a different layout");
  std::fill(data,data+image.size(),0.);double* p=data;
  *p++=1;*p++=s.committed_version;*p++=s.cumulative_failures;*p++=s.prev_travel_m;
  *p++=s.last_hall_sample_step;*p++=s.last_hall_T.size();
  std::copy(s.last_hall_T.begin(),s.last_hall_T.end(),p);p+=3;
  auto put=[&](const auto& v){p=std::copy(std::begin(v),std::end(v),p);};
  put(s.prev_pad_pose.pos_m);put(s.prev_pad_pose.mat);
  const auto& t=s.prev_targets[0];*p++=int(t.kind);*p++=t.body_id;*p++=t.geom_id;
  put(t.pose.pos_m);put(t.pose.mat);put(t.twist.linear_mps);put(t.twist.angular_radps);
  *p++=t.radius_m;*p++=t.half_height_m;put(t.half_extents_m);*p++=t.edge_radius_m;
  p=data+metadata;p=std::copy(s.q_comm_m.begin(),s.q_comm_m.end(),p);std::copy(s.prev_delta_m.begin(),s.prev_delta_m.end(),p);
  std::copy_n(data,image.size(),image.begin());
 }
 void restore(const double* data){
  if(std::equal(image.begin(),image.end(),data))return;
  if(data[0]!=1)throw std::runtime_error("unknown plugin_state");
  auto s=initial;const double* p=data+1;
  s.committed_version=*p++;s.cumulative_failures=*p++;s.prev_travel_m=*p++;
  s.last_hall_sample_step=*p++;int nh=int(*p++);if(nh<0||nh>3)throw std::runtime_error("invalid Hall state");
  s.last_hall_T.assign(p,p+nh);p+=3;
  auto get=[&](auto& a){std::copy_n(p,std::size(a),a);p+=std::size(a);};
  get(s.prev_pad_pose.pos_m);get(s.prev_pad_pose.mat);
  auto& t=s.prev_targets[0];t.kind=TargetKind(int(*p++));t.body_id=*p++;t.geom_id=*p++;
  get(t.pose.pos_m);get(t.pose.mat);get(t.twist.linear_mps);get(t.twist.angular_radps);
  t.radius_m=*p++;t.half_height_m=*p++;get(t.half_extents_m);t.edge_radius_m=*p++;
  s.q_comm_m.assign(data+metadata,data+metadata+dim);s.prev_delta_m.assign(data+metadata+dim,data+metadata+2*dim);
  session->load_snapshot(s);std::copy_n(data,image.size(),image.begin());valid=false;
 }
 StepInput input(const mjModel* m,mjData* d) const{
  StepInput in;in.sim_time_s=d->time;in.dt_s=m->opt.timestep;in.num_targets=int(geom.size());
  auto pose=[](Pose& p,const double* x,const double* R){std::copy_n(x,3,p.pos_m);std::copy_n(R,9,p.mat);};
  auto twist=[&](Twist& t,mjtObj what,int id){double v[6];mj_objectVelocity(m,d,what,id,v,0);std::copy_n(v,3,t.angular_radps);std::copy_n(v+3,3,t.linear_mps);};
  pose(in.pad_pose,d->site_xpos+3*pad,d->site_xmat+9*pad);twist(in.pad_twist,mjOBJ_SITE,pad);
  for(size_t k=0;k<geom.size();k++){int g=geom[k];auto& t=in.targets[k];t.body_id=m->geom_bodyid[g];t.geom_id=g;
   switch(m->geom_type[g]){case mjGEOM_SPHERE:t.kind=TargetKind::Sphere;break;case mjGEOM_PLANE:t.kind=TargetKind::Plane;break;
    case mjGEOM_BOX:t.kind=TargetKind::Box;break;case mjGEOM_CYLINDER:t.kind=TargetKind::Cylinder;break;
    case mjGEOM_CAPSULE:t.kind=TargetKind::Capsule;break;default:throw std::runtime_error("unsupported target");}
   pose(t.pose,d->geom_xpos+3*g,d->geom_xmat+9*g);twist(t.twist,mjOBJ_GEOM,g);
   auto size=m->geom_size+3*g;t.radius_m=size[0];t.half_height_m=size[1];std::copy_n(size,3,t.half_extents_m);
  }
  return in;
 }
};
Coordinator& ctx(mjData* d,int i){return *reinterpret_cast<Coordinator*>(d->plugin_data[i]);}
void apply_pair(const mjModel* m,mjData* d,int pad,const double* pos,const double* R,const TargetWrench& t){
 double f[3],tau[3];mju_mulMatVec3(f,R,t.force_N);mju_mulMatVec3(tau,R,t.torque_Nm);
 mj_applyFT(m,d,f,tau,pos,pad,d->qfrc_passive);mju_scl3(f,f,-1);mju_scl3(tau,tau,-1);
 mj_applyFT(m,d,f,tau,pos,t.body_id,d->qfrc_passive);
}
void compute(const mjModel* m,mjData* d,int i,int cap)try{
 auto& c=ctx(d,i);c.restore(d->plugin_state+m->plugin_stateadr[i]);
 auto in=c.input(m,d);bool sensor=cap==mjPLUGIN_SENSOR;
 in.eval_mask=kEvalSupport|(sensor?kEvalHall:0);in.output_mask=kOutWrench|kOutDiagnostics|(sensor?kOutHall:0);
 auto o=c.session->evaluate(in);if(!o.diag.ok)throw std::runtime_error("unconverged physical equilibrium");
 if(sensor){for(int k=0;k<m->nsensor;k++)if(m->sensor_plugin[k]==i){double* v=d->sensordata+m->sensor_adr[k];std::copy_n(o.force_N,3,v);std::copy_n(o.torque_Nm,3,v+3);std::copy(o.hall_T.begin(),o.hall_T.end(),v+6);}}
 else for(int k=0;k<o.num_target_wrenches;k++)apply_pair(m,d,m->site_bodyid[c.pad],in.pad_pose.pos_m,in.pad_pose.mat,o.target_wrenches[k]);
 c.valid=true;
}catch(const std::exception& e){mju_error("tactile.compute: %s",e.what());}
}
mjPLUGIN_LIB_INIT(tactile_session){
 mjpPlugin p;mjp_defaultPlugin(&p);p.name="tactile.session.v1";p.attributes=attributes;p.nattribute=4;
 p.capabilityflags=mjPLUGIN_PASSIVE|mjPLUGIN_SENSOR;p.needstage=mjSTAGE_VEL;
 p.nstate=[](const mjModel* m,int i){return 2*dofs(m,i)+metadata;};
 p.nsensordata=[](const mjModel*,int,int){return 9;};
 p.init=[](const mjModel* m,mjData* d,int i){try{auto c=std::make_unique<Coordinator>(m,i);c->serialize(d->plugin_state+m->plugin_stateadr[i],c->initial);d->plugin_data[i]=reinterpret_cast<uintptr_t>(c.release());return 0;}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return -1;}};
 p.destroy=[](mjData* d,int i){delete &ctx(d,i);d->plugin_data[i]=0;};
 p.reset=[](const mjModel*,double* state,void* ptr,int){if(ptr){auto& c=*static_cast<Coordinator*>(ptr);c.session->reset();c.serialize(state,c.initial);c.valid=false;}};
 p.copy=[](mjData* dst,const mjModel* m,const mjData*,int i){auto& c=ctx(dst,i);c.restore(dst->plugin_state+m->plugin_stateadr[i]);c.valid=false;};
 p.compute=compute;
 p.advance=[](const mjModel* m,mjData* d,int i){auto& c=ctx(d,i);if(c.valid){c.session->commit();c.serialize(d->plugin_state+m->plugin_stateadr[i],c.session->save_snapshot());c.valid=false;}};
 mjp_registerPlugin(&p);
}
