#pragma once
#include "primitives.cuh"
namespace tactile {
struct RigidPose { double r[9]; V origin; }; // target-local to world
TD V rotate_local(const RigidPose& p,V a){V v{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)v[i]+=p.r[3*i+j]*a[j];return v;}
TD V to_local(const RigidPose& p,V x){V v=minus(x,p.origin),a{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)a[i]+=p.r[j*3+i]*v[j];return a;}
struct SurfaceTarget { int body,geom,chain,link; RigidPose previous,current; };
struct Anchor { bool active; int body,geom,chain,link; V previous_pad_world; V previous_point_local; RigidPose previous_target; };
struct FrictionTrial { V tangential_force; Anchor on_commit; bool handover; };
TD FrictionTrial friction_trial(const Anchor& prev,const SurfaceTarget& obj,V pad,V normal,double normal_load,double epsilon=.05,double mu=.3){
 FrictionTrial out{};if(!(normal_load>0))return out;
 bool same=prev.active && prev.body==obj.body && prev.geom==obj.geom;
 bool adjacent=prev.active && prev.chain>=0 && prev.chain==obj.chain && (prev.link==obj.link+1 || prev.link+1==obj.link);
 out.handover=!same&&adjacent;V current_rel{};
 if(same||adjacent){
  V anchored=same?prev.previous_point_local:to_local(obj.previous,plus(rotate_local(prev.previous_target,prev.previous_point_local),prev.previous_target.origin));
  V anchor_now=plus(rotate_local(obj.current,anchored),obj.current.origin);
  current_rel=minus(pad,anchor_now);
 }
 V slip=minus(current_rel,scale(normal,dot(current_rel,normal)));
 out.tangential_force=scale(slip,-mu*normal_load/sqrt(epsilon*epsilon+dot(slip,slip)));
 out.on_commit={true,obj.body,obj.geom,obj.chain,obj.link,pad,to_local(obj.current,pad),obj.current};
 return out;
}
// Select exactly one contributing segment per chain. Other bodies retain their own contacts.
// Stable geometry ID breaks exact ties independent of broad-phase enumeration order.
TD bool contributes(int index,const SurfaceTarget* targets,const double* gap,int count){
 const auto& t=targets[index];if(t.chain<0)return true;
 for(int i=0;i<count;i++)if(i!=index && targets[i].chain==t.chain &&
   (targets[i].link==t.link+1 || targets[i].link+1==t.link || targets[i].link==t.link)){
  if(gap[i]<gap[index] || (gap[i]==gap[index] && targets[i].geom<t.geom))return false;
 }
 return true;
}
TD bool admissible_commit(bool equilibrium_ok,double J,double triangle_gap){
 return equilibrium_ok && (J>0) && (triangle_gap>0);
}
}
