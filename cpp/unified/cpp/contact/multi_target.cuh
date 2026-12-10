#pragma once
#include "friction.cuh"
namespace tactile {
constexpr int max_targets=8;
struct SiteContact {
 V on_pad, on_body, body_moment, unit_normal;
 double pressure, gap, tangent[9];
 Anchor candidate;
};
TD V torque(V p,V f){
 return {{p[1]*f[2]-p[2]*f[1],p[2]*f[0]-p[0]*f[2],p[0]*f[1]-p[1]*f[0]}};
}
TD const Anchor* previous_anchor(const Anchor* bank,const SurfaceTarget& t){
 const Anchor* adjacent=nullptr;
 for(int k=0;k<max_targets;k++){
  const auto& a=bank[k];if(!a.active)continue;
  if(a.body==t.body && a.geom==t.geom)return &a;
  if(t.chain>=0 && a.chain==t.chain && (a.link+1==t.link||a.link==t.link+1)
     && (!adjacent||a.geom<adjacent->geom))adjacent=&a;
 }
 return adjacent;
}
// Tangent is the negative derivative of the force on the pad in world coordinates.
// The F1 friction normal/load are supplied by its fixed-point outer iteration.
TD bool evaluate_site(V x,double area,const Shape* shapes,const SurfaceTarget* target,int count,
                      const Anchor* bank,const SiteContact* lagged,SiteContact* result){
 if(count<0||count>max_targets||!(area>0))return false;
 double gap[max_targets];Jet jets[max_targets];
 for(int i=0;i<count;i++){
  jets[i]=sdf(shapes[i],to_local(target[i].current,x));gap[i]=jets[i].d;
  if(!(gap[i]>0))return false;
 }
 for(int i=0;i<count;i++){
  auto& s=result[i];s=SiteContact{};s.gap=gap[i];
  if(!contributes(i,target,gap,count))continue;
  auto b=barrier(gap[i],area);const auto& t=target[i];const auto& j=jets[i];
  V n=rotate_local(t.current,j.n);
  s.unit_normal=n;s.pressure=b.pressure;
  const V nf=lagged?lagged[i].unit_normal:n;
  const double load=lagged?lagged[i].pressure:b.pressure;
  const Anchor* prev=previous_anchor(bank,t);
  V diff{};
  if(prev){
   V a=prev->body==t.body&&prev->geom==t.geom?prev->previous_point_local:
     to_local(t.previous,plus(rotate_local(prev->previous_target,prev->previous_point_local),prev->previous_target.origin));
   diff=minus(x,plus(rotate_local(t.current,a),t.current.origin));
  }
  const double nd=dot(nf,diff);V slip=minus(diff,scale(nf,nd));
  const double ell=sqrt(dot(slip,slip)+.05*.05);
  s.on_pad=minus(scale(n,b.pressure),scale(slip,.3*load/ell));
  s.on_body=scale(s.on_pad,-1);s.body_moment=torque(minus(x,t.current.origin),s.on_body);
  if(b.pressure>0)s.candidate={true,t.body,t.geom,t.chain,t.link,x,to_local(t.current,x),t.current};
  for(int k=0;k<3;k++){
   V h{};
   for(int a=0;a<3;a++)for(int u=0;u<3;u++)for(int v=0;v<3;v++)
    h[a]+=t.current.r[3*a+u]*j.H[3*u+v]*t.current.r[3*k+v];
   V v{};if(prev)for(int a=0;a<3;a++)
    v[a]=(a==k)-nf[a]*nf[k]-(lagged?0.:h[a]*nd+nf[a]*dot(h,diff));
   for(int a=0;a<3;a++){
    s.tangent[3*a+k]=b.kn*n[a]*n[k]-b.pressure*h[a]
     +.3*load*(v[a]/ell-slip[a]*dot(slip,v)/(ell*ell*ell))
     -(lagged?0.:.3*slip[a]*b.kn*n[k]/ell);
   }
  }
 }
 return true;
}
TD bool commit_site(const SiteContact* trial,int count,bool good,double J,double d,Anchor* bank){
 if(count<0||count>max_targets||!admissible_commit(good,J,d))return false;
 for(int k=0;k<max_targets;k++)bank[k]=k<count?trial[k].candidate:Anchor{};
 return true;
}
}

