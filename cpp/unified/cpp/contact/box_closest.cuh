#pragma once
namespace tactile {
template<class Real> TD Real cl01(Real u){return fmin(Real(1),fmax(Real(0),u));}
template<class S,class Vector,class Real> TD void keep_box_point(const S& s,const Vector* p,Vector b,Real& best,Vector& arg){
 Vector x{};for(int i=0;i<3;++i)x=plus(x,scale(p[i],b[i]));
 Real gap=distance_normal(s,x).d;if(gap<best-Real(1.e-13)){best=gap;arg=b;}
}
// Find the closest material point for a disjoint triangle and a rounded box.
// The closest core-box feature is vertex/face, face/vertex or edge/edge.
template<class S,class Vector> TD Vector closest_box_bary(const S& s,const Vector* p,Vector seed){
 using Real=decltype(dot(seed,seed));
 Vector arg=seed;Real best=INFINITY;keep_box_point(s,p,seed,best,arg);
 Vector core=s.ext;for(int i=0;i<3;i++)core[i]-=s.edge;
 Vector e=minus(p[1],p[0]),f=minus(p[2],p[0]);Real ee=dot(e,e),ef=dot(e,f),ff=dot(f,f);
 for(int i=0;i<3;++i){Vector b{};b[i]=1;keep_box_point(s,p,b,best,arg);}
 for(int mask=0;mask<8;++mask){
  Vector corner{};for(int axis=0;axis<3;++axis)corner[axis]=((mask>>axis)&1)?core[axis]:-core[axis];
  Vector v=minus(corner,p[0]);Real det=ee*ff-ef*ef;
  if(det>Real(1.e-24)){
   Real a=(dot(v,e)*ff-dot(v,f)*ef)/det,b=(dot(v,f)*ee-dot(v,e)*ef)/det;
   if(a>=0&&b>=0&&a+b<=1)keep_box_point(s,p,Vector{{1-a-b,a,b}},best,arg);
  }
  for(int i=0;i<3;++i){
   int j=(i+1)%3;Vector t=minus(p[j],p[i]),h=minus(corner,p[i]);Real tt=dot(t,t);
   if(!(tt>0))continue;
   Real alpha=cl01(dot(t,h)/tt);Vector bary{};bary[i]=1-alpha;bary[j]=alpha;keep_box_point(s,p,bary,best,arg);
   for(int a=0;a<3;++a)if(!((mask>>a)&1)){
    Real den=tt-t[a]*t[a];if(!(den>Real(1.e-20)))continue;
    Real u=(dot(t,h)-t[a]*h[a])/den;
    Real w=p[i][a]+u*t[a];if(u<0||u>1||w < -core[a]||w>core[a])continue;
    Vector b{};b[i]=1-u;b[j]=u;keep_box_point(s,p,b,best,arg);
   }
  }
 }
 return arg;
}
}

