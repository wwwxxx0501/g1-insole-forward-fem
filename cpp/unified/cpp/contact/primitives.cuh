#pragma once
#ifndef __CUDACC_RTC__
#include <cmath>
#else
#include <math_constants.h>
#define INFINITY CUDART_INF
#endif
#ifdef __CUDACC__
#define TD __host__ __device__ inline
#else
#define TD inline
#endif
#include "mesh_bounds.cuh"
namespace tactile {
template<class Scalar> struct Vec3 {
 Scalar v[3];
 TD Scalar& operator[](int i){return v[i];}
 TD Scalar operator[](int i)const{return v[i];}
};
using V=Vec3<double>;
using V32=Vec3<float>;
template<class T> TD Vec3<T> plus(Vec3<T> a,Vec3<T> b){for(int i=0;i<3;++i)a[i]+=b[i];return a;}
template<class T,class Scale> TD Vec3<T> scale(Vec3<T> a,Scale b){for(int i=0;i<3;++i)a[i]*=T(b);return a;}
template<class T> TD Vec3<T> minus(Vec3<T> a,Vec3<T> b){for(int i=0;i<3;++i)a[i]-=b[i];return a;}
template<class T> TD T dot(Vec3<T> a,Vec3<T> b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
template<class T> TD T norm(Vec3<T> a){return sqrt(dot(a,a));}
struct DistanceNormal {static constexpr bool curvature=false;double d; V n;};
struct Jet {static constexpr bool curvature=true;double d; V n; double H[9];};
enum Kind {Sphere,Plane,Box,Cylinder,Capsule,Mesh=6};
struct Shape {int kind;double radius,half,edge; V ext;};
template<class T=Jet> TD T plane(int a,double x,double sign){T j{};j.d=x;j.n[a]=sign;return j;}
template<class T=Jet> TD T shift(T a,double c){a.d+=c;return a;}
// Distance to a product of intervals or disks. Active-region Hessian is analytic.
template<class T=Jet> TD T product(const T* parts,int count,double round){
 double l2=0;int nearest=0;
 for(int a=0;a<count;a++){double d=fmax(0.,parts[a].d);l2+=d*d;if(parts[a].d>parts[nearest].d)nearest=a;}
 if(!(l2>0))return shift(parts[nearest],-round);
 double l=sqrt(l2);T out{};out.d=l-round;
 for(int a=0;a<count;a++)if(parts[a].d>0){double w=parts[a].d/l;out.n=plus(out.n,scale(parts[a].n,w));
 if constexpr(T::curvature)for(int i=0;i<3;i++)for(int j=0;j<3;j++)out.H[3*i+j]+=w*parts[a].H[3*i+j]+parts[a].n[i]*parts[a].n[j]/l;}
 if constexpr(T::curvature)for(int i=0;i<3;i++)for(int j=0;j<3;j++)out.H[3*i+j]-=out.n[i]*out.n[j]/l;
 return out;
}
template<class T=Jet> TD T radial(V v,int dims){
 double l=norm(v);T a{};a.d=l;if(!(l>0)){a.n[0]=1;return a;}a.n=scale(v,1/l);
 if constexpr(T::curvature)for(int i=0;i<dims;i++)for(int j=0;j<dims;j++)a.H[3*i+j]=((i==j)-a.n[i]*a.n[j])/l;
 return a;
}
template<class T=Jet> TD T sdf(Shape s,V p){
 // Unbound mesh handles fail closed; never use the cylinder fallback.
 if(s.kind==Mesh){
  T j{};j.d=NAN;
  // Per-owner immutable device view: exact integer address fits in the existing
  // double half field. No mutable process-global GPU registry / DSO symbols.
  if(!(s.half>0.))return j;
  const auto* view=reinterpret_cast<const mesh::MeshView*>(static_cast<unsigned long long>(s.half));
  auto g=mesh::closest(*view,mesh::Vec{{p[0],p[1],p[2]}});
  if(!g.valid)return j;
  j.d=g.d;for(int i=0;i<3;++i)j.n[i]=g.n[i];
  if constexpr(T::curvature)for(int k=0;k<9;++k)j.H[k]=g.H[k];
  return j;
 }
 if(s.kind==Plane)return plane<T>(2,p[2],1);
 if(s.kind==Sphere)return shift(radial<T>(p,3),-s.radius);
 if(s.kind==Capsule){double z=p[2];p[2]=z-fmin(s.half,fmax(-s.half,z));return shift(radial<T>(p,p[2]==0?2:3),-s.radius);}
 if(s.kind==Box){
  // Each interval has a signed coordinate normal and identically zero Hessian.
  // Keep only its three scalar gaps instead of materializing three full jets.
  V gaps{};int nearest=0;double squared=0.;
  for(int j=0;j<3;++j){
   gaps[j]=fabs(p[j])-s.ext[j]+s.edge;
   if(gaps[j]>gaps[nearest])nearest=j;
   double positive=fmax(0.,gaps[j]);squared+=positive*positive;
  }
  if(!(squared>0.))return plane<T>(nearest,gaps[nearest]-s.edge,p[nearest]>=0.?1.:-1.);
  double length=sqrt(squared);T out{};out.d=length-s.edge;
  for(int j=0;j<3;++j)if(gaps[j]>0.){
   out.n[j]=(p[j]>=0.?1.:-1.)*(gaps[j]/length);
   if constexpr(T::curvature)out.H[4*j]=1./length;
  }
  if constexpr(T::curvature)for(int i=0;i<3;++i)for(int j=0;j<3;++j)
   out.H[3*i+j]-=out.n[i]*out.n[j]/length;
  return out;
 }
 V xy=p;xy[2]=0;T parts[2]={shift(radial<T>(xy,2),s.edge-s.radius),plane<T>(2,fabs(p[2])-s.half+s.edge,p[2]>=0?1:-1)};
 return product(parts,2,s.edge);
}
struct Barrier {double energy,pressure,kn;};
TD Barrier barrier(double d,double area,double dh=.005,double gamma=1000.){
 if(!(d>0))return {INFINITY,INFINITY,INFINITY};if(d>=dh)return {};
 double t=d/dh,y=t-1,g=log(t),w=area*gamma;
 return {-w*dh*dh*y*y*g,w*dh*(2*y*g+y*y/t),-w*(2*g+4*y/t-y*y/(t*t))};
}
// Along a segment the squared distance to the capsule axis is quadratic in
// each of the two caps and the cylindrical band. Its derivative is continuous
// and monotone, including at the cap boundaries. Find the leftmost minimum.
TD DistanceNormal distance_normal(Shape s,V p){return sdf<DistanceNormal>(s,p);}
template<class S,class Vector> TD auto shape_line_min(S s,Vector x,Vector v,int bits) -> decltype(dot(x,v)){
 using Real=decltype(dot(x,v));
 if(s.kind==Mesh)return Real(NAN);
 if(s.kind==Capsule){
  Real xy=v[0]*v[0]+v[1]*v[1],dxy=x[0]*v[0]+x[1]*v[1];
  Real cuts[4]={Real(0.),Real(1.),Real(1.),Real(1.)};
  if(v[2]!=Real(0.)){
   Real a=(-s.half-x[2])/v[2],b=(s.half-x[2])/v[2];
   cuts[1]=fmax(Real(0.),fmin(Real(1.),fmin(a,b)));cuts[2]=fmax(Real(0.),fmin(Real(1.),fmax(a,b)));
  }
  Real root=Real(1.);
  for(int i=0;i<3;++i){
   Real lo=cuts[i],hi=cuts[i+1];if(hi<=lo)continue;
   Real z=x[2]+Real(.5)*(lo+hi)*v[2];int cap=z>s.half?1:z<-s.half?-1:0;
   Real h=xy+(cap?v[2]*v[2]:Real(0.)),g=dxy+(cap?(x[2]-cap*s.half)*v[2]:Real(0.));
   if(g+lo*h>=Real(0.)){root=lo;break;}
   if(h>Real(0.) && g+hi*h>=Real(0.)){root=fmin(hi,fmax(lo,-g/h));break;}
  }
  // Match the existing quadrature rule's final bisection-cell midpoint.
  Real count=ldexp(Real(1.),bits);
  return (fmin(count,fmax(Real(1.),ceil(root*count)))-Real(.5))/count;
 }
 // For a rounded box the squared exterior distance has the same
 // directional sign as the signed distance. Inside its core, use the
 // active face (same tie break as product()). Neither case needs a Hessian.
 Real lo=Real(0.),hi=Real(1.);
 for(int i=0;i<bits;++i){
  const Real t=(hi+lo)*Real(.5);Vector p=plus(x,scale(v,t));Real slope;
  if(s.kind==Box){
   Real largest=-INFINITY,outside=Real(0.),face=Real(0.);
   for(int j=0;j<3;++j){
    Real d=fabs(p[j])-s.ext[j]+s.edge,nd=p[j]>=Real(0.)?v[j]:-v[j];
    if(d>largest){largest=d;face=nd;}
    outside+=fmax(Real(0.),d)*nd;
   }
   slope=largest>Real(0.)?outside:face;
  }else if(s.kind==Sphere){slope=dot(p,p)>Real(0.)?dot(p,v):v[0];}
  else slope=dot(distance_normal(s,p).n,v);
  if(slope<Real(0.))lo=t;else hi=t;
 }
 return (lo+hi)*Real(.5);
}
// For convex nominal objects their signed distance is convex. A support plane gives
// a rigorous lower bound on the entire triangle or on its linear swept convex hull.
struct Bounds {double lo,hi;};
TD Bounds hull_gap(Shape s,const V* pts,int n,double eps=1.e-8,int limit=40){
 if(s.kind==Mesh){
  if(!(s.half>0.) || n>6 || n<1)return {NAN,NAN};
  const auto* view=reinterpret_cast<const mesh::MeshView*>(static_cast<unsigned long long>(s.half));
  mesh::Vec points[6];for(int i=0;i<n;++i)points[i]={{pts[i][0],pts[i][1],pts[i][2]}};
  auto interval=mesh::hull_mesh(*view,points,n);
  return interval.valid?Bounds{interval.lower,interval.upper}:Bounds{NAN,NAN};
 }
 V x=pts[0];for(int i=1;i<n;i++)x=plus(x,pts[i]);x=scale(x,1./n);
 Bounds best{-INFINITY,INFINITY};
 // Six axis-aligned support planes of the convex target provide immediate
 // certificates for face-on contact, even when the centroid is near a fillet.
 if(s.kind!=Plane)for(int axis=0;axis<3;axis++){
  double extent=s.kind==Box?s.ext[axis]:s.radius;
  if(s.kind==Cylinder&&axis==2)extent=s.half;
  if(s.kind==Capsule&&axis==2)extent+=s.half;
  for(int sign=-1;sign<=1;sign+=2){
   double lower=INFINITY;
   for(int i=0;i<n;i++)lower=fmin(lower,sign*pts[i][axis]-extent);
   best.lo=fmax(best.lo,lower);
  }
 }
 for(int it=0;it<limit;it++){auto a=sdf<DistanceNormal>(s,x);int k=0;double slope=dot(a.n,minus(pts[0],x));
  for(int i=1;i<n;i++){double v=dot(a.n,minus(pts[i],x));if(v<slope){slope=v;k=i;}}
  best.lo=fmax(best.lo,a.d+slope);best.hi=fmin(best.hi,a.d);
  if(best.hi-best.lo<=eps || best.lo>eps || !(best.hi>0))break;
  V dir=minus(pts[k],x);
  x=plus(x,scale(dir,shape_line_min(s,x,dir,20)));
 }
 if(best.lo>eps || !(best.hi>0))return best;
 // An optimum on a hull edge gives a supporting normal at its segment minimizer.
 for(int a=0;a<n;a++)for(int b=a+1;b<n;b++){
  V dir=minus(pts[b],pts[a]);if(dot(dir,dir)<1.e-22)continue;
  V z=plus(pts[a],scale(dir,shape_line_min(s,pts[a],dir,36)));auto g=sdf<DistanceNormal>(s,z);double lo=g.d;
  for(int j=0;j<n;j++)lo=fmin(lo,g.d+dot(g.n,minus(pts[j],z)));
  best.lo=fmax(best.lo,lo);best.hi=fmin(best.hi,g.d);
  if(best.lo>eps || !(best.hi>0))return best;
 }
 // Face-normal separating axes cover optima internal to a hull facet.
 for(int a=0;a<n;a++)for(int b=a+1;b<n;b++)for(int c=b+1;c<n;c++){
  V ab=minus(pts[b],pts[a]),ac=minus(pts[c],pts[a]);
  V v{{ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]}};
  double length=norm(v);if(!(length>1.e-14))continue;v=scale(v,1./length);
  for(int sign=-1;sign<=1;sign+=2){V u=scale(v,sign);double h=s.radius;
   if(s.kind==Capsule)h+=s.half*fabs(u[2]);
   if(s.kind==Box){h=s.edge;for(int j=0;j<3;j++)h+=(s.ext[j]-s.edge)*fabs(u[j]);}
   if(s.kind==Cylinder)h=s.edge+(s.half-s.edge)*fabs(u[2])+(s.radius-s.edge)*hypot(u[0],u[1]);
   if(s.kind==Plane)continue;
   double lower=INFINITY;for(int i=0;i<n;i++)lower=fmin(lower,dot(u,pts[i])-h);
   best.lo=fmax(best.lo,lower);if(best.lo>eps)return best;
  }
 }return best;
}
}

