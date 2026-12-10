#pragma once
namespace tactile {
// Bound the Euclidean distance between a six-point swept hull and the convex
// core of the rounded target. Every rejection uses a separating hyperplane;
// every intersection uses an explicit convex combination of support points.
TD V minkowski_min(Shape s,const V* points,V v){
 int k=0;double best=dot(points[0],v);
 for(int j=1;j<6;++j){double z=dot(points[j],v);if(z<best){best=z;k=j;}}
 V p=points[k];if(s.kind==Capsule){p[2]-=copysign(s.half,v[2]);return p;}
 for(int j=0;j<3;++j)p[j]-=copysign(s.ext[j]-s.edge,v[j]);
 return p;
}
struct DistanceSimplex {V p[4];int size;V nearest;};
TD bool project_distance(DistanceSimplex& a){
 // Vertices, edges and interiors of triangles suffice for a boundary point.
 // Retained convex weights yield an upper bound even when a face degenerates.
 double best=INFINITY;int mask=1;V q{};
 for(int i=0;i<a.size;++i){
  V x=a.p[i];double vv=dot(x,x);if(vv<best){best=vv;mask=1<<i;q=x;}
  for(int j=i+1;j<a.size;++j){
   V e=minus(a.p[j],x);double ee=dot(e,e);if(!(ee>1.e-26))continue;
   double t=-dot(x,e)/ee;
   if(t>0. && t<1.){V y=plus(x,scale(e,t));vv=dot(y,y);
    if(vv<best){best=vv;mask=(1<<i)|(1<<j);q=y;}}
   for(int k=j+1;k<a.size;++k){
    V f=minus(a.p[k],x),n=cross_axis(e,f);double nn=dot(n,n);
    if(!(nn>1.e-24*ee*dot(f,f)))continue;
    V neg=scale(x,-1.);double u=dot(cross_axis(neg,f),n)/nn,v=dot(cross_axis(e,neg),n)/nn;
    if(u>0. && v>0. && u+v<1.){V y=plus(x,plus(scale(e,u),scale(f,v)));vv=dot(y,y);
     if(vv<best){best=vv;mask=(1<<i)|(1<<j)|(1<<k);q=y;}}
   }
  }
 }
 if(a.size==4){
  V x=a.p[0],e=minus(a.p[1],x),f=minus(a.p[2],x),g=minus(a.p[3],x),t=scale(x,-1.);
  double det=dot(e,cross_axis(f,g));
  if(fabs(det)>1.e-12*sqrt(dot(e,e)*dot(f,f)*dot(g,g))){
   double u=dot(t,cross_axis(f,g))/det,v=dot(e,cross_axis(t,g))/det,w=dot(e,cross_axis(f,t))/det;
   // Reconstruct the witness to keep a numerical inside test conservative.
   if(u>=0. && v>=0. && w>=0. && u+v+w<=1.){
    a.nearest=plus(x,plus(scale(e,u),plus(scale(f,v),scale(g,w))));return true;
   }
  }
 }
 int n=0;for(int j=0;j<a.size;++j)if(mask&(1<<j))a.p[n++]=a.p[j];
 a.nearest=q;a.size=n;return false;
}
TD int swept_round_class(Shape shape,const V* points){
 double radius=shape.kind==Capsule?shape.radius:shape.edge;
 if(!(radius>0.))return 0;
 DistanceSimplex a{};V v=points[0];
 if(dot(v,v)<1.e-24)v[0]=1.;
 const double guard=1.e-9;
 for(int i=0;i<16;++i){
  double length=norm(v);if(!(length<INFINITY))return 0;
  if(i && length<radius-guard)return -1;
  if(!(length>1.e-20))return 0;
  V support=minkowski_min(shape,points,v);
  if(dot(v,support)>(radius+guard)*length)return 1;
  for(int j=0;j<a.size;++j){V d=minus(support,a.p[j]);if(dot(d,d)<1.e-26)return 0;}
  if(a.size==4)return 0;
  a.p[a.size++]=support;
  if(project_distance(a))return norm(a.nearest)<radius-guard?-1:0;
  v=a.nearest;
 }
 return 0;
}
// A plane-face time of impact is exact if the first crossing vertex falls
// inside the flat rectangle. Other features retain the swept-hull solver.
TD bool flat_box_hit(Shape s,const V* p,const V* delta,double& time){
 for(int axis=0;axis<3;++axis)for(int sign=-1;sign<=1;sign+=2){
  double t=INFINITY;int hit=-1;bool separated=true;
  for(int j=0;j<3;++j){
   double z=sign*p[j][axis]-s.ext[axis],dz=sign*delta[j][axis];
   if(!(z>1.e-10)){separated=false;break;}
   if(dz<0. && z/(-dz)<t){t=z/(-dz);hit=j;}
  }
  if(!separated)continue;
  if(t>1.+1.e-12){time=INFINITY;return true;}
  if(hit<0)continue;
  V x=plus(p[hit],scale(delta[hit],t));bool flat=true;
  for(int j=0;j<3;++j)if(j!=axis && fabs(x[j])>s.ext[j]-s.edge-1.e-10)flat=false;
  if(flat){time=fmax(0.,t-1.e-10/fmax(1.e-30,fabs(delta[hit][axis])));return true;}
 }
 return false;
}
}
