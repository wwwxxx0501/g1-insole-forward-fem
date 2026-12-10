#pragma once
namespace tactile {
// Finite edge pairs and eight core-box corners cover face-interior,
// edge/edge and vertex/face minima. Keep their quadrature sites distinct.
constexpr int box_edges=36,box_supports=box_edges+8,box_aux=3;
template<class S> TD auto box_corner(const S& s,int mask){
 using Vector=decltype(s.ext);using Real=decltype(dot(s.ext,s.ext));
 Vector v{};for(int j=0;j<3;j++)v[j]=(mask&(1<<j)?Real(1.):-Real(1.))*(s.ext[j]-s.edge);return v;
}
// Closest points of one material edge and one finite core-box edge.
// Centerline coordinates use the edge axis directly, so no normal equation
// divides by the sine of the angle in the exactly parallel case.
template<class S> TD auto core_line(const S& s,int id,int& axis){
 using Vector=decltype(s.ext);using Real=decltype(dot(s.ext,s.ext));
 int line=id%12;axis=line/4;int mask=line%4;Vector c{};
 for(int k=0;k<2;k++){int j=(axis+1+k)%3;c[j]=(mask&(1<<k)?Real(1.):-Real(1.))*(s.ext[j]-s.edge);}
 return c;
}
template<class S,class Vector> TD Vector delta_line(const S& s,Vector x,int id){
 using Real=decltype(dot(s.ext,s.ext));
 int axis;Vector c=core_line(s,id,axis);
 c[axis]=fmin(s.ext[axis]-s.edge,fmax(-s.ext[axis]+s.edge,x[axis]));
 return minus(x,c);
}
TD double edge_mollifier(V edge,int axis,double rest2,double& derivative,double coefficient=.001){
 double cross2=0.;
 for(int j=0;j<3;j++)if(j!=axis)cross2+=edge[j]*edge[j];
 double threshold=coefficient*rest2;
 if(cross2>=threshold){derivative=0.;return 1.;}
 double t=cross2/threshold;derivative=2.*(1.-t)/threshold;return t*(2.-t);
}
template<class S,class Vector> TD Vector material_support(const S& s,const Vector* p,int id){
 using Real=decltype(dot(s.ext,s.ext));
 Vector b{};
 if(id<box_edges){
  int i=id/12,j=(i+1)%3,axis;Vector core=core_line(s,id,axis),e=minus(p[j],p[i]),z=minus(p[i],core);
  Real length=s.ext[axis]-s.edge,ee=dot(e,e),num=Real(0.),den=Real(0.);
  for(int k=0;k<3;k++)if(k!=axis){num+=z[k]*e[k];den+=e[k]*e[k];}
  Real best=INFINITY,arg=Real(0.);
  Real candidates[5]={Real(0.),Real(1.),den>Real(0.)?cl01(-num/den):Real(.5),
     ee>Real(0.)?cl01((-dot(z,e)-length*e[axis])/ee):Real(0.),
     ee>Real(0.)?cl01((-dot(z,e)+length*e[axis])/ee):Real(0.)};
  for(int k=0;k<5;k++){
    Real t=candidates[k];Vector d=delta_line(s,plus(p[i],scale(e,t)),id);Real dd=dot(d,d);
    if(dd<best){best=dd;arg=t;}
  }
  b[i]=Real(1.)-arg;b[j]=arg;return b;
 }
 Vector c=box_corner(s,id-box_edges),u=minus(p[1],p[0]),v=minus(p[2],p[0]),z=minus(c,p[0]);
 Real uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),d=uu*vv-uv*uv;
 if(d>Real(1e-24)){
  Real s1=(dot(z,u)*vv-dot(z,v)*uv)/d,s2=(dot(z,v)*uu-dot(z,u)*uv)/d;
  if(s1>=Real(0.) && s2>=Real(0.) && s1+s2<=Real(1.))return Vector{{Real(1.)-s1-s2,s1,s2}};
 }
 Real best=INFINITY;
 for(int i=0;i<3;i++){
  int j=(i+1)%3;Vector e=minus(p[j],p[i]);Real den=dot(e,e);
  Real t=den>Real(0.)?cl01(dot(minus(c,p[i]),e)/den):Real(0.);
  Vector h=minus(plus(p[i],scale(e,t)),c);Real d2=dot(h,h);
  if(d2<best){best=d2;b=Vector{};b[i]=Real(1.)-t;b[j]=t;}
 }
 return b;
}
TD Jet material_gap(const Shape& s,const V& x,int id){
 if(id<box_edges){
  int axis;core_line(s,id,axis);V z=delta_line(s,x,id);
  Jet g=radial(z,3);
  if(fabs(x[axis])<s.ext[axis]-s.edge)
   for(int j=0;j<3;j++)g.H[3*j+axis]=g.H[3*axis+j]=0.;
  return shift(g,-s.edge);
 }
 return shift(radial(minus(x,box_corner(s,id-box_edges)),3),-s.edge);
}
}
