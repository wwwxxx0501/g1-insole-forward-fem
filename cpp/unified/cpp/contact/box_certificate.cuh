#pragma once
// Positive values are conservative support-plane lower bounds on the entire
// swept convex hull. Unresolved cases still use the original geometry proof.
namespace tactile {
TD double box_axis_gap(V n,const V* x,const Shape& s){
 double n2=dot(n,n);
 if(!(n2>1.e-24))return -INFINITY;
 n=scale(n,1./sqrt(n2));
 double support=s.edge;
 for(int j=0;j<3;j++)support+=(s.ext[j]-s.edge)*fabs(n[j]);
 double a=INFINITY,b=INFINITY;
 for(int i=0;i<6;i++){double h=dot(x[i],n);a=fmin(a,h);b=fmin(b,-h);}
 return fmax(a,b)-support-1.e-10;
}
TD V cross_axis(V a,V b){return V{{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
TD double fast_box_bound(const Shape& s,const V* x){
 for(int j=0;j<3;j++){V n{};n[j]=1.;double h=box_axis_gap(n,x,s);if(h>1.e-9)return h;}
 for(int i=0;i<6;i++){
  V n{};double maximum=-INFINITY;
  for(int j=0;j<3;j++){double z=fabs(x[i][j])-(s.ext[j]-s.edge);
   n[j]=copysign(fmax(z,0.),x[i][j]);maximum=fmax(maximum,z);}
  // A point inside the rounded shape certifies that the swept hull is infeasible.
  double d=norm(n)+fmin(maximum,0.)-s.edge;
  if(d < -1.e-10)return -INFINITY;
  double h=box_axis_gap(n,x,s);if(h>1.e-9)return h;
 }
 for(int i=0;i<6;i+=3){
  double h=box_axis_gap(cross_axis(minus(x[i+1],x[i]),minus(x[i+2],x[i])),x,s);
  if(h>1.e-9)return h;
 }
 for(int i=0;i<3;i++){V e=minus(x[(i+1)%3],x[i]);
  for(int j=0;j<3;j++){V n{};n[j]=1.;double h=box_axis_gap(cross_axis(e,n),x,s);if(h>1.e-9)return h;}}
 return 0.;
}
}

