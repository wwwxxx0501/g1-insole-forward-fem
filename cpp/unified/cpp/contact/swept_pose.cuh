#pragma once
#include "primitives.cuh"
namespace tactile {
TD V cross(V a,V b){return V{{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
TD V rotate(V x,V axis,double theta){
 double c=cos(theta),s=sin(theta);
 return plus(plus(scale(x,c),scale(cross(axis,x),s)),scale(axis,dot(axis,x)*(1-c)));
}
// Relative positions a,b (triangle vertices minus object centre), both expressed
// in the initial object axes. Rotation axis is unit, angle is that of the inverse pose.
// Assumes affine translations/displacements and constant angular speed over the step.
TD double certify_pose_sweep(Shape obj,const V a[3],const V b[3],V axis,double angle,int subdivisions){
 if(subdivisions<=0 || !(fabs(norm(axis)-1)<1e-10) || !(fabs(angle)<=3.141592653589794))return -INFINITY;
 double radius=0,speed=0;for(int j=0;j<3;j++){
  radius=fmax(radius,fmax(norm(a[j]),norm(b[j])));speed=fmax(speed,norm(minus(b[j],a[j])));
 }
 const double curvature=angle*angle*radius+2*fabs(angle)*speed;
 double lower=INFINITY;
 for(int k=0;k<subdivisions;k++){V v[6];
  for(int side=0;side<2;side++){double t=double(k+side)/subdivisions;
   for(int j=0;j<3;j++)v[side*3+j]=rotate(plus(a[j],scale(minus(b[j],a[j]),t)),axis,t*angle);}
  // Interpolation remainder bound sup |x''(t)| * (dt)^2 / 8 and 1-Lipschitz distance.
  lower=fmin(lower,hull_gap(obj,v,6).lo-curvature/(8.*subdivisions*subdivisions));
 }
 return lower;
}
}
