#pragma once
namespace tactile {
struct Shape32 {int kind;float radius,half,edge;V32 ext;};
struct DistanceNormal32 {float d;V32 n;};
TD DistanceNormal32 distance_normal(Shape32 s,V32 p){
 DistanceNormal32 g{};
 if(s.kind==Plane){g.d=p[2];g.n[2]=1.f;return g;}
 if(s.kind==Capsule)p[2]-=fminf(s.half,fmaxf(-s.half,p[2]));
 if(s.kind==Sphere || s.kind==Capsule){
  float length=sqrtf(dot(p,p));g.d=length-s.radius;
  if(length>0.f)g.n=scale(p,1.f/length);else g.n[0]=1.f;
  return g;
 }
 if(s.kind==Box){
  float gap[3],squared=0.f;int nearest=0;
  for(int j=0;j<3;++j){
   gap[j]=fabsf(p[j])-s.ext[j]+s.edge;
   float positive=fmaxf(0.f,gap[j]);squared=fmaf(positive,positive,squared);
   if(gap[j]>gap[nearest])nearest=j;
  }
  if(!(squared>0.f)){g.d=gap[nearest]-s.edge;g.n[nearest]=p[nearest]>=0.f?1.f:-1.f;return g;}
  float length=sqrtf(squared);g.d=length-s.edge;
  for(int j=0;j<3;++j)if(gap[j]>0.f)g.n[j]=copysignf(gap[j]/length,p[j]);
  return g;
 }
 float radial=sqrtf(fmaf(p[0],p[0],p[1]*p[1]));
 float side=radial-s.radius+s.edge,cap=fabsf(p[2])-s.half+s.edge;
 float positive_side=fmaxf(0.f,side),positive_cap=fmaxf(0.f,cap);
 float length=sqrtf(fmaf(positive_side,positive_side,positive_cap*positive_cap));
 float wr=0.f,wz=0.f;
 if(length>0.f){g.d=length-s.edge;wr=positive_side/length;wz=positive_cap/length;}
 else {g.d=fmaxf(side,cap)-s.edge;if(side>=cap)wr=1.f;else wz=1.f;}
 if(radial>0.f){g.n[0]=wr*p[0]/radial;g.n[1]=wr*p[1]/radial;}else g.n[0]=wr;
 g.n[2]=copysignf(wz,p[2]);return g;
}
}
