#pragma once
namespace tactile {
// Enumerate separating directions of vertex--edge, edge--edge and
// vertex--face pairs on the swept six-point hull and its rounded-box target.
// Every positive value is independently a supporting-plane certificate.
TD double complete_box_lower(const Shape& s,const V* x){
 double h=-INFINITY;
 for(int a=0;a<3;a++){V n{};n[a]=1;h=fmax(h,box_axis_gap(n,x,s));}
 for(int i=0;i<6;i++){
  V n{};for(int a=0;a<3;a++)n[a]=x[i][a]-fmin(s.ext[a]-s.edge,fmax(-s.ext[a]+s.edge,x[i][a]));
  h=fmax(h,box_axis_gap(n,x,s));
  for(int j=i+1;j<6;j++){
   V e=minus(x[j],x[i]);double e2=dot(e,e);if(!(e2>1.e-24))continue;
   for(int axis=0;axis<3;axis++){V y{};y[axis]=1;h=fmax(h,box_axis_gap(cross_axis(e,y),x,s));}
   for(int mask=0;mask<8;mask++){
    V corner{};for(int a=0;a<3;a++)corner[a]=((mask>>a)&1?1.:-1.)*(s.ext[a]-s.edge);
    V d=minus(corner,x[i]);double t=fmin(1.,fmax(0.,dot(d,e)/e2));
    h=fmax(h,box_axis_gap(minus(d,scale(e,t)),x,s));
   }
   for(int k=j+1;k<6;k++)h=fmax(h,box_axis_gap(cross_axis(e,minus(x[k],x[i])),x,s));
  }
 }
 return h;
}
}

