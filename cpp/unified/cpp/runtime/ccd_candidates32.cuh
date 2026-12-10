#pragma once
// FP32 GJK constructs candidate directions only. Acceptance is independently
// proved with the outward-rounded intervals in ccd_interval32.cuh.
namespace ccd_interval32 {
struct V {float v[3];__device__ float& operator[](int i){return v[i];}__device__ float operator[](int i)const{return v[i];}};
__device__ V plus(V a,V b){for(int i=0;i<3;++i)a[i]+=b[i];return a;}
__device__ V minus(V a,V b){for(int i=0;i<3;++i)a[i]-=b[i];return a;}
__device__ V scale(V a,float t){for(int i=0;i<3;++i)a[i]*=t;return a;}
__device__ float dot(V a,V b){return fmaf(a[0],b[0],fmaf(a[1],b[1],a[2]*b[2]));}
__device__ V cross_axis(V a,V b){return {{fmaf(a[1],b[2],-a[2]*b[1]),fmaf(a[2],b[0],-a[0]*b[2]),fmaf(a[0],b[1],-a[1]*b[0])}};}
struct DistanceSimplex {V p[4];int size;V nearest;};
__device__ bool project_distance(DistanceSimplex& a){
 // Vertices, edges and interiors of triangles suffice for a boundary point.
 // Retained convex weights yield an upper bound even when a face degenerates.
 float best=INFINITY;int mask=1;V q{};
 for(int i=0;i<a.size;++i){
  V x=a.p[i];float vv=dot(x,x);if(vv<best){best=vv;mask=1<<i;q=x;}
  for(int j=i+1;j<a.size;++j){
   V e=minus(a.p[j],x);float ee=dot(e,e);if(!(ee>1.e-26f))continue;
   float t=-dot(x,e)/ee;
   if(t>0.f && t<1.f){V y=plus(x,scale(e,t));vv=dot(y,y);
    if(vv<best){best=vv;mask=(1<<i)|(1<<j);q=y;}}
   for(int k=j+1;k<a.size;++k){
    V f=minus(a.p[k],x),n=cross_axis(e,f);float nn=dot(n,n);
    if(!(nn>1.e-24f*ee*dot(f,f)))continue;
    V neg=scale(x,-1.f);float u=dot(cross_axis(neg,f),n)/nn,v=dot(cross_axis(e,neg),n)/nn;
    if(u>0.f && v>0.f && u+v<1.f){V y=plus(x,plus(scale(e,u),scale(f,v)));vv=dot(y,y);
     if(vv<best){best=vv;mask=(1<<i)|(1<<j)|(1<<k);q=y;}}
   }
  }
 }
 if(a.size==4){
  V x=a.p[0],e=minus(a.p[1],x),f=minus(a.p[2],x),g=minus(a.p[3],x),t=scale(x,-1.f);
  float det=dot(e,cross_axis(f,g));
  if(fabsf(det)>1.e-12f*sqrtf(dot(e,e)*dot(f,f)*dot(g,g))){
   float u=dot(t,cross_axis(f,g))/det,v=dot(e,cross_axis(t,g))/det,w=dot(e,cross_axis(f,t))/det;
   // Reconstruct the witness to keep a numerical inside test conservative.
   if(u>=0.f && v>=0.f && w>=0.f && u+v+w<=1.f){
    a.nearest=plus(x,plus(scale(e,u),plus(scale(f,v),scale(g,w))));return true;
   }
  }
 }
 int n=0;for(int j=0;j<a.size;++j)if(mask&(1<<j))a.p[n++]=a.p[j];
 a.nearest=q;a.size=n;return false;
}
}
