#pragma once
#include "primitives.cuh"
namespace tactile {
constexpr int CapsuleChain=5;
TD const double* link_pose(const double* shape,int i,bool previous=false){
 return shape+7+12*(i+(previous?int(shape[6]):0));
}
TD V link_vector(const double* pose,V v,bool transpose=false){
 V out{};
 for(int a=0;a<3;++a)for(int j=0;j<3;++j)
   out[a]+=pose[transpose?3*j+a:3*a+j]*v[j];
 return out;
}
TD V link_local(const double* pose,V x){
 return link_vector(pose,minus(x,V{{pose[9],pose[10],pose[11]}}));
}
TD int chain_owner(const double* shape,V x,bool previous=false,unsigned candidates=~0u){
 int owner=0;double best=INFINITY;
 const int count=int(shape[6]);candidates&=(1u<<count)-1;
 while(candidates){
#ifdef __CUDA_ARCH__
  int i=__ffs(candidates)-1;
#else
  int i=__builtin_ctz(candidates);
#endif
  candidates&=candidates-1;
  V z=link_local(link_pose(shape,i,previous),x);
  z[2]-=fmin(shape[1],fmax(-shape[1],z[2]));
  const double d2=dot(z,z);
  if(d2+1.e-12<best){best=d2;owner=i;}
 }
 return owner;
}
// A separating direction certifies the distance of the *entire* swept
// convex hull to the capsule, not just distances at its sampled vertices.
TD double capsule_plane_lower(const Shape& s,const V* p,int n,V axis){
 double length=norm(axis);if(!(length>1.e-15))return -INFINITY;
 double least=INFINITY;for(int i=0;i<n;++i)least=fmin(least,dot(axis,p[i]));
 return (least-s.half*fabs(axis[2]))/length-s.radius-1.e-10;
}
TD double capsule_fast_lower(const Shape& s,const V* p,int n){
 V center{};for(int j=0;j<n;++j)center=plus(center,p[j]);center=scale(center,1./n);
 center[2]-=fmin(s.half,fmax(-s.half,center[2]));
 double best=capsule_plane_lower(s,p,n,center);
 if(best>0.)return best;
 // Face normals and edge/central-axis separating planes are important
 // for tangential sliding over a nearly parallel cylindrical shaft.
 for(int face=0;face<n;face+=3){
  V a=minus(p[face+1],p[face]),b=minus(p[face+2],p[face]);
  V normal{{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};
  if(dot(normal,p[face])<0.)normal=scale(normal,-1.);
  best=fmax(best,capsule_plane_lower(s,p,n,normal));if(best>0.)return best;
  for(int j=0;j<3;++j){
   V e=minus(p[face+(j+1)%3],p[face+j]),radial{{e[1],-e[0],0.}};
   if(dot(radial,p[face+j])<0.)radial=scale(radial,-1.);
   best=fmax(best,capsule_plane_lower(s,p,n,radial));if(best>0.)return best;
  }
 }
 return best;
}
TD double* site_owners(const double* shape){return const_cast<double*>(shape+7+24*int(shape[6]));}
}
