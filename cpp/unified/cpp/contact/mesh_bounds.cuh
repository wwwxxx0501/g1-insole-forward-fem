#pragma once
#include "mesh_bvh.cuh"
namespace tactile { namespace mesh {
struct Simplex {Vec p[4];int count=0;Vec nearest{};};
TM_HD bool project_simplex(Simplex& s){
 double best=INFINITY;int mask=0;Vec nearest{};
 for(int i=0;i<s.count;++i){
  double q=dot(s.p[i],s.p[i]);if(q<best){best=q;mask=1<<i;nearest=s.p[i];}
  for(int j=i+1;j<s.count;++j){
   Vec e=sub(s.p[j],s.p[i]);double ee=dot(e,e);
   if(ee>0){double t=-dot(s.p[i],e)/ee;
    if(t>0&&t<1){Vec p=add(s.p[i],mul(e,t));q=dot(p,p);
     if(q<best){best=q;mask=(1<<i)|(1<<j);nearest=p;}
    }
   }
   for(int k=j+1;k<s.count;++k){
    Vec f=sub(s.p[k],s.p[i]),n=cross(e,f);double nn=dot(n,n);
    if(!(nn>1.e-24*ee*dot(f,f)))continue;
    Vec neg=mul(s.p[i],-1.);double u=dot(cross(neg,f),n)/nn,v=dot(cross(e,neg),n)/nn;
    if(u>0&&v>0&&u+v<1){
     Vec p=add(s.p[i],add(mul(e,u),mul(f,v)));q=dot(p,p);
     if(q<best){best=q;mask=(1<<i)|(1<<j)|(1<<k);nearest=p;}
    }
   }
  }
 }
 if(s.count==4){
  Vec a=s.p[0],e=sub(s.p[1],a),f=sub(s.p[2],a),g=sub(s.p[3],a),neg=mul(a,-1.);
  double det=dot(e,cross(f,g)),scale=sqrt(dot(e,e)*dot(f,f)*dot(g,g));
  if(fabs(det)>1.e-14*scale){
   double u=dot(neg,cross(f,g))/det,v=dot(e,cross(neg,g))/det,w=dot(e,cross(f,neg))/det;
   if(u>=0&&v>=0&&w>=0&&u+v+w<=1){
    s.nearest=add(a,add(mul(e,u),add(mul(f,v),mul(g,w))));return true;
   }
  }
 }
 int keep=0;for(int i=0;i<s.count;++i)if(mask&(1<<i))s.p[keep++]=s.p[i];
 s.count=keep;s.nearest=nearest;return false;
}
TM_HD Vec support_min(const Vec* hull,int count,const Vec* tri,Vec direction){
 int a=0,b=0;
 for(int i=1;i<count;++i)if(dot(hull[i],direction)<dot(hull[a],direction))a=i;
 for(int i=1;i<3;++i)if(dot(tri[i],direction)>dot(tri[b],direction))b=i;
 return sub(hull[a],tri[b]);
}
// Feasible feature-pair witnesses only seed GJK; support planes still certify.
// Clamp every segment coordinate so its pair stays in the two closed triangles.
TM_HD Vec triangle_pair_witness(const Vec* a,const Vec* b,double& squared){
 Vec direction{};squared=INFINITY;
 for(int i=0;i<3;++i){
  auto q=closest_triangle(a[i],b[0],b[1],b[2]);
  if(q.squared<squared){squared=q.squared;direction=sub(a[i],q.point);}
  q=closest_triangle(b[i],a[0],a[1],a[2]);
  if(q.squared<squared){squared=q.squared;direction=sub(q.point,b[i]);}
 }
 for(int i=0;i<3;++i)for(int j=0;j<3;++j){
  Vec u=sub(a[(i+1)%3],a[i]),v=sub(b[(j+1)%3],b[j]),w=sub(a[i],b[j]);
  double aa=dot(u,u),bb=dot(u,v),cc=dot(v,v),dd=dot(u,w),ee=dot(v,w),den=aa*cc-bb*bb;
  if(!(aa>0&&cc>0))continue;
  double x=den>64*Epsilon*aa*cc?fmin(1.,fmax(0.,(bb*ee-cc*dd)/den)):0.;
  double y=(bb*x+ee)/cc;
  if(y<0){y=0;x=fmin(1.,fmax(0.,-dd/aa));}
  else if(y>1){y=1;x=fmin(1.,fmax(0.,(bb-dd)/aa));}
  Vec delta=sub(add(a[i],mul(u,x)),add(b[j],mul(v,y)));double d=dot(delta,delta);
  if(d<squared){squared=d;direction=delta;}
 }
 return direction;
}
// GJK interval: support planes give LOWER bounds, convex-combination witnesses
// give UPPER bounds. Never relabel a closest-point iterate as a certificate.
// Keep the GJK simplex workspace in a separate device frame from the BVH
// traversal stack. Fully inlined nesting faulted the six-point sweep GPU test.
#ifdef __CUDACC__
__host__ __device__ __noinline__ inline
#else
inline
#endif
Interval hull_triangle(const Vec* hull,int count,const Vec* tri,int limit=96,double stop_lower=INFINITY,bool feature_seed=false){
 Interval out;out.valid=count>0&&count<=6;if(!out.valid)return out;
 double coordinate=1.;
 for(int i=0;i<count;++i)coordinate=fmax(coordinate,length(hull[i]));
 for(int i=0;i<3;++i)coordinate=fmax(coordinate,length(tri[i]));
 const double guard=2048*Epsilon*coordinate;
 // Triangle support-plane separation remains tight for almost touching flat
 // faces, where a tiny GJK simplex can lose significant digits.
 Vec face_n=unit(cross(sub(tri[1],tri[0]),sub(tri[2],tri[0])));
 for(int sign=-1;sign<=1;sign+=2){
  double plane=INFINITY;
  for(int i=0;i<count;++i)plane=fmin(plane,sign*dot(face_n,sub(hull[i],tri[0])));
  out.lower=fmax(out.lower,plane-guard);
 }
 if(out.lower>=stop_lower)return {out.lower,INFINITY,0,true};
 Simplex s;Vec v=sub(hull[0],tri[0]);
 if(feature_seed&&count==3){double q;Vec seed=triangle_pair_witness(hull,tri,q);
  if(finite(q)&&q>guard*guard){v=seed;out.upper=fmin(out.upper,sqrt(q)+guard);}}
 if(!(length(v)>0))return {0,guard,0,true};
 for(int it=0;it<limit;++it){
  out.iterations=it+1;double len=length(v);
  if(!(len>guard)){out.upper=fmin(out.upper,len+guard);break;}
  Vec p=support_min(hull,count,tri,v);
  double lower=fmax(0.,dot(p,v)/len-guard);
  out.lower=fmax(out.lower,lower);
  if(out.lower>=stop_lower){out.upper=INFINITY;break;}
  if(out.upper-out.lower<=4*guard)break;
  bool duplicate=false;for(int j=0;j<s.count;++j)if(length(sub(p,s.p[j]))<=guard)duplicate=true;
  if(duplicate||s.count>=4)break;
  s.p[s.count++]=p;
  if(project_simplex(s)){out.upper=fmin(out.upper,length(s.nearest)+guard);break;}
  v=s.nearest;out.upper=fmin(out.upper,length(v)+guard);
  if(out.upper-out.lower<=4*guard)break;
 }
 if(out.lower>out.upper){out.valid=false;out.lower=0;}return out;
}
TM_HD double aabb_lower(Vec lo,Vec hi,const Node& n){
 double q=0;for(int i=0;i<3;++i){double d=fmax(0.,fmax(n.lo[i]-hi[i],lo[i]-n.hi[i]));q+=d*d;}
 double guard=256*Epsilon*(1+length(lo)+length(hi)+length(n.lo)+length(n.hi));
 return fmax(0.,sqrt(q)-guard);
}
// A positive lower bound certifies the ENTIRE hull stays outside the actual
// mesh, including reverse vertex-face/edge-edge pairs, not just sample points.
TM_HD Interval hull_mesh(MeshView m,const Vec* points,int count,bool seed_upper=true,bool tighten=true){
 Interval out;out.lower=INFINITY;out.upper=INFINITY;out.valid=m.nn>0&&count>0&&count<=6;
 if(!out.valid){out.lower=0;return out;}
 // A positive global separating plane also separates the complete hull
 // (including swept six-point hulls). Signed physical geometry is untouched.
 double support_lower=0;
 for(int k=0;k<m.support_count;++k){
  double lb=INFINITY;for(int i=0;i<count;++i)lb=fmin(lb,dot(m.support_normal[k],points[i])-m.support_offset[k]);
  double guard=2048*Epsilon*(1+length(points[0])+fabs(m.support_offset[k]));
  support_lower=fmax(support_lower,lb-guard);
 }
 if(support_lower>0){out.lower=support_lower;out.upper=INFINITY;out.support_exit=true;return out;}
  Vec lo=points[0],hi=lo;int seed_ids[6];int seed_count=0;
 for(int k=0;k<count;++k){
    auto jet=closest(m,points[k],-1,tighten);if(!jet.valid){out.valid=false;out.lower=0;return out;}
  if(!(jet.d>0)){out.lower=-INFINITY;out.upper=jet.d;return out;}
  double guard=1024*Epsilon*(1+length(points[k])+m.radius);
  if(seed_upper)out.upper=fmin(out.upper,jet.d+guard);
  bool duplicate=false;for(int j=0;j<seed_count;++j)if(seed_ids[j]==jet.triangle)duplicate=true;
  if(!duplicate)seed_ids[seed_count++]=jet.triangle;
  for(int a=0;a<3;++a){lo[a]=fmin(lo[a],points[k][a]);hi[a]=fmax(hi[a],points[k][a]);}
 }
 if(tighten)for(int k=0;k<seed_count;++k){
  auto t=m.triangles[seed_ids[k]];Vec tri[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};
  auto gap=hull_triangle(points,count,tri,96,fmin(out.lower,out.upper),true);++out.triangles_tested;out.iterations+=gap.iterations;
  if(!gap.valid){out.lower=0;out.valid=false;return out;}
  out.lower=fmin(out.lower,gap.lower);out.upper=fmin(out.upper,gap.upper);
  if(!(out.lower>0))return out;
 }
 int stack[64],sp=0;stack[sp++]=0;
 while(sp){
  const auto& node=m.nodes[stack[--sp]];++out.nodes_visited;
  double cutoff=tighten?fmin(out.lower,out.upper):out.upper;
  double node_lower=aabb_lower(lo,hi,node);
  if(tighten?node_lower>=cutoff:node_lower>cutoff)continue;
  if(node.count){
   for(int k=0;k<node.count;++k){
    auto t=m.triangles[m.order[node.first+k]];
    Vec triangle[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};
    if(tighten){
     Node b{};b.lo=b.hi=triangle[0];
     for(int j=1;j<3;++j)for(int a=0;a<3;++a){b.lo[a]=fmin(b.lo[a],triangle[j][a]);b.hi[a]=fmax(b.hi[a],triangle[j][a]);}
     if(aabb_lower(lo,hi,b)>=fmin(out.lower,out.upper))continue;
    }
    auto gap=hull_triangle(points,count,triangle,96,tighten?fmin(out.lower,out.upper):INFINITY,tighten);++out.triangles_tested;
    if(!gap.valid){out.lower=0;out.valid=false;return out;}
    out.iterations+=gap.iterations;out.lower=fmin(out.lower,gap.lower);out.upper=fmin(out.upper,gap.upper);
    if(tighten && !(out.lower>0))return out;
   }
  }else{
   if(sp+2>64){out.valid=false;out.lower=0;return out;}
   if(!tighten){stack[sp++]=node.left;stack[sp++]=node.right;}
   else{
    double left=aabb_lower(lo,hi,m.nodes[node.left]),right=aabb_lower(lo,hi,m.nodes[node.right]);
    cutoff=fmin(out.lower,out.upper);
    if(left<right){if(right<cutoff)stack[sp++]=node.right;if(left<cutoff)stack[sp++]=node.left;}
    else{if(left<cutoff)stack[sp++]=node.left;if(right<cutoff)stack[sp++]=node.right;}
   }
  }
 }
 return out;
}
struct Advance {double alpha=0;int iterations=0;bool full=false,valid=false;};
TM_HD Advance conservative_advance(MeshView m,const Vec* p,const Vec* delta,int count=3,int limit=96){
 Advance out;double speed=0;
 for(int k=0;k<count;++k)speed=fmax(speed,length(delta[k]));
 Vec current[6];
 for(int it=0;it<limit;++it){
  for(int k=0;k<count;++k)current[k]=add(p[k],mul(delta[k],out.alpha));
  auto b=hull_mesh(m,current,count);out.iterations=it+1;
  if(!b.valid||!(b.lower>0))return out;
  out.valid=true;
  if(!(speed>0)||b.lower>speed*(1-out.alpha)){
   out.alpha=1.;out.full=true;return out;
  }
  double step=.8*b.lower/speed;
  if(!(step>1.e-14))return out;
  out.alpha=fmin(1.,out.alpha+step);
 }
 return out; // partial certified step, not a false full-step success
}
} }

