#pragma once
#include "mesh_exact_primitives.cuh"
namespace tactile { namespace mesh { namespace exact {
TM_HD double segment_squared(Vec a,Vec b,Vec p,Vec q){
 Vec u=sub(b,a),v=sub(q,p),w=sub(a,p);double aa=mesh::dot(u,u),bb=mesh::dot(u,v),cc=mesh::dot(v,v),dd=mesh::dot(u,w),ee=mesh::dot(v,w),det=aa*cc-bb*bb;
 if(!(aa>0&&cc>0))return INFINITY;
 double s=det>1.e-24*aa*cc?fmin(1.,fmax(0.,(bb*ee-cc*dd)/det)):0.,t=(bb*s+ee)/cc;
 if(t<0){t=0;s=fmin(1.,fmax(0.,-dd/aa));}else if(t>1){t=1;s=fmin(1.,fmax(0.,(bb-dd)/aa));}
 Vec delta=sub(add(a,mul(u,s)),add(p,mul(v,t)));return mesh::dot(delta,delta);
}
struct FaceResult {double force[9]{},hessian[81]{},energy=0;bool overflow=false,valid=true;};
template<int N> TM_HD void accumulate(FaceResult&out,D2<N> value,const int*corners){
 if(!finite(value.v)){out.valid=false;return;}
 out.energy+=value.v;for(int i=0;i<N;i++)out.force[3*corners[i/3]+i%3]-=value.g[i];
 psd<N>(value.h);
 for(int i=0;i<N;i++)for(int j=0;j<N;j++)out.hessian[9*(3*corners[i/3]+i%3)+3*corners[j/3]+j%3]+=value.h[N*i+j];
}
struct ActiveKeys {int vertices[MaxPerFace],nv=0;unsigned long long edges[MaxPerFace],fvkeys[MaxPerFace];int ne=0,nfv=0;bool overflow=false;};
TM_HD ActiveKeys active_keys(MeshView m,const Vec*skin,const int*ids,int count,double dh){
 ActiveKeys out;
 for(int k=0;k<count;k++){
  int tid=ids[k];auto t=m.triangles[tid];Vec object[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};
  for(int c=0;c<3;c++){
   auto h=closest_triangle(object[c],skin[0],skin[1],skin[2]);if(h.squared<dh*dh&&!insert(out.vertices,out.nv,t.v[c]))out.overflow=true;
   auto f=closest_triangle(skin[c],object[0],object[1],object[2]);if(f.squared<dh*dh&&!insert(out.fvkeys,out.nfv,3ull*tid+c))out.overflow=true;
   bool active=false;for(int s=0;s<3;s++)active|=segment_squared(skin[s],skin[(s+1)%3],object[c],object[(c+1)%3])<dh*dh;
   if(active&&!insert(out.edges,out.ne,edge_key(t.v[c],t.v[(c+1)%3])))out.overflow=true;
  }
 }
 return out;
}
// Complete candidate-local fixed-weight energy. Active keys are sorted before
// reduction; the result is independent of candidate traversal/duplicate order.
TM_HD FaceResult evaluate(MeshView m,const Vec*skin,const Vec*rest,double skin_area,const int*vertex_valence,const int*edge_valence,const int*ids,int count,const double*triangle_area,const double*vertex_area,const double*edge_area,double alpha,double dh){
 FaceResult out;int vertices[MaxPerFace],nv=0;unsigned long long edges[MaxPerFace],fvkeys[MaxPerFace];int ne=0,nfv=0;
 for(int k=0;k<count;k++){
  int tid=ids[k];auto t=m.triangles[tid];Vec object[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};
  for(int c=0;c<3;c++){
   auto h=closest_triangle(object[c],skin[0],skin[1],skin[2]);
   if(h.squared<dh*dh&&!insert(vertices,nv,t.v[c]))out.overflow=true;
   auto f=closest_triangle(skin[c],object[0],object[1],object[2]);
   if(f.squared<dh*dh&&!insert(fvkeys,nfv,3ull*tid+c))out.overflow=true;
   bool active=false;for(int s=0;s<3;s++)active|=segment_squared(skin[s],skin[(s+1)%3],object[c],object[(c+1)%3])<dh*dh;
   if(active&&!insert(edges,ne,edge_key(t.v[c],t.v[(c+1)%3])))out.overflow=true;
  }
 }
 if(out.overflow){out.valid=false;return out;}
 const int all[3]={0,1,2};
 for(int k=0;k<nv;k++)accumulate(out,vf(skin,m.vertices[vertices[k]],alpha*fmin(skin_area,vertex_area[vertices[k]]),dh),all);
 for(int k=0;k<nfv;k++){
  int tid=int(fvkeys[k]/3),corner=int(fvkeys[k]%3);auto t=m.triangles[tid];Vec object[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};int index[1]={corner};
  accumulate(out,fv(skin[corner],object,alpha*fmin(skin_area,triangle_area[tid])/vertex_valence[corner],dh),index);
 }
 for(int k=0;k<ne;k++){
  int v0=int(edges[k]>>32),v1=int(unsigned(edges[k]));Vec object[2]={m.vertices[v0],m.vertices[v1]};
  double object_weight=INFINITY; // Stable incident-triangle area, independent of cache ordering.
  for(int t=0;t<count;t++){int tid=ids[t];auto tri=m.triangles[tid];for(int j=0;j<3;j++)if(edge_key(tri.v[j],tri.v[(j+1)%3])==edges[k])object_weight=fmin(object_weight,edge_area[m.edge_key[3*tid+j]]);}
  for(int s=0;s<3;s++)if(segment_squared(skin[s],skin[(s+1)%3],object[0],object[1])<dh*dh){
   Vec edge[2]={skin[s],skin[(s+1)%3]};Vec d=sub(rest[(s+1)%3],rest[s]);int index[2]={s,(s+1)%3};
   accumulate(out,ee(edge,object,mesh::dot(d,d),alpha*fmin(skin_area,object_weight)/edge_valence[s],dh),index);
  }
 }
 return out;
}
} } }
