#pragma once
#include "mesh_context.cuh"
#include "mesh_exact_first.cuh"
namespace tactile { namespace mesh { namespace pure {
struct Keys {int*vertices;unsigned long long*edges,*fv;int nv=0,ne=0,nfv=0;bool overflow=false;double*edge_area=nullptr;};
template<class T> TM_HD bool insert(T*ids,int&count,T key){
 int lo=0,hi=count;while(lo<hi){int mid=(lo+hi)/2;if(ids[mid]<key)lo=mid+1;else hi=mid;}int i=lo;if(i<count&&ids[i]==key)return true;
 if(count>=PureMaxPerFace)return false;for(int j=count;j>i;j--)ids[j]=ids[j-1];ids[i]=key;count++;return true;
}
TM_HD bool insert_edge(Keys&k,unsigned long long key,double area){
 int lo=0,hi=k.ne;while(lo<hi){int mid=(lo+hi)/2;if(k.edges[mid]<key)lo=mid+1;else hi=mid;}
 if(lo<k.ne&&k.edges[lo]==key)return true;if(k.ne>=PureMaxPerFace)return false;
 for(int j=k.ne;j>lo;j--){k.edges[j]=k.edges[j-1];k.edge_area[j]=k.edge_area[j-1];}
 k.edges[lo]=key;k.edge_area[lo]=area;k.ne++;return true;
}
TM_HD Keys active(DeviceContext&c,int f,double dh){
 Keys k{c.pure_vertices+size_t(f)*PureMaxPerFace,c.pure_edges+size_t(f)*PureMaxPerFace,c.pure_fvkeys+size_t(f)*PureMaxPerFace};
 k.edge_area=c.pure_edge_areas+size_t(f)*PureMaxPerFace;
 auto cache=c.faces[f];const Vec*skin=cache.face;
 for(int i=0;i<cache.count;i++){
  int tid=c.candidates[size_t(f)*c.candidate_capacity+i];auto t=c.mesh.triangles[tid];Vec obj[3]={c.mesh.vertices[t.v[0]],c.mesh.vertices[t.v[1]],c.mesh.vertices[t.v[2]]};
  for(int j=0;j<3;j++){
   auto q=closest_triangle(obj[j],skin[0],skin[1],skin[2]);if(q.squared<dh*dh&&!insert(k.vertices,k.nv,t.v[j]))k.overflow=true;
   q=closest_triangle(skin[j],obj[0],obj[1],obj[2]);if(q.squared<dh*dh&&!insert(k.fv,k.nfv,3ull*tid+j))k.overflow=true;
   bool near=false;for(int s=0;s<3;s++)near|=exact::segment_squared(skin[s],skin[(s+1)%3],obj[j],obj[(j+1)%3])<dh*dh;
   if(near&&!insert_edge(k,exact::edge_key(t.v[j],t.v[(j+1)%3]),c.edge_area[c.mesh.edge_key[3*tid+j]]))k.overflow=true;
  }
 }
 c.pure_counts[3*f]=k.nv;c.pure_counts[3*f+1]=k.ne;c.pure_counts[3*f+2]=k.nfv;return k;
}
struct Term {FrozenFrictionPrim fr;double d=INFINITY,weight=0,m=1,dm=0;Vec gradz{};int kind=0,index=0,owner=0;bool active=false;};
// Inside a triangle the shortest offset is normal to its plane. Form it
// directly so a long, narrow facet does not amplify barycentric roundoff
// when two almost coincident positions are subtracted.
TM_HD Vec closest_offset(Vec p,const Vec* tri,const exact::BaryPoint& q,bool project){
 if(project && q.w[0]>0. && q.w[1]>0. && q.w[2]>0.){
  Vec n=cross(sub(tri[1],tri[0]),sub(tri[2],tri[0]));
  return mul(n,dot(sub(p,tri[0]),n)/dot(n,n));
 }
 return sub(p,q.point);
}
TM_HD Term term(DeviceContext&c,int f,const Vec*rest,const Keys&keys,int i,double area,double dh){
 Term o;auto skin=c.faces[f].face;Vec delta{};o.index=i;
 if(i<keys.nv){
  o.kind=0;int v=keys.vertices[i];if(c.vertex_body)o.owner=c.vertex_body[v];auto q=exact::bary_point(c.mesh.vertices[v],skin);delta=c.projected_face_gap?mul(closest_offset(c.mesh.vertices[v],skin,q,true),-1.):sub(q.point,c.mesh.vertices[v]);for(int j=0;j<3;j++)o.fr.bary[j]=q.w[j];
  o.weight=c.c_vf*fmin(area,c.vertex_area[v]);
 }else if((i-=keys.nv)<keys.nfv){
  o.kind=1;int tid=int(keys.fv[i]/3),corner=int(keys.fv[i]%3);auto t=c.mesh.triangles[tid];if(c.vertex_body)o.owner=c.vertex_body[t.v[0]];Vec obj[3]={c.mesh.vertices[t.v[0]],c.mesh.vertices[t.v[1]],c.mesh.vertices[t.v[2]]};auto q=exact::bary_point(skin[corner],obj);delta=closest_offset(skin[corner],obj,q,c.projected_face_gap);o.fr.bary[corner]=1;
  o.weight=c.c_fv*area/3.;
 }else{
  i-=keys.nfv;o.kind=2;int edge=i/3,s=i%3,t=(s+1)%3;auto key=keys.edges[edge];if(c.vertex_body)o.owner=c.vertex_body[int(key>>32)];Vec p=c.mesh.vertices[int(key>>32)],q=c.mesh.vertices[int(unsigned(key))],v=sub(q,p),u=sub(skin[t],skin[s]),w=sub(skin[s],p);
  double aa=dot(u,u),bb=dot(u,v),cc=dot(v,v),dd=dot(u,w),ee=dot(v,w),det=aa*cc-bb*bb;
  double a=det>1.e-24*aa*cc?fmin(1.,fmax(0.,(bb*ee-cc*dd)/det)):0.,b=(bb*a+ee)/cc;
  if(b<0){b=0;a=fmin(1.,fmax(0.,-dd/aa));}else if(b>1){b=1;a=fmin(1.,fmax(0.,(bb-dd)/aa));}
  delta=sub(add(skin[s],mul(u,a)),add(p,mul(v,b)));o.fr.bary[s]=1-a;o.fr.bary[t]=a;
  const double obj_area=keys.edge_area[edge];
  o.weight=c.c_ee*fmin(area/3.,obj_area)/c.skin_edge_valence[3*f+s];
  Vec r=sub(rest[t],rest[s]),cp=cross(u,v);double eps=.001*dot(r,r)*cc,z=dot(cp,cp)/eps;
  o.m=z<1?z*(3-3*z+z*z):1.;o.dm=z<1?3*(1-z)*(1-z):0.;for(int j=0;j<3;j++)o.gradz[j]=2*(cc*u[j]-bb*v[j])/eps;
 }
 o.d=length(delta);o.active=o.d<dh;
 if(o.active){auto b=tactile::barrier(o.d,o.weight,dh);o.fr.lambda_lag=b.pressure*o.m;for(int j=0;j<3;j++)o.fr.n_lag[j]=delta[j]/o.d;}
 return o;
}
TM_HD void previous_point(FrozenFrictionPrim&fr,const double*X,const double*previous,const double*prior,const double*anchor,const int*tri){
 Vec old{},offset{};for(int k=0;k<3;k++)for(int j=0;j<3;j++){old[j]+=fr.bary[k]*(X[3*tri[k]+j]+previous[3*tri[k]+j]);if(anchor)offset[j]+=fr.bary[k]*anchor[3*tri[k]+j];}
 for(int i=0;i<3;i++){fr.x_prev_obj[i]=-offset[i];for(int j=0;j<3;j++)fr.x_prev_obj[i]+=prior[3*i+j]*(old[j]-prior[9+j]);}
}
TM_HD void friction(exact::FaceResult&out,const FrozenFrictionPrim&fr,const Vec*skin,double mu,double eps,bool hessian){
 if(!(fr.lambda_lag>0.)||!(mu>0.))return;Vec x{},s{},n{{fr.n_lag[0],fr.n_lag[1],fr.n_lag[2]}};
 for(int k=0;k<3;k++)x=add(x,mul(skin[k],fr.bary[k]));for(int j=0;j<3;j++)s[j]=x[j]-fr.x_prev_obj[j];s=sub(s,mul(n,dot(n,s)));
 double l=length(s),phi=l<eps?2/eps-l/(eps*eps):1/l,psi=l<eps?(l>0?1/(eps*eps*l):0):1/(l*l*l),f0=l<eps?l*l/eps-l*l*l/(3*eps*eps):l-eps/3,scale=mu*fr.lambda_lag;
 out.energy+=scale*f0;
 for(int a=0;a<3;a++)for(int i=0;i<3;i++){
  out.force[3*a+i]-=fr.bary[a]*scale*phi*s[i];
  if(hessian)for(int b=0;b<3;b++)for(int j=0;j<3;j++)out.hessian[9*(3*a+i)+3*b+j]+=fr.bary[a]*fr.bary[b]*scale*(phi*((i==j)-n[i]*n[j])-psi*s[i]*s[j]);
 }
}
TM_HD exact::FaceResult evaluate(DeviceContext&c,int f,const Vec*rest,double area,double dh,double mu,double eps,const double*X,const double*previous,const double*prior,const double*anchor,const int*tri,bool lag,bool hessian,bool freeze=false,const Keys*provided=nullptr,int begin=0,int stride=1,double omega=1.,int body=-1){
 exact::FaceResult out;auto cache=c.faces[f];Keys keys=provided?*provided:active(c,f,dh);if(keys.overflow||cache.overflow){out.overflow=true;out.valid=false;return out;}
 if(!cache.valid){out.valid=false;return out;}int count=0;const int old_count=c.prim_fric_count[f];const int all[3]={0,1,2};
 if(freeze)c.prim_fric_count[f]=0;
 for(int i=begin;i<keys.nv+keys.nfv+3*keys.ne;i+=stride){
  Term t=term(c,f,rest,keys,i,area,dh);if(!t.active || (body>=0 && t.owner!=body))continue;
  if(!(t.d>0.)||!finite(t.fr.lambda_lag)){out.valid=false;return out;}
  auto b=tactile::barrier(t.d,t.weight,dh);
  if(hessian){
   if(t.kind==0)exact::accumulate(out,exact::vf(cache.face,c.mesh.vertices[keys.vertices[i]],t.weight,dh),all);
   else if(t.kind==1){auto key=keys.fv[i-keys.nv];int tid=int(key/3),corner=int(key%3);auto tri=c.mesh.triangles[tid];Vec obj[3]={c.mesh.vertices[tri.v[0]],c.mesh.vertices[tri.v[1]],c.mesh.vertices[tri.v[2]]};int index[1]={corner};exact::accumulate(out,exact::fv(cache.face[corner],obj,t.weight,dh),index);}
   else{int k=i-keys.nv-keys.nfv,s=k%3,h=(s+1)%3;auto key=keys.edges[k/3];Vec edge[2]={cache.face[s],cache.face[h]},obj[2]={c.mesh.vertices[int(key>>32)],c.mesh.vertices[int(unsigned(key))]},r=sub(rest[h],rest[s]);int index[2]={s,h};exact::accumulate(out,exact::ee(edge,obj,dot(r,r),t.weight,dh,true),index);}
  }else{
   out.energy+=t.m*b.energy;
   for(int k=0;k<3;k++)for(int j=0;j<3;j++)out.force[3*k+j]+=t.fr.bary[k]*t.fr.lambda_lag*t.fr.n_lag[j];
   if(t.kind==2){int s=(i-keys.nv-keys.nfv)%3,h=(s+1)%3;for(int j=0;j<3;j++){double g=b.energy*t.dm*t.gradz[j];out.force[3*s+j]+=g;out.force[3*h+j]-=g;}}
  }
  if(mu>0. && (!lag||freeze)){
   if(c.vertex_body){
    // The old spring is in the old pad frame. Advect it with this
    // primitive's rigid body, including on faces shared by two targets.
    Vec old{};
    const double* bristle=c.body_anchor?c.body_anchor+c.body_stride*t.owner:nullptr;
    for(int k=0;k<3;k++)for(int j=0;j<3;j++){
     int v=3*tri[k]+j;
     old[j]+=t.fr.bary[k]*(X[v]+previous[v]-(bristle?bristle[v]:0.));
    }
    Vec point=map_history(c.motion+12*t.owner,old);
    for(int j=0;j<3;j++)t.fr.x_prev_obj[j]=point[j];
   }else previous_point(t.fr,X,previous,prior,anchor,tri);
   if(freeze){if(count>=PureFrictionCap){out.overflow=true;out.valid=false;return out;}if(!c.vertex_body && omega<1. && count<old_count){
    const auto old=c.prim_fric[size_t(f)*PureFrictionCap+count];double change=0.,alignment=0.;
    for(int j=0;j<3;j++){change=fmax(change,fabs(old.bary[j]-t.fr.bary[j]));alignment+=old.n_lag[j]*t.fr.n_lag[j];}
    if(change<.05 && alignment>.995)t.fr.lambda_lag=(1.-omega)*old.lambda_lag+omega*t.fr.lambda_lag;
   }c.prim_fric[size_t(f)*PureFrictionCap+count++]=t.fr;}
   else friction(out,t.fr,cache.face,mu,eps,hessian);
  }
 }
 if(freeze)c.prim_fric_count[f]=count;
 if(lag&&!freeze)for(int k=begin;k<c.prim_fric_count[f];k+=stride)friction(out,c.prim_fric[size_t(f)*PureFrictionCap+k],cache.face,mu,eps,hessian);
 return out;
}
}}}
