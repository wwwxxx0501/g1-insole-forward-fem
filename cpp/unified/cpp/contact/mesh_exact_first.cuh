#pragma once
#include "mesh_exact_eval.cuh"
namespace tactile {namespace mesh {namespace exact {
struct BaryPoint {Vec point{};double w[3]{};};
TM_HD BaryPoint bary_point(Vec p,const Vec*t){
 Vec a=t[0],b=t[1],c=t[2],ab=sub(b,a),ac=sub(c,a),ap=sub(p,a);double d1=mesh::dot(ab,ap),d2=mesh::dot(ac,ap);BaryPoint out;
 if(d1<=0&&d2<=0){out.w[0]=1;out.point=a;return out;}
 Vec bp=sub(p,b);double d3=mesh::dot(ab,bp),d4=mesh::dot(ac,bp);if(d3>=0&&d4<=d3){out.w[1]=1;out.point=b;return out;}
 double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0){double v=d1/(d1-d3);out.w[0]=1-v;out.w[1]=v;out.point=add(a,mul(ab,v));return out;}
 Vec cp=sub(p,c);double d5=mesh::dot(ab,cp),d6=mesh::dot(ac,cp);if(d6>=0&&d5<=d6){out.w[2]=1;out.point=c;return out;}
 double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0){double w=d2/(d2-d6);out.w[0]=1-w;out.w[2]=w;out.point=add(a,mul(ac,w));return out;}
 double va=d3*d6-d5*d4;if(va<=0&&d4-d3>=0&&d5-d6>=0){double w=(d4-d3)/((d4-d3)+(d5-d6));out.w[1]=1-w;out.w[2]=w;out.point=add(b,mul(sub(c,b),w));return out;}
 double inv=1/(va+vb+vc),v=vb*inv,w=vc*inv;out.w[0]=1-v-w;out.w[1]=v;out.w[2]=w;out.point=add(a,add(mul(ab,v),mul(ac,w)));return out;
}
struct FirstResult {double force[9]{},energy=0.;bool valid=true,overflow=false;};
TM_HD FirstResult first_evaluate(MeshView m,const Vec*skin,const Vec*rest,double skin_area,const int*vv,const int*ev,const int*ids,int count,const double*ta,const double*va,const double*ea,double alpha,double dh){
 FirstResult out;auto keys=active_keys(m,skin,ids,count,dh);if(keys.overflow){out.valid=false;out.overflow=true;return out;}
 for(int k=0;k<keys.nv;k++){
  int v=keys.vertices[k];auto q=bary_point(m.vertices[v],skin);Vec delta=sub(m.vertices[v],q.point);double d=length(delta);auto b=tactile::barrier(d,alpha*fmin(skin_area,va[v]),dh);
  if(!finite(b.energy)){out.valid=false;return out;}out.energy+=b.energy;
  for(int c=0;c<3;c++)for(int j=0;j<3;j++)out.force[3*c+j]-=q.w[c]*b.pressure*delta[j]/d;
 }
 for(int k=0;k<keys.nfv;k++){
  int tid=int(keys.fvkeys[k]/3),corner=int(keys.fvkeys[k]%3);auto tri=m.triangles[tid];Vec object[3]={m.vertices[tri.v[0]],m.vertices[tri.v[1]],m.vertices[tri.v[2]]};auto q=bary_point(skin[corner],object);Vec delta=sub(skin[corner],q.point);double d=length(delta);auto b=tactile::barrier(d,alpha*fmin(skin_area,ta[tid])/vv[corner],dh);
  if(!finite(b.energy)){out.valid=false;return out;}out.energy+=b.energy;for(int j=0;j<3;j++)out.force[3*corner+j]+=b.pressure*delta[j]/d;
 }
 for(int k=0;k<keys.ne;k++){
  auto key=keys.edges[k];Vec obj[2]={m.vertices[int(key>>32)],m.vertices[int(unsigned(key))]},v=sub(obj[1],obj[0]);double cc=mesh::dot(v,v),area=INFINITY;
  for(int i=0;i<count;i++){int tid=ids[i];auto tri=m.triangles[tid];for(int j=0;j<3;j++)if(edge_key(tri.v[j],tri.v[(j+1)%3])==key)area=fmin(area,ea[m.edge_key[3*tid+j]]);}
  for(int s=0;s<3;s++){
   int t=(s+1)%3;Vec u=sub(skin[t],skin[s]),w=sub(skin[s],obj[0]);double aa=mesh::dot(u,u),bb=mesh::dot(u,v),dd=mesh::dot(u,w),ee=mesh::dot(v,w),det=aa*cc-bb*bb;
   double a=det>1.e-24*aa*cc?fmin(1.,fmax(0.,(bb*ee-cc*dd)/det)):0.,b=(bb*a+ee)/cc;
   if(b<0){b=0;a=fmin(1.,fmax(0.,-dd/aa));}else if(b>1){b=1;a=fmin(1.,fmax(0.,(bb-dd)/aa));}
   Vec delta=sub(add(skin[s],mul(u,a)),add(obj[0],mul(v,b)));double d=length(delta);if(d>=dh)continue;
   Vec rest_u=sub(rest[t],rest[s]),cp=cross(u,v);double eps=.001*mesh::dot(rest_u,rest_u)*cc,z=mesh::dot(cp,cp)/eps,m=z<1?z*(2-z):1.,dm=z<1?2*(1-z):0.;auto barrier=tactile::barrier(d,alpha*fmin(skin_area,area)/ev[s],dh);
   if(!finite(barrier.energy)){out.valid=false;return out;}out.energy+=m*barrier.energy;
   for(int j=0;j<3;j++){double g=2*(cc*u[j]-bb*v[j])/eps*dm*barrier.energy,n=m*barrier.pressure*delta[j]/d;out.force[3*s+j]+=(1-a)*n+g;out.force[3*t+j]+=a*n-g;}
  }
 }
 return out;
}
}}}
