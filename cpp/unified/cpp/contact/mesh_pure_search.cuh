#pragma once
#include "mesh_pure_ipc.cuh"
#include "mesh_search32.cuh"
namespace tactile { namespace mesh { namespace pure {
struct SearchH {float h[81]{};bool valid=true;};
template<int N> TM_HD void projected32(SearchH& out,search32::D2<N> v,const int*ids){
 for(int k=0;k<N*N;k++)if(!isfinite(v.h[k])){out.valid=false;return;}
 search32::psd<N>(v.h);
 for(int i=0;i<N;i++)for(int j=0;j<N;j++)out.h[9*(3*ids[i/3]+i%3)+3*ids[j/3]+j%3]+=v.h[N*i+j];
}
TM_HD void friction32(SearchH&out,const FrozenFrictionPrim&fr,const Vec*skin,double mu,double eps){
 if(!(fr.lambda_lag>0.)||!(mu>0.))return;
 Vec delta{};for(int j=0;j<3;j++){delta[j]=-fr.x_prev_obj[j];for(int k=0;k<3;k++)delta[j]+=fr.bary[k]*skin[k][j];}
 float n[3],s[3],ns=0;for(int j=0;j<3;j++){n[j]=float(fr.n_lag[j]);s[j]=float(delta[j]);ns+=n[j]*s[j];}
 float q=0;for(int j=0;j<3;j++){s[j]-=n[j]*ns;q+=s[j]*s[j];}float l=sqrtf(q),e=float(eps);
 float phi=l<e?2/e-l/(e*e):1/l,psi=l<e?(l>0?1/(e*e*l):0):1/(l*l*l),scale=float(mu*fr.lambda_lag);
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int i=0;i<3;i++)for(int j=0;j<3;j++)
  out.h[9*(3*a+i)+3*b+j]+=float(fr.bary[a]*fr.bary[b])*scale*(phi*(float(i==j)-n[i]*n[j])-psi*s[i]*s[j]);
}
template<bool CurvedVF> TM_HD SearchH search_hessian(DeviceContext&c,int f,const Vec*rest,const Keys&keys,double area,double dh,double mu,double eps,bool lag,int begin,int stride){
 SearchH out;auto skin=c.faces[f].face;
 for(int i=begin;i<keys.nv+keys.nfv+3*keys.ne;i+=stride){
  Term t=term(c,f,rest,keys,i,area,dh);if(!t.active)continue;
  auto b=tactile::barrier(t.d,t.weight,dh);
  if(!(t.d>0.)||!finite(b.kn)){out.valid=false;return out;}
  bool special=false;SearchH curvature;
  if(t.kind==2 && t.m<1.){
   int k=i-keys.nv-keys.nfv,s=k%3,h=(s+1)%3;auto key=keys.edges[k/3];
   Vec origin=skin[s],edge[2]={sub(skin[s],origin),sub(skin[h],origin)};
   Vec obj[2]={sub(c.mesh.vertices[int(key>>32)],origin),sub(c.mesh.vertices[int(unsigned(key))],origin)},r=sub(rest[h],rest[s]);int ids[2]={s,h};
   projected32(curvature,search32::ee(edge,obj,float(dot(r,r)),float(t.weight),float(dh),true),ids);special=curvature.valid;
  }
  if constexpr(CurvedVF){
   if(t.kind==0){Vec origin=skin[0],ss[3]={sub(skin[0],origin),sub(skin[1],origin),sub(skin[2],origin)};int ids[3]={0,1,2};
    projected32(curvature,search32::vf(ss,sub(c.mesh.vertices[keys.vertices[i]],origin),float(t.weight),float(dh)),ids);special=curvature.valid;
   }
  }
  if(special){for(int k=0;k<81;k++)out.h[k]+=curvature.h[k];}
  else{
   // FV exact PSD; VF/non-mollifiedEE normal Gauss-Newton principal part.
   float g[9];for(int a=0;a<3;a++)for(int j=0;j<3;j++)g[3*a+j]=float(t.fr.bary[a]*t.fr.n_lag[j]);
   float kn=float(b.kn*t.m);for(int k=0;k<9;k++)for(int l=0;l<9;l++)out.h[9*k+l]+=kn*g[k]*g[l];
  }
 }
 if(lag)for(int k=begin;k<c.prim_fric_count[f];k+=stride)friction32(out,c.prim_fric[size_t(f)*PureFrictionCap+k],skin,mu,eps);
 return out;
}
}}}
