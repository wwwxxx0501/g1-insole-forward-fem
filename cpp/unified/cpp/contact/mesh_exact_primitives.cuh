#pragma once
// Exact branchwise differentiation of fixed-weight IPC primitive energies.
// No distance floor, finite-difference derivatives, or mutable quadrature.
#include "primitives.cuh"
namespace tactile { namespace mesh { namespace exact {
constexpr int MaxPerFace=64;
template<int N> struct D2 {
 double v=0,g[N]{},h[N*N]{};
 TM_HD D2()=default;
 TM_HD D2(double x):v(x){}
 TM_HD static D2 variable(double x,int k){D2 a(x);a.g[k]=1;return a;}
};
template<int N> TM_HD D2<N> operator+(const D2<N>&a,const D2<N>&b){D2<N> c(a.v+b.v);for(int i=0;i<N;i++)c.g[i]=a.g[i]+b.g[i];for(int i=0;i<N*N;i++)c.h[i]=a.h[i]+b.h[i];return c;}
template<int N> TM_HD D2<N> operator-(const D2<N>&a,const D2<N>&b){D2<N> c(a.v-b.v);for(int i=0;i<N;i++)c.g[i]=a.g[i]-b.g[i];for(int i=0;i<N*N;i++)c.h[i]=a.h[i]-b.h[i];return c;}
template<int N> TM_HD D2<N> operator*(const D2<N>&a,const D2<N>&b){D2<N> c(a.v*b.v);for(int i=0;i<N;i++)c.g[i]=a.g[i]*b.v+a.v*b.g[i];for(int i=0;i<N;i++)for(int j=0;j<N;j++)c.h[N*i+j]=a.h[N*i+j]*b.v+a.v*b.h[N*i+j]+a.g[i]*b.g[j]+b.g[i]*a.g[j];return c;}
template<int N> TM_HD D2<N> chain(const D2<N>&a,double v,double first,double second){D2<N> c(v);for(int i=0;i<N;i++)c.g[i]=first*a.g[i];for(int i=0;i<N;i++)for(int j=0;j<N;j++)c.h[N*i+j]=first*a.h[N*i+j]+second*a.g[i]*a.g[j];return c;}
template<int N> TM_HD D2<N> operator/(const D2<N>&a,const D2<N>&b){return a*chain(b,1/b.v,-1/(b.v*b.v),2/(b.v*b.v*b.v));}
template<int N> TM_HD D2<N> root(const D2<N>&a){double s=sqrt(a.v);return chain(a,s,.5/s,-.25/(s*s*s));}
template<int N> struct V3{D2<N> x[3];TM_HD D2<N>&operator[](int i){return x[i];}TM_HD const D2<N>&operator[](int i)const{return x[i];}};
template<int N> TM_HD V3<N> constant(Vec p){V3<N>a;for(int i=0;i<3;i++)a[i]=D2<N>(p[i]);return a;}
template<int N> TM_HD V3<N> variable(Vec p,int offset){V3<N>a;for(int i=0;i<3;i++)a[i]=D2<N>::variable(p[i],offset+i);return a;}
template<int N> TM_HD V3<N> operator+(const V3<N>&a,const V3<N>&b){V3<N>c;for(int i=0;i<3;i++)c[i]=a[i]+b[i];return c;}
template<int N> TM_HD V3<N> operator-(const V3<N>&a,const V3<N>&b){V3<N>c;for(int i=0;i<3;i++)c[i]=a[i]-b[i];return c;}
template<int N> TM_HD V3<N> operator*(const V3<N>&a,const D2<N>&b){V3<N>c;for(int i=0;i<3;i++)c[i]=a[i]*b;return c;}
template<int N> TM_HD D2<N> dot(const V3<N>&a,const V3<N>&b){D2<N>s;for(int i=0;i<3;i++)s=s+a[i]*b[i];return s;}
template<int N> TM_HD V3<N> cross(const V3<N>&a,const V3<N>&b){V3<N>c;for(int i=0;i<3;i++)c[i]=a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3];return c;}
template<int N> TM_HD D2<N> clamp01(const D2<N>&a){return a.v<=0?D2<N>(0):a.v>=1?D2<N>(1):a;}
// Ericson closest-point regions. Derivatives include movement of the closest
// point and all barycentrics inside the selected geometric feature branch.
template<int N> TM_HD V3<N> triangle(const V3<N>&p,const V3<N>&a,const V3<N>&b,const V3<N>&c){
 auto ab=b-a,ac=c-a,ap=p-a;auto d1=dot(ab,ap),d2=dot(ac,ap);
 if(d1.v<=0&&d2.v<=0)return a;
 auto bp=p-b;auto d3=dot(ab,bp),d4=dot(ac,bp);
 if(d3.v>=0&&d4.v<=d3.v)return b;
 auto vc=d1*d4-d3*d2;
 if(vc.v<=0&&d1.v>=0&&d3.v<=0)return a+ab*(d1/(d1-d3));
 auto cp=p-c;auto d5=dot(ab,cp),d6=dot(ac,cp);
 if(d6.v>=0&&d5.v<=d6.v)return c;
 auto vb=d5*d2-d1*d6;
 if(vb.v<=0&&d2.v>=0&&d6.v<=0)return a+ac*(d2/(d2-d6));
 auto va=d3*d6-d5*d4;
 if(va.v<=0&&(d4-d3).v>=0&&(d5-d6).v>=0)return b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6)));
 auto inv=D2<N>(1)/(va+vb+vc);return a+ab*(vb*inv)+ac*(vc*inv);
}
template<int N> TM_HD D2<N> barrier_energy(const D2<N>&d,double weight,double dh){
 if(d.v>=dh)return D2<N>(0);
 auto b=tactile::barrier(d.v,weight,dh);return chain(d,b.energy,-b.pressure,b.kn);
}
TM_HD D2<9> vf(const Vec* skin,Vec y,double weight,double dh){
 auto p=constant<9>(y),a=variable<9>(skin[0],0),b=variable<9>(skin[1],3),c=variable<9>(skin[2],6);auto delta=p-triangle(p,a,b,c);return barrier_energy(root(dot(delta,delta)),weight,dh);
}
TM_HD D2<3> fv(Vec x,const Vec* object,double weight,double dh){
 auto p=variable<3>(x,0);auto delta=p-triangle(p,constant<3>(object[0]),constant<3>(object[1]),constant<3>(object[2]));return barrier_energy(root(dot(delta,delta)),weight,dh);
}
TM_HD D2<6> ee(const Vec* skin,const Vec* object,double rest_squared,double weight,double dh,bool cubic=false){
 auto a=variable<6>(skin[0],0),b=variable<6>(skin[1],3),p=constant<6>(object[0]),q=constant<6>(object[1]);
 auto u=b-a,v=q-p,w=a-p;auto aa=dot(u,u),bb=dot(u,v),cc=dot(v,v),dd=dot(u,w),ev=dot(v,w),det=aa*cc-bb*bb;
 D2<6>s; if(det.v>1.e-24*aa.v*cc.v)s=clamp01((bb*ev-cc*dd)/det);
 auto t=(bb*s+ev)/cc;
 if(t.v<0){t=D2<6>(0);s=clamp01((D2<6>(0)-dd)/aa);}else if(t.v>1){t=D2<6>(1);s=clamp01((bb-dd)/aa);}
 auto delta=(a+u*s)-(p+v*t);auto d=root(dot(delta,delta));
 auto cp=cross(u,v);auto z=dot(cp,cp)/D2<6>(.001*rest_squared*cc.v);
 // Legacy/off route retains its C1 polynomial; pure mode selects the C2 cubic.
 // Its complete first/second branch derivatives enter the product below.
 auto m=z.v<1?(cubic?z*(D2<6>(3)-D2<6>(3)*z+z*z):z*(D2<6>(2)-z)):D2<6>(1);
 return m*barrier_energy(d,weight,dh);
}
// Deterministic sorted unique insertion. Overflow is a caller-visible failure.
template<class Key> TM_HD bool insert(Key* keys,int&count,Key key){int i=0;while(i<count&&keys[i]<key)++i;if(i<count&&keys[i]==key)return true;if(count>=MaxPerFace)return false;for(int j=count;j>i;--j)keys[j]=keys[j-1];keys[i]=key;++count;return true;}
TM_HD unsigned long long edge_key(int a,int b){return (static_cast<unsigned long long>(a<b?a:b)<<32)|static_cast<unsigned>(a<b?b:a);}
// Double precision eigenspace clipping, used only for the search tangent.
template<int N> TM_HD void psd(double* A){
 double V[N*N]{};for(int i=0;i<N;i++)V[N*i+i]=1;
 for(int sweep=0;sweep<20;sweep++)for(int p=0;p<N;p++)for(int q=p+1;q<N;q++){
  double apq=A[N*p+q];if(fabs(apq)<=1.e-15*(1+fabs(A[N*p+p])+fabs(A[N*q+q])))continue;
  double tau=(A[N*q+q]-A[N*p+p])/(2*apq),t=(tau>=0?1.:-1.)/(fabs(tau)+sqrt(1+tau*tau));double c=1/sqrt(1+t*t),s=t*c;
  double app=A[N*p+p],aqq=A[N*q+q];A[N*p+p]=app-t*apq;A[N*q+q]=aqq+t*apq;A[N*p+q]=A[N*q+p]=0;
  for(int k=0;k<N;k++){if(k!=p&&k!=q){double x=A[N*k+p],y=A[N*k+q];A[N*k+p]=A[N*p+k]=c*x-s*y;A[N*k+q]=A[N*q+k]=s*x+c*y;}double x=V[N*k+p],y=V[N*k+q];V[N*k+p]=c*x-s*y;V[N*k+q]=s*x+c*y;}
 }
 double eig[N];for(int i=0;i<N;i++)eig[i]=fmax(0.,A[N*i+i]);for(int i=0;i<N;i++)for(int j=i;j<N;j++){double value=0;for(int k=0;k<N;k++)value+=eig[k]*V[N*i+k]*V[N*j+k];A[N*i+j]=A[N*j+i]=value;}
}
} } }
