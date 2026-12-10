#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <limits>
#include "tactile_sim/units.cuh"
#include "unified/cpp/contact/primitives.cuh"
#include "unified/cpp/contact/box_closest.cuh"
#include "unified/cpp/contact/feature_family.cuh"
#include "contact/triangle_certificate.cu"
#include "contact/ccd.cu"
#include "core/energy_only.cu"
#include "core/witness.cu"
class Arena {
 std::vector<void*> buffers;
public:
 ~Arena(){for(auto p:buffers)cudaFree(p);}
 template<class T>T* data(std::initializer_list<T> values){T* p=nullptr;if(cudaMallocManaged(&p,sizeof(T)*values.size())!=cudaSuccess)throw std::runtime_error("allocation");buffers.push_back(p);std::copy(values.begin(),values.end(),p);return p;}
};
void wait(){auto rc=cudaDeviceSynchronize();if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}
// In the archived 50 g pre-pull regression a single closest point can jump
// between two distant edges. Their separate, positive-weight work terms must
// stay continuous even when the argmin changes.
static void box_edge_switch(){
 using namespace tactile;
 const Shape s{Box,0,0,.5,{{6,2.5,10}}};
 const V initial[3]={{{.526380110584552,2.391559029490418,10.5441264219675}},
                     {{.516441833748957,2.532074797338106,9.2683747966313}},
                     {{-.519371215461282,2.531907445256862,9.269894196689245}}};
 const double length2[3]={1.5625,1.,2.5625};
 auto compute=[&](double step,V* force){
  V p[3]={initial[0],initial[1],initial[2]};p[1][1]+=step;
  double closest=INFINITY;
  for(int id=0;id<box_supports;id++){
   V b=material_support(s,p,id),point{};
   for(int k=0;k<3;k++)point=plus(point,scale(p[k],b[k]));
   auto g=material_gap(s,point,id);closest=fmin(closest,g.d);
   auto B=barrier(g.d,1./192.);double weight=1.;
   if(id<box_edges){
    int i=id/12,j=(i+1)%3,axis=(id%12)/4;
    V e=minus(p[j],p[i]);double derivative=0.;weight=edge_mollifier(e,axis,length2[i],derivative);
    e[axis]=0.;V correction=scale(e,2.*B.energy*derivative);
    force[i]=plus(force[i],correction);force[j]=minus(force[j],correction);
   }
   for(int k=0;k<3;k++)force[k]=plus(force[k],scale(g.n,weight*B.pressure*b[k]));
  }
  if(!(closest>0.)||fabs(closest-.0035177543)>1.e-8)throw std::runtime_error("box ridge gap");
 };
 V left[3]{},right[3]{};compute(-1.e-9,left);compute(1.e-9,right);
 for(int k=0;k<3;k++)if(!(norm(minus(left[k],right[k]))<1.e-6))
  throw std::runtime_error("box ridge force jump");
}
int main()try{
 box_edge_switch();
 Arena a;auto ids=a.data<int>({0,1,2});auto x=a.data<double>({0,0,0,0,0,0,0,0,0});auto q=a.data<double>({0,0,0,0,0,0,0,0,0});auto center=a.data<double>({0,0,0});auto gap=a.data<double>({0});auto rad=a.data<double>({.005});auto u=UnitConstants::SI();
 auto check=[&](std::initializer_list<double> xyz,double exact){std::copy(xyz.begin(),xyz.end(),x);triangle_check<<<1,32>>>(1,ids,x,q,center,gap,rad,u,1);wait();if(!std::isfinite(*gap)||fabs(*gap-exact)>1e-12)throw std::runtime_error("geometry");};
 check({0,0,.008,0,0,.008,0,0,.008},.003);
 check({-.01,0,.003,0,0,.003,.01,0,.003},-.002);
 check({-.01,-.01,.003,.01,-.01,.003,0,.01,.003},-.002);
 check({.004,0,.003,.01,0,.003,.004,.01,.003},0.);
 check({-.01,.004,.003,.01,.004,.003,0,.01,.003},0.);
 x[3]=NAN;triangle_check<<<1,32>>>(1,ids,x,q,center,gap,rad,u,1);wait();if(!isnan(*gap))throw std::runtime_error("NaN certificate");
 auto b=a.data<double>({1,0,0});auto dir=a.data<double>({0,0,-.004,0,0,0,0,0,0});x[0]=x[1]=0;x[2]=.008;
 ccd<<<1,128>>>(1,ids,x,b,q,dir,center,gap,rad,u,1);wait();if(fabs(*gap-.75)>1e-12)throw std::runtime_error("CCD root");
 auto en=a.data<double>({123.456});auto sentinel=*en;*gap=sentinel;
 ccd<<<1,128>>>(1,ids,x,b,q,dir,center,gap,rad,u,0);triangle_check<<<1,32>>>(1,ids,x,q,center,gap,rad,u,0);
 energy_patch<<<1,128>>>(1,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,en,gap,0);
 witness_el<<<1,128>>>(1,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,en,en,gap,0);
 wait();if(memcmp(en,&sentinel,8)||memcmp(gap,&sentinel,8))throw std::runtime_error("disabled buffers changed");
 // Inject J=-1 and J=NaN into all six tets of a patch.
 auto nodes=a.data<int>({0,1,2,3,4,5,6,7});int* loc;double *grad,*disp,*vol,*jac;cudaMallocManaged(&loc,24*4);cudaMallocManaged(&grad,72*8);cudaMallocManaged(&disp,24*8);cudaMallocManaged(&vol,6*8);cudaMallocManaged(&jac,6*8);
 for(int i=0;i<24;i++){loc[i]=i%4;disp[i]=0;}for(int i=0;i<72;i++)grad[i]=(i%12==0);for(int i=0;i<6;i++)vol[i]=1;
 for(double bad:{-2.,std::numeric_limits<double>::quiet_NaN()}){disp[0]=bad;witness_el<<<1,128>>>(1,nodes,loc,grad,vol,vol,vol,disp,nullptr,en,jac,1);wait();if(std::isfinite(*en)||jac[0]>0)throw std::runtime_error("invalid J accepted");}
 for(void* p:{(void*)loc,(void*)grad,(void*)disp,(void*)vol,(void*)jac})cudaFree(p);
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
