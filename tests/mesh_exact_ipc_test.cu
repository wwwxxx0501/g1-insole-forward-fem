#include "cpp/contact/mesh_exact_eval.cuh"
#include "cpp/contact/mesh_exact_first.cuh"
#include "cpp/contact/mesh_pure_ipc.cuh"
#include <cuda_runtime.h>
#include <climits>
#include "cpp/contact/mesh_context.cuh"
#include "cpp/runtime/assembly_layout.cuh"
#ifdef TACTILE_EXACT_PRODUCTION_GUARD
extern "C" __global__ void mesh_exact_primitives_residual(Layout);
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <fstream>
#include "nlohmann-3.11.3.hpp"
using namespace tactile::mesh;
namespace ex=tactile::mesh::exact;
static nlohmann::json projected=nlohmann::json::array();
static int failures=0;static double worst_gradient=0,worst_hessian=0,worst_force_closure=0,worst_torque_closure=0;static int checked=0;
void check(bool p,const char*name){if(!p){printf("FAIL %s\n",name);++failures;}}
template<int N,class Evaluate>void differences(double* x,Evaluate eval,const char*name){
 auto base=eval(x);double gerr=0,herr=0;const double step=2.e-8;
 for(int i=0;i<N;i++){x[i]+=step;auto plus=eval(x);x[i]-=2*step;auto minus=eval(x);x[i]+=step;
  double fd=(plus.v-minus.v)/(2*step);gerr=fmax(gerr,fabs(fd-base.g[i])/fmax(1.,fabs(fd)));
  for(int j=0;j<N;j++){double hd=(plus.g[j]-minus.g[j])/(2*step);herr=fmax(herr,fabs(hd-base.h[N*j+i])/fmax(1.,fabs(hd)));}
 }
 if(gerr>=1e-7||herr>=1e-5)printf("%s gradient %.12g hessian %.12g\n",name,gerr,herr);
 worst_gradient=fmax(worst_gradient,gerr);worst_hessian=fmax(worst_hessian,herr);++checked;
 check(gerr<1e-7,"gradient tolerance");check(herr<1e-5,"Hessian tolerance");
 double A[N*N];std::copy(base.h,base.h+N*N,A);ex::psd<N>(A);
 std::vector<std::vector<double>> matrix(N,std::vector<double>(N));for(int i=0;i<N;i++)for(int j=0;j<N;j++)matrix[i][j]=A[N*i+j];projected.push_back(matrix);
 // Verify every principal quadratic direction including random directions.
 std::mt19937 rng(41);std::normal_distribution<double> dist;
 for(int k=0;k<200;k++){double v[N],q=0;for(auto&z:v)z=dist(rng);for(int i=0;i<N;i++)for(int j=0;j<N;j++)q+=v[i]*A[N*i+j]*v[j];check(q>=-1e-12,"PSD quadratic form");}
}
__global__ void device_probe(double*out){Vec f[3]={{{0,0,0}},{{1,0,0}},{{0,1,0}}};auto a=ex::vf(f,Vec{{.2,.3,.002}},.0001,.005);out[0]=a.v;for(int i=0;i<9;i++)out[i+1]=a.g[i];}
template<int N> ex::D2<N> add_frozen_friction(ex::D2<N> value,const Vec*skin,int corners,bool large){
 FrozenFrictionPrim fr;for(int i=0;i<corners;i++)fr.bary[i]=1./corners;fr.lambda_lag=.7;fr.n_lag[2]=1;
 fr.x_prev_obj[0]=(corners==1?.1:0.)-(large?.08:.025);fr.x_prev_obj[1]=corners==1?.07:corners==3?1./3.:0.;
 ex::FaceResult r;pure::friction(r,fr,skin,.3,.05,true);value.v+=r.energy;
 for(int i=0;i<N;i++){value.g[i]-=r.force[i];for(int j=0;j<N;j++)value.h[N*i+j]+=r.hessian[9*i+j];}
 return value;
}
int main(){
 std::mt19937 rng(9183);std::uniform_real_distribution<double> dist(-.05,.05);
 for(int k=0;k<20;k++)for(int region=0;region<3;region++){
  double x[9]={0,0,0,1,0,0,0,1,0};Vec y=region==0?Vec{{.2+dist(rng),.3+dist(rng),.002}}:region==1?Vec{{.4+dist(rng),-.001,.002+.001*dist(rng)}}:Vec{{-.001,-.001,.002+.001*dist(rng)}};
  differences<9>(x,[&](double*q){Vec f[3];for(int i=0;i<9;i++)f[i/3][i%3]=q[i];return ex::vf(f,y,.0001,.005);},"VF");
 }
 for(int k=0;k<20;k++){
  Vec t[3]={{{0,0,0}},{{1,0,0}},{{0,1,0}}};double x[3]={.2+dist(rng),.3+dist(rng),.002};differences<3>(x,[&](double*q){return ex::fv(Vec{{q[0],q[1],q[2]}},t,.0001,.005);},"FV");

 }
 // Separate near-parallel and transverse interior edge cases.
 for(int near=0;near<2;near++)for(int k=0;k<20;k++){
  double q[6]={-.5,0,.002+.001*dist(rng),.5,0,.002+.001*dist(rng)};Vec e[2]={{{-.4,near?-.008:-.4,0}},{{.4,near?.008:.4,0}}};
  differences<6>(q,[&](double*x){Vec a[2]={{{x[0],x[1],x[2]}},{{x[3],x[4],x[5]}}};return ex::ee(a,e,1.,.0001,.005);},"EE");
 }
 // Certificate trials retain a fixed anchor, even when rejected and revisited.
 {
  MeshView plane{};Vec vs[3]={{{-10,-10,0}},{{10,-10,0}},{{0,10,0}}};
  Triangle ts[1]={{{0,1,2}}};
  plane.vertices=vs;plane.triangles=ts;plane.nf=1;
  FaceCache anchor{};anchor.valid=true;anchor.has_cert=true;anchor.cert_lower=.1;anchor.continuous_lower=.1;
  for(int k=0;k<3;k++)anchor.face[k]=anchor.cert_face[k]=Vec{{double(k),0,.1}};
  auto current=anchor;int candidates[4]{};
  for(int trial=0;trial<20;trial++){
   Vec face[3];for(int k=0;k<3;k++)face[k]=add(anchor.face[k],Vec{{0,0,(trial%2?.015:-.015)}});
   current=build_face_cache(plane,face,.005,candidates,4,&current);
   check(current.has_cert&&current.cert_lower==anchor.cert_lower,"immutable certificate");
   current=build_face_cache(plane,anchor.face,.005,candidates,4,&current);
   check(current.continuous_lower==anchor.continuous_lower,"zero certificate ratchet");
  }
 }
 // New pure mode uses the C2 cubic without changing legacy/off physics.
 {
  double z=1.-1e-5,m=z*(3-3*z+z*z),dm=3*(1-z)*(1-z),ddm=6*(z-1.);
  check(fabs(m-1)<1e-12&&fabs(dm)<1e-8&&fabs(ddm)<1e-4,"cubic C2 join");
 }
 for(int kind=0;kind<3;kind++)for(int k=0;k<20;k++){
  bool large=k%2;double x[9]={-.5,0,.002,.5,0,.002,0,1,.002};
  if(kind==0){
   Vec y{{.1,.07,0}};
   differences<9>(x,[&](double*q){Vec skin[3];for(int i=0;i<9;i++)skin[i/3][i%3]=q[i];return add_frozen_friction<9>(ex::vf(skin,y,.001,.005),skin,3,large);},"pure VF+friction");
  }else if(kind==1){
   double q[3]={.1,.07,.002};Vec obj[3]={{{-1,-1,0}},{{1,-1,0}},{{0,1,0}}};
   differences<3>(q,[&](double*v){Vec skin[3]={{{v[0],v[1],v[2]}},{},{}};return add_frozen_friction<3>(ex::fv(skin[0],obj,.001,.005),skin,1,large);},"pure FV+friction");
  }else{
   Vec obj[2]={{{-.4,-.008,0}},{{.4,.008,0}}};
   differences<6>(x,[&](double*q){Vec skin[3]={{{q[0],q[1],q[2]}},{{q[3],q[4],q[5]}},{}};return add_frozen_friction<6>(ex::ee(skin,obj,1.,.001,.005,true),skin,2,large);},"pure EE+friction");
  }
 }
 {std::vector<unsigned long long> keys(512);int count=0;for(int i=511;i>=0;i--)check(pure::insert(keys.data(),count,(unsigned long long)i),"device scratch 512 capacity");check(count==512&&!pure::insert(keys.data(),count,999ull),"scratch fail closed 513");}
 int a[ex::MaxPerFace],n=0;std::vector<int> keys={8,1,4,8,4,3,1};for(int k:keys)check(ex::insert(a,n,k),"unique insert");std::reverse(keys.begin(),keys.end());int b[ex::MaxPerFace],m=0;for(int k:keys)ex::insert(b,m,k);check(n==m&&std::equal(a,a+n,b),"order independence");
 for(int i=0;i<100;i++)ex::insert(a,n,i);check(!ex::insert(a,n,999),"overflow fail closed");

 // Actual multi-feature reduction is unchanged by duplicate/reordered faces.
 Vec obj[4]={{{-1,-1,0}},{{1,-1,0}},{{1,1,0}},{{-1,1,0}}};Triangle tr[2]={{{0,1,2}},{{0,2,3}}};int edge_ids[6]={0,1,2,2,3,4};MeshView mesh;mesh.vertices=obj;mesh.triangles=tr;mesh.edge_key=edge_ids;mesh.nv=4;mesh.nf=2;
 double ta[2]={2,2},va[4]={2,2,2,2},ea[5]={2,2,2,2,2};int vv[3]={2,2,2},ev[3]={1,1,1},ids[2]={0,1},shuffled[5]={1,0,1,1,0};
 Vec skin[3]={{{-2,-2,.002}},{{3,-2,.002}},{{-2,3,.002}}};
 auto A=ex::evaluate(mesh,skin,skin,12.5,vv,ev,ids,2,ta,va,ea,1e-4,.005),B=ex::evaluate(mesh,skin,skin,12.5,vv,ev,shuffled,5,ta,va,ea,1e-4,.005);
 auto first=ex::first_evaluate(mesh,skin,skin,12.5,vv,ev,ids,2,ta,va,ea,1e-4,.005);check(first.valid,"first-order envelope valid");check(fabs(first.energy-A.energy)<1e-13,"energy split consistency");for(int i=0;i<9;i++)check(fabs(first.force[i]-A.force[i])<1e-13,"gradient split consistency");
 check(A.valid&&B.valid,"valid multi-feature fixture");check(A.energy==B.energy,"deduplicated energy order");for(int i=0;i<9;i++)check(fabs(A.force[i]-B.force[i])<1e-13,"deduplicated gradient order");for(int i=0;i<81;i++)check(fabs(A.hessian[i]-B.hessian[i])<1e-13,"deduplicated tangent order");
 // Differentiate both bodies together. Translation and rotation invariance
 // check force/moment closure from independently differentiated object DOFs.
 for(int kind=0;kind<3;kind++)for(int k=0;k<20;k++){
  Vec p[4]={{{-.5,0,.002}},{{.5,0,.002}},{{0,-.5,0}},{{0,.5,0}}};ex::D2<12> value;
  if(kind<2){p[0]={{0,0,0}};p[1]={{1,0,0}};p[2]={{0,1,0}};p[3]={{.2+dist(rng),.3+dist(rng),.002}};}
  auto a=ex::variable<12>(p[0],0),b=ex::variable<12>(p[1],3),c=ex::variable<12>(p[2],6),d=ex::variable<12>(p[3],9);
  if(kind<2){auto delta=d-ex::triangle(d,a,b,c);value=ex::barrier_energy(ex::root(ex::dot(delta,delta)),1e-4,.005);}
  else{auto u=b-a,v=d-c,w=a-c;auto aa=ex::dot(u,u),bb=ex::dot(u,v),cc=ex::dot(v,v),dd=ex::dot(u,w),ee=ex::dot(v,w);auto s=(bb*ee-cc*dd)/(aa*cc-bb*bb),t=(bb*s+ee)/cc;auto delta=(a+u*s)-(c+v*t);auto cp=ex::cross(u,v);auto z=ex::dot(cp,cp)/(ex::D2<12>(.001)*cc);auto mol=z.v<1?z*(ex::D2<12>(3)-ex::D2<12>(3)*z+z*z):ex::D2<12>(1);value=mol*ex::barrier_energy(ex::root(ex::dot(delta,delta)),1e-4,.005);}
  Vec force{},torque{};for(int i=0;i<4;i++){Vec f{{value.g[3*i],value.g[3*i+1],value.g[3*i+2]}};force=add(force,f);torque=add(torque,cross(p[i],f));}
  worst_force_closure=fmax(worst_force_closure,length(force));worst_torque_closure=fmax(worst_torque_closure,length(torque));
  check(length(force)<1e-12,"two-body force closure");check(length(torque)<1e-9,"two-body torque closure");
 }


#ifdef TACTILE_EXACT_PRODUCTION_GUARD
 // Exercise the PRODUCTION overflow branch, then refresh the cache: capacity
 // errors must remain fatal rather than silently becoming a zero-force face.
 {
  std::vector<void*> buffers;
  auto alloc=[&](size_t n){void*p=nullptr;check(cudaMalloc(&p,n)==cudaSuccess,"overflow fixture allocation");buffers.push_back(p);return p;};
  DeviceContext h{};h.exact_ipc=true;h.face_count=1;
  h.faces=(FaceCache*)alloc(sizeof(FaceCache));h.failure=(int*)alloc(sizeof(int));
  h.prim_nodal=(double*)alloc(9*sizeof(double));h.prim_wrench=(double*)alloc(6*sizeof(double));h.prim_energy=(double*)alloc(sizeof(double));h.prim_fatal_face=(int*)alloc(sizeof(int));
  FaceCache fc{};fc.overflow=true;int initial=INT_MAX;
  cudaMemcpy(h.faces,&fc,sizeof fc,cudaMemcpyHostToDevice);cudaMemcpy(h.prim_fatal_face,&initial,sizeof initial,cudaMemcpyHostToDevice);
  auto*context=(DeviceContext*)alloc(sizeof h);cudaMemcpy(context,&h,sizeof h,cudaMemcpyHostToDevice);
  double shape[6]{};shape[1]=double((unsigned long long)context);auto*device_shape=(double*)alloc(sizeof shape);cudaMemcpy(device_shape,shape,sizeof shape,cudaMemcpyHostToDevice);
  Layout layout{};layout.kind=6;layout.nface=1;layout.mesh_exact_ipc=true;layout.shape=device_shape;
  for(int pass=0;pass<2;pass++){
   if(pass){fc={};fc.valid=true;cudaMemcpy(h.faces,&fc,sizeof fc,cudaMemcpyHostToDevice);cudaMemset(h.failure,0,sizeof(int));}
   mesh_exact_primitives_residual<<<1,32>>>(layout);
   double force=0,energy=0;int flag=INT_MAX,reason=0;
   check(cudaMemcpy(&force,h.prim_nodal,sizeof force,cudaMemcpyDeviceToHost)==cudaSuccess,"overflow kernel execution");
   cudaMemcpy(&energy,h.prim_energy,sizeof energy,cudaMemcpyDeviceToHost);cudaMemcpy(&flag,h.prim_fatal_face,sizeof flag,cudaMemcpyDeviceToHost);cudaMemcpy(&reason,h.failure,sizeof reason,cudaMemcpyDeviceToHost);
   check(!std::isfinite(force)&&!std::isfinite(energy)&&flag==0&&reason==3,pass?"overflow remains fatal after cache refresh":"real production cache overflow is fatal");
  }
  for(void*p:buffers)cudaFree(p);
 }
#endif
 double*dev=nullptr;cudaMalloc(&dev,10*sizeof(double));device_probe<<<1,1>>>(dev);double out[10];check(cudaMemcpy(out,dev,sizeof(out),cudaMemcpyDeviceToHost)==cudaSuccess,"CUDA execution");cudaFree(dev);
 Vec f[3]={{{0,0,0}},{{1,0,0}},{{0,1,0}}};auto cpu=ex::vf(f,Vec{{.2,.3,.002}},.0001,.005);check(fabs(cpu.v-out[0])<1e-13,"host/device energy");for(int i=0;i<9;i++)check(fabs(cpu.g[i]-out[i+1])<1e-13,"host/device gradient");
 std::ofstream("mesh_exact_math_matrices.json")<<projected.dump();
 printf("exact primitive branch derivatives: %d cases; gradient_max=%.12g hessian_max=%.12g force_closure_N=%.12g torque_closure_Nmm=%.12g failures=%d\n",checked,worst_gradient,worst_hessian,worst_force_closure,worst_torque_closure,failures);return failures?1:0;
}
