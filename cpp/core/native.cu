#include "../solver/graph_leaf.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <cmath>
#include "npz.hpp"
#include "nlohmann-3.11.3.hpp"
#include "tactile_sim/session.h"
#include "tactile_sim/units.cuh"
#include "runtime/state.cuh"
#include "solver/iteration.cuh"
#include "solver/mg.cu"
#include "core/witness.cu"
#include "core/energy_only.cu"
#include "core/elastic_sympairs.cu"
#include "contact/sphere.cuh"
#include "contact/deterministic.cuh"
#include "contact/ccd.cu"
#include "contact/triangle_certificate.cu"
#include "magnetics/dipole.cuh"
namespace tactile_sim {
using Clock=std::chrono::steady_clock;
using json=nlohmann::json;
inline void checked(cudaError_t rc,const char* expr){if(rc!=cudaSuccess)throw std::runtime_error(std::string(expr)+" "+cudaGetErrorString(rc));}
#define CK(e) checked((e),#e)
inline int blocks(int n){return (n+127)/128;}
struct Storage {
 cudaStream_t owner{};
 std::vector<void*> allocations;std::map<std::string,void*> data;
 ~Storage(){for(auto p:allocations)cudaFree(p);}
 template<class T>T* allocate(size_t n){T* p;CK(cudaMalloc(&p,sizeof(T)*n));allocations.push_back(p);CK(cudaMemsetAsync(p,0,sizeof(T)*n,owner));return p;}
 template<class T>T* upload(const T* h,size_t n){T* p=allocate<T>(n);CK(cudaMemcpyAsync(p,h,sizeof(T)*n,cudaMemcpyHostToDevice,owner));CK(cudaStreamSynchronize(owner));return p;}
 template<class T>T* at(const std::string& k){return static_cast<T*>(data.at(k));}
};
struct Chain {
 cudaGraph_t graph;cudaStream_t stream;std::map<cudaGraphNode_t,cudaGraph_t>& bodies;cudaGraphNode_t last=nullptr;
 void add(std::function<void()> fn){
  CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));fn();cudaGraph_t g;CK(cudaStreamEndCapture(stream,&g));
  try{last=tactile_graph::append(graph,last,g);}catch(...){cudaGraphDestroy(g);throw;}
  CK(cudaGraphDestroy(g));
 }
 void conditional(int* enabled,bool loop,std::function<void(Chain&)> build){
  cudaGraphConditionalHandle h;CK(cudaGraphConditionalHandleCreate(&h,graph,0,0));add([&]{flag<<<1,1,0,stream>>>(h,enabled);});
  cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=h;p.conditional.type=loop?cudaGraphCondTypeWhile:cudaGraphCondTypeIf;p.conditional.size=1;
  cudaGraphNode_t node;CK(cudaGraphAddNode(&node,graph,&last,1,&p));last=node;
  bodies[node]=p.conditional.phGraph_out[0];Chain body{p.conditional.phGraph_out[0],stream,bodies};build(body);if(loop)body.add([&]{flag<<<1,1,0,stream>>>(h,enabled);});
 }
};
struct Level {int n,nb,d,nk;float *K,*lu,*inv,*middle,*z,*c,*res,*mv,*corr;int* piv;};
class Engine final:public Session {
 std::map<cudaGraphNode_t,cudaGraph_t> bodies;Storage mem;Arrays arrays; UnitConstants u;cudaStream_t s{};cudaGraph_t graph{};cudaGraphExec_t exec{};
 cudaEvent_t profile_a{},profile_b{},ev[4]{};Wire *wire,*hostwire;Frame *f,*base,*host;Linear* lin;
 double *saved_si=nullptr,*delta_si=nullptr;double *pred_val,*tet_res,*q,*saved,*delta,*change,*trialq,*pred,*r,*energy,*ce,*jac,*gap,*tg,*force,*tar,*ds,*ws,*dir,*scratch,*roots;
 float *qf,*ef,*jf,*cx32,*b,*x,*p,*res,*z,*w;float *partial_el,*partial_contact;float4* terms;float2* dotbuf;float3* hallbuf;Summary* summary;
 unsigned char *near,*act;std::array<Level,4> level;
 int n,np,nt,tr,ncol,nft,nrule,nsum;double allowance;json cfg;
 StepInput previous{},pending{};StepOutput output{};uint64_t ver=0;int failures=0;bool cached=false,inflight=false,was_cached=false,pure_hit=false;
 uint32_t evals=0,outs=0;SessionSnapshot initial,committed;Clock::time_point start;
 std::vector<double> output_q,output_gap,output_pressure;
 int* I(std::string k){return mem.at<int>(k);}float* A(std::string k){return mem.at<float>(k);}double* D(std::string k){return mem.at<double>(k);}
 int size(const std::string& k){return arrays.at(k).shape.at(0);}
 template<class T>void dcopy(T* dst,const T* src,int count){CK(cudaMemcpyAsync(dst,src,sizeof(T)*count,cudaMemcpyDeviceToDevice,s));}
 template<class T>void zero(T* dst,int count){CK(cudaMemsetAsync(dst,0,sizeof(T)*count,s));}
 void load_arrays(){
  for(auto& [k,a]:arrays){
   if(a.dtype=="<i4"){mem.data[k]=mem.upload((int*)a.data.data(),a.data.size()/4);continue;}
   if(a.dtype=="<i8"){std::vector<int> v(a.data.size()/8);auto pp=(int64_t*)a.data.data();for(size_t i=0;i<v.size();i++)v[i]=int(pp[i]);mem.data[k]=mem.upload(v.data(),v.size());continue;}
   if(a.dtype=="<f4"){mem.data[k]=mem.upload((float*)a.data.data(),a.data.size()/4);continue;}
   double scale=1;
   if(k=="grad"||k=="fg")scale=1/u.length;
   if(k=="vol"||k=="fv")scale=u.volume;if(k=="mu"||k=="lam")scale=u.stress;if(k=="weights")scale=u.area;
   if(k=="X"||k=="x"||k=="cx"||k=="sensor"||k.rfind("seed",0)==0)scale=u.length;
   std::vector<double> v(a.data.size()/8);std::vector<float> vf(v.size());
   auto pp=(double*)a.data.data();for(size_t i=0;i<v.size();i++){v[i]=pp[i]*scale;vf[i]=float(v[i]);}
   mem.data[k]=mem.upload(v.data(),v.size());mem.data[k+"F"]=mem.upload(vf.data(),v.size());
  }
  std::vector<int> nid(size("X"),-1);auto* free=(int*)arrays.at("free").data.data();for(int i=0;i<n/3;i++)nid.at(free[i])=i;mem.data["nid"]=mem.upload(nid.data(),nid.size());
 }
 void allocate(){
  pred_val=mem.allocate<double>(nt*3);tet_res=mem.allocate<double>(np*72);partial_el=mem.allocate<float>(np*576);partial_contact=mem.allocate<float>((size("trptr")-1)*81);terms=mem.allocate<float4>(nt);if(u.length!=1){saved_si=mem.allocate<double>(n);delta_si=mem.allocate<double>(n);}
  f=mem.allocate<Frame>(1);base=mem.allocate<Frame>(1);wire=mem.allocate<Wire>(1);lin=mem.allocate<Linear>(1);
  for(auto pp:{&q,&saved,&delta,&change,&trialq,&pred,&r,&dir})*pp=mem.allocate<double>(n);
  for(auto pp:{&qf,&b,&x,&p,&res,&z,&w})*pp=mem.allocate<float>(n);
  for(auto pp:{&ce,&gap,&tar})*pp=mem.allocate<double>(nt);
  near=mem.allocate<unsigned char>(nt);act=mem.allocate<unsigned char>(nt);tg=mem.allocate<double>(tr);force=mem.allocate<double>(3*nt);
  energy=mem.allocate<double>(np);ef=mem.allocate<float>(np);jac=mem.allocate<double>(6*np);jf=mem.allocate<float>(6*np);
  ds=mem.allocate<double>(ncol);ws=mem.allocate<double>(ncol);scratch=mem.allocate<double>(blocks(n));roots=mem.allocate<double>(blocks(nt));dotbuf=mem.allocate<float2>(blocks(n));
  summary=mem.allocate<Summary>(nsum);hallbuf=mem.allocate<float3>(blocks(nft*nrule));
  for(int i=0;i<4;i++){auto k=std::to_string(i);auto& l=level[i];l.n=size(k+"ip")-1;l.nb=size(k+"ids");l.d=3*l.n/l.nb;l.nk=size(k+"col");l.K=mem.allocate<float>(9*l.nk);l.lu=mem.allocate<float>(l.nb*l.d*l.d);l.inv=mem.allocate<float>(l.nb*l.d*l.d);l.piv=mem.allocate<int>(l.nb*l.d);
   for(auto pp:{&l.z,&l.c,&l.res,&l.mv,&l.corr})*pp=mem.allocate<float>(3*l.n);
   if(i<3)l.middle=mem.allocate<float>(9*(size(k+"Rp")-1));
  }
  CK(cudaMallocHost(&host,sizeof(Frame)));CK(cudaMallocHost(&hostwire,sizeof(Wire)));for(auto& event:ev)CK(cudaEventCreate(&event));output_q.resize(n);output_gap.resize(nt);output_pressure.resize(nt);
 }
 void geometry(double* v){triangle_check<<<blocks(tr),128,0,s>>>(tr,I("tri"),D("x"),v,f->center,tg,&f->radius,u,1);}
 void energy_s(double* v,const double* center){energy_sphere<<<blocks(nt),128,0,s>>>(nt,I("ci"),D("cx"),D("bary"),D("weights"),v,center,ce,gap,&f->radius,u,1);}
 void sums(double* v,bool full){for(int stage=0;stage<2;stage++){
 #define SUM_ARGS f,summary,nsum,np,nt,tr,n,energy,ce,jac,gap,tg,r,force,D("cx"),I("ci"),D("bary"),v,full
 if(!stage)summarize<false><<<nsum,128,0,s>>>(SUM_ARGS);else summarize<true><<<1,128,0,s>>>(SUM_ARGS);
 #undef SUM_ARGS
 }}
 void potential(double* v){energy_patch<<<blocks(8*np),128,0,s>>>(np,I("ids"),I("loc"),D("grad"),D("vol"),D("mu"),D("lam"),v,energy,jac,1);energy_s(v,f->center);geometry(v);sums(v,false);}
 void repair(double* v){geometry(v);zero(ds,ncol);repair_columns<<<blocks(tr),128,0,s>>>(tr,I("tri"),I("colxy"),D("x"),v,f,tg,ds,u);correct<<<blocks(n/3),128,0,s>>>(n/3,I("colxy"),D("zf"),ds,ws,v,u,1);}
 void init(){
  if(saved_si)transfer_state_units<<<blocks(n),128,0,s>>>(n,saved_si,delta_si,saved,delta,u.length);
  dcopy(f,base,1);begin_frame<<<1,1,0,s>>>(f,wire,u);
  energy_s(saved,f->oldcenter);active<<<blocks(nt),128,0,s>>>(nt,f,gap,act,u,0);
  seed<<<blocks(n),128,0,s>>>(n,f,saved,delta,D("foot"),D("zf"),pred,false);zero(ws,ncol);
  for(int pass=0;pass<=4;pass++){
   if(pass)zero(ds,ncol);
   predictor<<<blocks(nt),128,0,s>>>(nt,I("ci"),I("colxy"),D("cx"),D("bary"),D("weights"),pred,f,u,tar,near,pred_val,ws,pass==0,gap);
   sum_columns<<<blocks(32*ncol),128,0,s>>>(ncol,I("colpredptr"),I("colpredidx"),pred_val,pass?ds:ws);
   if(pass)correct<<<blocks(n/3),128,0,s>>>(n/3,I("colxy"),D("zf"),ds,ws,pred,u,0);
  }
  repair(pred);potential(pred);record_cost<<<1,1,0,s>>>(f);
  seed<<<blocks(n),128,0,s>>>(n,f,saved,delta,D("foot"),D("zf"),q,true);repair(q);potential(q);choose<<<blocks(n),128,0,s>>>(n,f,pred,q);
 }
 void witness(){
  zero(r,n);witness_el<<<blocks(8*np),128,0,s>>>(np,I("ids"),I("loc"),D("grad"),D("vol"),D("mu"),D("lam"),q,tet_res,energy,jac,1);
  sphere_ipc<double,false><<<blocks(nt),128,0,s>>>(nt,I("ci"),I("cslot"),D("cx"),D("bary"),D("weights"),q,f->center,r,nullptr,ce,gap,force,&f->radius,u,1);
  gather_residual<<<blocks(n),128,0,s>>>(n,I("tetresptr"),I("tetresidx"),I("gresptr"),I("gresidx"),tet_res,force,D("bary"),r);
  geometry(q);sums(q,true);active<<<blocks(nt),128,0,s>>>(nt,f,gap,act,u,1);status<<<1,1,0,s>>>(f,u);
 }
 void elastic_j(){
  auto& l=level[0];zero(l.K,9*l.nk);cast_q<<<blocks(n),128,0,s>>>(n,q,qf);
  elastic_pairs<<<np,128,0,s>>>(np,I("ids"),I("loc"),I("slot"),A("gradF"),A("volF"),A("muF"),A("lamF"),qf,partial_el,ef,jf,1);
  int cnt=size("elastickeys");gather_blocks<<<blocks(cnt*9),128,0,s>>>(cnt,I("elastickeys"),I("elasticptr"),I("elasticindex"),partial_el,l.K,false);
 }
 void contact_j(){auto& l=level[0];
  normal_tangent<<<blocks(nt),128,0,s>>>(nt,I("ci"),A("cxF"),A("baryF"),A("weightsF"),qf,f,u,terms);
  int faces=size("trptr")-1;triangle_tangent<<<faces,96,0,s>>>(faces,I("trptr"),I("trgroup"),terms,A("baryF"),partial_contact);
  int cnt=size("contactkeys");gather_blocks<<<blocks(cnt*9),128,0,s>>>(cnt,I("contactkeys"),I("contactptr"),I("contactindex"),partial_contact,l.K,true);
  shift_diag<<<blocks(n/3),128,0,s>>>(n/3,l.K,I("diag"),f);
 }
 void tangent(){elastic_j();contact_j();}
 void factor(){zero(&lin->bad,1);
  for(int i=0;i<4;i++){auto k=std::to_string(i);auto& l=level[i];block_lu<<<l.nb,128,4*l.d*l.d,s>>>(l.d,l.nb,I(k+"slot"),l.K,l.lu,l.piv,&lin->bad,float(u.pivot_eps));
   colinverse<<<l.nb,96,0,s>>>(l.d,l.lu,l.piv,l.inv,&lin->bad);
   if(i<3){for(auto side:{"R","L"}){auto name=k+side;int rows=size(name+"p")-1;bool right=side[0]=='R';contract<<<blocks(9*rows),128,0,s>>>(rows,I(name+"p"),I(name+"c"),A(name+"w"),right?l.K:l.middle,right?l.middle:level[i+1].K);}}
  }
 }
 void mv(int i,float* a,float* out){auto& l=level[i];auto k=std::to_string(i);warp_bmv<<<blocks(l.n*8),128,0,s>>>(l.n,I(k+"ip"),I(k+"col"),l.K,a,out);}
 void lincomb(int dim,float* dest,float* a,float* b,float ca,float cb){axpy<<<blocks(dim),128,0,s>>>(dim,dest,a,b,ca,cb);}
 void transfer(std::string k,float* a,float* out){int rows=size(k+"p")-1;transfer3<<<blocks(rows),128,0,s>>>(rows,I(k+"p"),I(k+"c"),A(k+"w"),a,out);}
 void pre(int i,float* rhs,float* out){
  auto k=std::to_string(i);auto& l=level[i];int dim=3*l.n;
  auto relax=[&](float* a,float* dst){colmv<<<blocks(dim),128,0,s>>>(dim,l.d,I(k+"ids"),l.inv,a,dst);};
  relax(rhs,out);if(i==3)return;
  lincomb(dim,out,out,out,.5f,0);mv(i,out,l.mv);lincomb(dim,l.res,rhs,l.mv,1,-1);
  auto& child=level[i+1];transfer(k+"T",l.res,child.c);pre(i+1,child.c,child.z);transfer(k+"P",child.z,l.corr);lincomb(dim,out,out,l.corr,1,1);
  mv(i,out,l.mv);lincomb(dim,l.res,rhs,l.mv,1,-1);relax(l.res,l.corr);lincomb(dim,out,out,l.corr,1,.5f);
 }
 void dot(float* a,float* b,float* c,int phase){dots<<<blocks(n),128,0,s>>>(n,a,b,c,dotbuf);dot_end<<<1,128,0,s>>>(blocks(n),dotbuf,lin,f,phase);}
 void pcg_start(){rhs<<<blocks(n),128,0,s>>>(n,r,b,x);dcopy(res,b,n);pre(0,res,p);dot(res,p,b,0);}
 void pcg_iter(){mv(0,p,w);dot(p,w,res,1);update_xr<<<blocks(n),128,0,s>>>(n,lin,x,res,p,w);pre(0,res,z);dot(z,res,res,2);update_p<<<blocks(n),128,0,s>>>(n,lin,p,z);}
 void pcg_end(){mv(0,x,w);lincomb(n,res,b,w,1,-1);dot(res,res,res,3);}
 void search_start(){max_search<<<blocks(n),128,0,s>>>(n,x,scratch);scale_search<<<blocks(n),128,0,s>>>(n,blocks(n),x,scratch,dir,u);ccd<<<blocks(nt),128,0,s>>>(nt,I("ci"),D("cx"),D("bary"),q,dir,f->center,roots,&f->radius,u,1);slope_sum<<<blocks(n),128,0,s>>>(n,r,dir,scratch);ls_start<<<1,1,0,s>>>(blocks(n),blocks(nt),scratch,roots,f);}
 void search_trial(){trial<<<blocks(n),128,0,s>>>(n,f,q,dir,trialq);potential(trialq);test_trial<<<1,1,0,s>>>(f,allowance);take<<<blocks(n),128,0,s>>>(n,f,trialq,q);}
 void hall(){hall_sources<<<blocks(nft*nrule),128,0,s>>>(nft,nrule,I("ft"),I("nid"),A("XF"),A("fgF"),A("fvF"),A("ruleF"),A("sensorF"),q,hallbuf);hall_sum<<<1,128,0,s>>>(blocks(nft*nrule),hallbuf,f);}
 void make_graph(){
  CK(cudaGraphCreate(&graph,0));Chain main{graph,s,bodies};main.add([&]{init();witness();});
  main.conditional(&f->live,true,[&](Chain& body){body.add([&]{tangent();factor();pcg_start();});body.conditional(&lin->live,true,[&](Chain& pcg){pcg.add([&]{pcg_iter();});});body.add([&]{pcg_end();search_start();});
   body.conditional(&f->again,true,[&](Chain& ls){ls.add([&]{search_trial();});});body.add([&]{ls_end<<<1,1,0,s>>>(f);witness();});});
  main.conditional(&f->readout,false,[&](Chain& h){h.add([&]{hall();});});main.add([&]{displacement_change<<<blocks(n),128,0,s>>>(n,q,saved,change);});
  CK(cudaGraphInstantiate(&exec,graph,0));if(auto path=std::getenv("TACTILE_GRAPH_DOT"))CK(cudaGraphDebugDotPrint(graph,path,0));
 }
#include "runtime/profile.inl"
#include "runtime/api.inl"
#include "runtime/smoke.inl"
};
std::unique_ptr<Session> Session::create(const SimConfig& cfg){return std::make_unique<Engine>(cfg);}
} // namespace

extern "C" int run_smoke(const char* cfg,const char* fixtures,const char* out){
 try{tactile_sim::Engine e({cfg});auto data=e.smoke(fixtures);std::ofstream(out)<<data.dump(1);return data.at("passed").get<bool>()?0:1;}catch(const std::exception& ex){fprintf(stderr,"%s\n",ex.what());return 2;}
}
