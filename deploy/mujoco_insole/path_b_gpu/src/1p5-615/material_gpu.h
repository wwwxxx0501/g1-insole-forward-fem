#pragma once
#include <cuda.h>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


#include "full_direct.h"

class MaterialGPU {
  CUdevice dev{};
  CUcontext ctx{};
  CUmodule mod{};
  CUfunction material{}, gather{};
  int nc, nn, nf, blocks;
  std::vector<CUdeviceptr> owned;
  CUdeviceptr verts, grad, vol, shear, lambda, dofs, offsets, keys, u, local, out, minJ;
  std::vector<double> minima;
  static void check(CUresult error) {
    if(error!=CUDA_SUCCESS) {
      const char* name=nullptr;
      cuGetErrorName(error,&name);
      throw std::runtime_error(std::string("material_gpu: ")+(name?name:"unknown CUDA error"));
    }
  }
  CUdeviceptr allocate(size_t bytes) {
    CUdeviceptr ptr;
    check(cuMemAlloc(&ptr,bytes)); owned.push_back(ptr); return ptr;
  }
  template<class T> CUdeviceptr upload(const std::vector<T>& list) {
    auto bytes=list.size()*sizeof(T);
    auto p=allocate(bytes); check(cuMemcpyHtoD(p,list.data(),bytes)); return p;
  }
public:
  template<class Cells> MaterialGPU(const Cells& cells, const std::vector<int>& dof,
      const std::vector<double>& mu, const std::vector<double>& bulk, int nfree):
      nc(cells.size()), nn(dof.size()), nf(nfree), blocks((nc+127)/128), minima(blocks) {
    check(cuInit(0)); check(cuDeviceGet(&dev,0)); check(cuDevicePrimaryCtxRetain(&ctx,dev));
    check(cuCtxSetCurrent(ctx));
    const char* p=std::getenv("INSOLE_MATERIAL_PTX");
    if(!p) throw std::runtime_error("provide INSOLE_MATERIAL_PTX");
    check(cuModuleLoad(&mod,p)); check(cuModuleGetFunction(&material,mod,"material"));
    check(cuModuleGetFunction(&gather,mod,"gather"));
    std::vector<int> v(4*nc), offset(nn+1,0), key(4*nc);
    std::vector<double> g(12*nc), volume(nc), m(nc), l(nc);
    for(int c=0;c<nc;++c) {
      const auto& tet=cells[c];
      for(int a=0;a<4;++a) {
        int i=tet.v[a]; ++offset[i+1]; v[a*nc+c]=i;
        for(int j=0;j<3;++j) g[(3*a+j)*nc+c]=tet.grad(j,a);
      }
      volume[c]=tet.volume; m[c]=mu[tet.layer]; l[c]=bulk[tet.layer]-2*m[c]/3;
    }
    for(int i=0;i<nn;++i) offset[i+1]+=offset[i];
    auto cursor=offset;
    for(int c=0;c<nc;++c) for(int a=0;a<4;++a)
      key[cursor[cells[c].v[a]]++]=3*a*nc+c;
    verts=upload(v); grad=upload(g); vol=upload(volume); shear=upload(m); lambda=upload(l);
    dofs=upload(dof); offsets=upload(offset); keys=upload(key);
    u=allocate(3ULL*nn*sizeof(double)); local=allocate(12ULL*nc*sizeof(double));
    out=allocate(nf*sizeof(double)); minJ=allocate(blocks*sizeof(double));
  }
#include "block_assembly.h"
  CUfunction expand{}, project{};
  CUdeviceptr basisOffset{}, basisIndex{}, basisWeight{}, transposeOffset{}, transposeIndex{}, transposeWeight{}, coordinates{}, projected{};
  int nq=0, pieceCount=0;
  CUfunction mixedKernel{},piecesKernel{},finishKernel{};
  bool mixedActive=false;
  CUdeviceptr pieceBegin{},pieceEnd{},pieceOffset{},pieceWork{};
  template<class Basis> void prepareProjection(const Basis& basis, const std::vector<int>& dof, int size) {
    nq=size;
    std::vector<int> row(nn+1), col(nq/3+1), ix, mapped;
    std::vector<double> w, tw;
    for(int i=0;i<nn;++i){
      for(auto term:basis[i]){
        ix.push_back(term.row); w.push_back(term.w); ++col[term.row/3+1];
      }
      row[i+1]=ix.size();
    }
    for(size_t k=1;k<col.size();++k) col[k]+=col[k-1];
    auto cursor=col; mapped.resize(ix.size()); tw.resize(w.size());
    for(int i=0;i<nn;++i) for(int k=row[i];k<row[i+1];++k){
      int slot=cursor[ix[k]/3]++;
      mapped[slot]=dof[i]; tw[slot]=w[k];
    }
    std::vector<int> begin,end,part(nq/3+1);
    for(int i=0;i<nq/3;++i){
      for(int k=col[i];k<col[i+1];k+=768){begin.push_back(k);end.push_back(std::min(col[i+1],k+768));}
      part[i+1]=begin.size();
    }
    pieceCount=begin.size();pieceBegin=upload(begin);pieceEnd=upload(end);pieceOffset=upload(part);
    pieceWork=allocate(3ULL*pieceCount*sizeof(double));
    check(cuModuleGetFunction(&mixedKernel,mod,"materialMixed"));
    check(cuModuleGetFunction(&piecesKernel,mod,"projectPieces"));
    check(cuModuleGetFunction(&finishKernel,mod,"projectFinish"));
    basisOffset=upload(row); basisIndex=upload(ix); basisWeight=upload(w);
    transposeOffset=upload(col); transposeIndex=upload(mapped); transposeWeight=upload(tw);
    coordinates=allocate(nq*sizeof(double)); projected=allocate(nq*sizeof(double));
    check(cuModuleGetFunction(&expand,mod,"expandBasis"));
    check(cuModuleGetFunction(&project,mod,"projectBasis"));
  }
  void runMaterial() {
    void* a[]={&nc,&verts,&grad,&vol,&shear,&lambda,&u,&local,&minJ};
    void* b[]={&nc,&nn,&dofs,&offsets,&keys,&local,&out};
    check(cuLaunchKernel(material,blocks,1,1,128,1,1,0,nullptr,a,nullptr));
    check(cuLaunchKernel(gather,(nn+127)/128,1,1,128,1,1,0,nullptr,b,nullptr));
  }
  void readMinimum(double& smallest) {
    check(cuMemcpyDtoH(minima.data(),minJ,blocks*sizeof(double)));
    smallest=*std::min_element(minima.begin(),minima.end());
  }
  CUevent marks[4]{};
  double expandMs=0,materialMs=0,projectMs=0;
  void resetProfile(){expandMs=materialMs=projectMs=0;}
  void reduced(const double* q, double* r, double& smallest) {
    check(cuCtxSetCurrent(ctx));
    check(cuMemcpyHtoD(coordinates,q,nq*sizeof(double)));
    bool measure=std::getenv("INSOLE_DETAIL")!=nullptr;
    if(measure) {
      if(!marks[0])for(auto& event:marks)check(cuEventCreate(&event,CU_EVENT_DEFAULT));
      check(cuEventRecord(marks[0],nullptr));
    }
    void* e[]={&nn,&basisOffset,&basisIndex,&basisWeight,&coordinates,&u};
    check(cuLaunchKernel(expand,(nn+127)/128,1,1,128,1,1,0,nullptr,e,nullptr));
    if(measure)check(cuEventRecord(marks[1],nullptr));
    runMaterial();
    if(measure)check(cuEventRecord(marks[2],nullptr));
    void* p[]={&transposeOffset,&transposeIndex,&transposeWeight,&out,&projected};
    check(cuLaunchKernel(project,nq,1,1,128,1,1,0,nullptr,p,nullptr));
    if(measure)check(cuEventRecord(marks[3],nullptr));
    check(cuMemcpyDtoH(r,projected,nq*sizeof(double)));
    readMinimum(smallest);
    if(measure){
      float ms;
      check(cuEventElapsedTime(&ms,marks[0],marks[1]));expandMs+=ms;
      check(cuEventElapsedTime(&ms,marks[1],marks[2]));materialMs+=ms;
      check(cuEventElapsedTime(&ms,marks[2],marks[3]));projectMs+=ms;
    }
  }
#include "hall_gpu.h"

#include "projected_contact.h"
#include "fused_residual.h"
  void readMaterial(double* p){check(cuMemcpyDtoH(p,projected,nq*sizeof(double)));}
  CUfunction warpTangent{};
  double* contactPinned=nullptr;
  void updateContactValues() {
    if(!warpTangent)check(cuModuleGetFunction(&warpTangent,mod,"contactTangentWarp"));
    int count=tangentSum.num*9;
    if(!contactPinned)check(cuMemAllocHost(reinterpret_cast<void**>(&contactPinned),count*sizeof(double)));
    void* args[]={&count,&tangentSum.offset,&tangentSum.index,&tangentSum.weight,&surfaceJac,&tangentSum.out};
    check(cuLaunchKernel(warpTangent,(count+7)/8,1,1,256,1,1,0,residualStream,args,nullptr));
    check(cuMemcpyDtoHAsync(contactPinned,tangentSum.out,count*sizeof(double),residualStream));
    check(cuStreamSynchronize(residualStream));
    std::copy_n(contactPinned,count,contactMatrix.data());
  }
  void evaluate(const double* positions, double* residual, double& smallest) {
    check(cuCtxSetCurrent(ctx)); check(cuMemcpyHtoD(u,positions,3ULL*nn*sizeof(double)));
    runMaterial();
    check(cuMemcpyDtoH(residual,out,nf*sizeof(double)));
    readMinimum(smallest);
  }
  ~MaterialGPU() {
    cuCtxSetCurrent(ctx);
    directBlocks.reset();
    for(auto& graph:residualGraphs)cuGraphExecDestroy(graph.executable);
    if(residualStream) cuStreamDestroy(residualStream);
    if(pinned) cuMemFreeHost(pinned);
    if(contactPinned)cuMemFreeHost(contactPinned);
    for(auto event:marks)if(event)cuEventDestroy(event);

    for(auto p:owned) cuMemFree(p);
    cuModuleUnload(mod); cuDevicePrimaryCtxRelease(dev);
  }
};
