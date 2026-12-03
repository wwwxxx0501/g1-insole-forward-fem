#pragma once
#include <cudss.h>
#include <functional>
#include <cublas_v2.h>
class BlockDirect {
  cudssHandle_t handle{};
  cudssConfig_t cfg{};
  cudssData_t state{};
  cudssMatrix_t matrix{},rhs{},solution{};
  CUdeviceptr ia{},ja{},b{},x{};
  bool analyzed=false, factored=false;
  CUfunction productKernel{};
  CUdeviceptr valuesAddress{};
  int n=0, nnz=0;
  bool symmetricFactor=false;
  CUdeviceptr positiveAddress{};
  std::function<void()> updatePositive;
  void makeMatrix() {
    ok(cudssMatrixCreateCsr(&matrix,n,n,nnz,(void*)ia,nullptr,(void*)ja,(void*)(symmetricFactor && positiveAddress?positiveAddress:valuesAddress),
       CUDSS_R_32I,CUDSS_R_32I,CUDSS_R_32F,symmetricFactor?CUDSS_MTYPE_SPD:CUDSS_MTYPE_GENERAL,
       symmetricFactor?CUDSS_MVIEW_LOWER:CUDSS_MVIEW_FULL,CUDSS_BASE_ZERO));
  }
  void switchToGeneral() {
    ok(cudssDataDestroy(handle,state));
    ok(cudssMatrixDestroy(matrix));
    ok(cudssDataCreate(handle,&state));
    symmetricFactor=analyzed=factored=false;
    makeMatrix();
  }
  static void ok(cudssStatus_t st){if(st!=CUDSS_STATUS_SUCCESS) throw std::runtime_error("full cuDSS status "+std::to_string(int(st)));}
  static void cudaOk(CUresult st){if(st!=CUDA_SUCCESS) throw std::runtime_error("full direct CUDA status "+std::to_string(int(st)));}
  static CUdeviceptr alloc(size_t bytes){
    CUdeviceptr out; cudaOk(cuMemAlloc(&out,bytes)); return out;
  }
  void execute(cudssPhase_t phase){
    ok(cudssExecute(handle,phase,cfg,state,matrix,solution,rhs)); cudaOk(cuStreamSynchronize(CU_STREAM_PER_THREAD));
  }
public:
  BlockDirect(const std::vector<int>& rows,const std::vector<int>& cols,CUdeviceptr values,CUmodule module,CUdeviceptr positive=0,std::function<void()> update={}) {
    positiveAddress=positive;updatePositive=std::move(update);
    valuesAddress=values;cudaOk(cuModuleGetFunction(&productKernel,module,"scalarProduct"));
    n=3*(rows.size()-1);
    std::vector<int> rp(n+1),ci(9*cols.size());
    for(int node=0;node<n/3;++node){
      int start=rows[node], len=rows[node+1]-start;
      for(int i=0;i<3;++i){
        int row=3*node+i;
        rp[row]=9*start+i*3*len;
        for(int k=0;k<len;++k) for(int j=0;j<3;++j)
          ci[rp[row]+k*3+j]=3*cols[start+k]+j;
      }
    }
    rp[n]=ci.size();
    ia=alloc(sizeof(int)*rp.size()); ja=alloc(sizeof(int)*ci.size());
    cudaOk(cuMemcpyHtoD(ia,rp.data(),rp.size()*sizeof(int)));
    cudaOk(cuMemcpyHtoD(ja,ci.data(),ci.size()*sizeof(int)));
    b=alloc(n*sizeof(float)); x=alloc(n*sizeof(float));
    ok(cudssCreate(&handle)); if(std::getenv("G1_DSS_POOL"))installPool(); ok(cudssSetStream(handle,cudaStreamPerThread)); ok(cudssConfigCreate(&cfg)); ok(cudssDataCreate(handle,&state));
    nnz=ci.size();
    symmetricFactor=positiveAddress || std::getenv("INSOLE_SPD_PRECONDITIONER")!=nullptr;
    makeMatrix();
    ok(cudssMatrixCreateDn(&rhs,n,1,n,(void*)b,CUDSS_R_32F,CUDSS_LAYOUT_COL_MAJOR));
    ok(cudssMatrixCreateDn(&solution,n,1,n,(void*)x,CUDSS_R_32F,CUDSS_LAYOUT_COL_MAJOR));
  }
  static int poolAlloc(void*,void** p,size_t bytes,cudaStream_t stream){
    return int(cudaMallocAsync(p,bytes,stream));
  }
  static int poolFree(void*,void* p,size_t,cudaStream_t stream){
    return int(cudaFreeAsync(p,stream));
  }
  void installPool(){
    int device=0;cudaMemPool_t pool{};uint64_t threshold=256ULL<<20;
    if(cudaGetDevice(&device)!=cudaSuccess || cudaDeviceGetDefaultMemPool(&pool,device)!=cudaSuccess ||
       cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&threshold)!=cudaSuccess)
      throw std::runtime_error("stream-ordered CUDA pool unavailable");
    cudssDeviceMemHandler_t allocator{};
    allocator.device_alloc=poolAlloc; allocator.device_free=poolFree;
    std::strncpy(allocator.name,"insole-async",sizeof(allocator.name)-1);
    ok(cudssSetDeviceMemHandler(handle,&allocator));
  }
  bool hasFactor() const {return factored;}
  bool factorize(){
    if(symmetricFactor && positiveAddress)updatePositive();
    if(!analyzed){execute(CUDSS_PHASE_ANALYSIS);analyzed=true;}
    execute(factored && std::getenv("G1_REFACTOR")?CUDSS_PHASE_REFACTORIZATION:CUDSS_PHASE_FACTORIZATION);
    int info=0;size_t wrote=0;
    ok(cudssDataGet(handle,state,CUDSS_DATA_INFO,&info,sizeof(info),&wrote));
    factored=info==0;
    return factored;
  }
  Eigen::VectorXf applyInverse(const Eigen::VectorXf& source) {
    cudaOk(cuMemcpyHtoD(b,source.data(),n*sizeof(float)));
    execute(CUDSS_PHASE_SOLVE);
    Eigen::VectorXf result(n);
    cudaOk(cuMemcpyDtoH(result.data(),x,n*sizeof(float)));return result;
  }
  Eigen::VectorXf multiply(const Eigen::VectorXf& source){
    cudaOk(cuMemcpyHtoD(x,source.data(),n*sizeof(float)));
    void* args[]={&n,&ia,&ja,&valuesAddress,&x,&b};
    cudaOk(cuLaunchKernel(productKernel,(n+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));
    Eigen::VectorXf result(n);
    cudaOk(cuMemcpyDtoH(result.data(),b,n*sizeof(float)));return result;
  }
#include "device_krylov.h"
  bool solve(const Eigen::VectorXd& residual,Eigen::VectorXd& dx) {
    double norm=residual.norm();
    Eigen::VectorXf unit=(-residual/norm).cast<float>();
    if(factored && std::getenv("G1_DEVICE_GMRES")) {
      if(deviceKrylov(unit,norm,dx,std::stoi(std::getenv("G1_DEVICE_GMRES"))))return true;
    }else if(factored && std::getenv("INSOLE_REUSE_FACTOR")) {
      const float target=std::getenv("INSOLE_INEXACT")?.45f:.025f;
      constexpr int limit=5;
      Eigen::MatrixXf v(n,limit+1),z(n,limit),h=Eigen::MatrixXf::Zero(limit+1,limit);
      v.col(0)=unit;
      Eigen::VectorXf rhs=Eigen::VectorXf::Zero(limit+1); rhs[0]=1;
      for(int k=0;k<limit;++k){
        z.col(k)=applyInverse(v.col(k));
        Eigen::VectorXf w=multiply(z.col(k));
        for(int j=0;j<=k;++j) {
          h(j,k)=v.col(j).dot(w); w-=h(j,k)*v.col(j);
        }
        h(k+1,k)=w.norm();
        auto small=h.topLeftCorner(k+2,k+1);
        Eigen::VectorXf weights=small.colPivHouseholderQr().solve(rhs.head(k+2));
        if((small*weights-rhs.head(k+2)).norm()<target) {
          Eigen::VectorXf proposal=z.leftCols(k+1)*weights;
          if((multiply(proposal)-unit).norm()<target*1.3f){
            if(std::getenv("INSOLE_FACTOR_TRACE"))std::fprintf(stderr,"reuse %d\n",k+1);
            dx=norm*proposal.cast<double>();return true;
          }
        }
        if(!(h(k+1,k)>1e-7)) break;
        v.col(k+1)=w/h(k+1,k);
      }
    }
    if(std::getenv("INSOLE_FACTOR_TRACE"))std::fprintf(stderr,"refactor\n");
    if(symmetricFactor) {
      if(factorize()) {
        if(positiveAddress && deviceKrylov(unit,norm,dx,12))return true;
        Eigen::VectorXf proposal=applyInverse(unit);
        for(int i=0;i<3 && proposal.allFinite();++i) {
          Eigen::VectorXf defect=unit-multiply(proposal);
          if(defect.norm()<.45f) {
            dx=norm*proposal.cast<double>();
            if(std::getenv("INSOLE_SPD_TRACE"))std::fprintf(stderr,"spd accepted %d\n",i);
            return true;
          }
          if(i<2) proposal+=applyInverse(defect);
        }
      }
      if(std::getenv("INSOLE_SPD_TRACE"))std::fprintf(stderr,"spd general fallback\n");
      switchToGeneral();
    }
    if(!factorize())return false;
    dx=norm*applyInverse(unit).cast<double>();
    return dx.allFinite();
  }
  ~BlockDirect(){
    if(blas)cublasDestroy(blas);
    for(auto p:{vectors,directions,product,coefficients})if(p)cuMemFree(p);
    if(rhs)cudssMatrixDestroy(rhs);
    if(solution)cudssMatrixDestroy(solution);
    if(matrix)cudssMatrixDestroy(matrix);
    if(state)cudssDataDestroy(handle,state);
    if(cfg)cudssConfigDestroy(cfg);
    if(handle)cudssDestroy(handle);
    for(auto p:{ia,ja,b,x}) if(p) cuMemFree(p);
  }
};
