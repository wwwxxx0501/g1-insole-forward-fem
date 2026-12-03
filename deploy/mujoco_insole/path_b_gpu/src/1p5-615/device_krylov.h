// Right-preconditioned GMRES. Keep the large basis, operator products and
// preconditioner solves on the same CUDA stream; only the small QR lives on CPU.
cublasHandle_t blas{};
CUdeviceptr vectors{},directions{},product{},coefficients{};
int krylovSize=0;
static float* ptr(CUdeviceptr a){return reinterpret_cast<float*>(a);}
static void blasOk(cublasStatus_t status){
  if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS status "+std::to_string(status));
}
void deviceProduct(CUdeviceptr source, CUdeviceptr destination) {
  void* args[]={&n,&ia,&ja,&valuesAddress,&source,&destination};
  cudaOk(cuLaunchKernel(productKernel,(n+127)/128,1,1,128,1,1,0,CU_STREAM_PER_THREAD,args,nullptr));
}
bool deviceKrylov(const Eigen::VectorXf& unit,double norm,Eigen::VectorXd& dx,int limit){
  if(!blas){
    krylovSize=std::clamp(limit,2,24);
    blasOk(cublasCreate(&blas));blasOk(cublasSetStream(blas,cudaStreamPerThread));
    vectors=alloc(sizeof(float)*size_t(n)*(krylovSize+1));
    directions=alloc(sizeof(float)*size_t(n)*krylovSize);
    product=alloc(n*sizeof(float));coefficients=alloc(krylovSize*sizeof(float));
  }
  const float one=1.f,negative=-1.f,zero=0.f,target=.45f;
  const size_t bytes=size_t(n)*sizeof(float);
  cudaOk(cuMemcpyHtoD(vectors,unit.data(),bytes));
  Eigen::MatrixXf h=Eigen::MatrixXf::Zero(krylovSize+1,krylovSize);
  Eigen::VectorXf rhs=Eigen::VectorXf::Zero(krylovSize+1);rhs[0]=1;
  for(int k=0;k<krylovSize;++k){
    CUdeviceptr z=directions+bytes*k;
    cudaOk(cuMemcpyDtoDAsync(b,vectors+k*bytes,bytes,CU_STREAM_PER_THREAD));
    ok(cudssExecute(handle,CUDSS_PHASE_SOLVE,cfg,state,matrix,solution,this->rhs));
    cudaOk(cuMemcpyDtoDAsync(z,x,bytes,CU_STREAM_PER_THREAD));
    deviceProduct(z,product);
    blasOk(cublasSgemv(blas,CUBLAS_OP_T,n,k+1,&one,ptr(vectors),n,ptr(product),1,&zero,ptr(coefficients),1));
    blasOk(cublasSgemv(blas,CUBLAS_OP_N,n,k+1,&negative,ptr(vectors),n,ptr(coefficients),1,&one,ptr(product),1));
    cudaOk(cuMemcpyDtoH(h.col(k).data(),coefficients,(k+1)*sizeof(float)));
    float length=0;blasOk(cublasSnrm2(blas,n,ptr(product),1,&length));
    h(k+1,k)=length;
    auto upper=h.topLeftCorner(k+2,k+1);
    Eigen::VectorXf weights=upper.colPivHouseholderQr().solve(rhs.head(k+2));
    if((upper*weights-rhs.head(k+2)).norm()<target){
      cudaOk(cuMemcpyHtoD(coefficients,weights.data(),(k+1)*sizeof(float)));
      blasOk(cublasSgemv(blas,CUBLAS_OP_N,n,k+1,&one,ptr(directions),n,ptr(coefficients),1,&zero,ptr(x),1));
      deviceProduct(x,b);
      blasOk(cublasSaxpy(blas,n,&negative,ptr(vectors),1,ptr(b),1));
      float defect=0;blasOk(cublasSnrm2(blas,n,ptr(b),1,&defect));
      if(defect<1.3f*target){
        Eigen::VectorXf host(n);cudaOk(cuMemcpyDtoH(host.data(),x,bytes));
        dx=norm*host.cast<double>();
        return dx.allFinite();
      }
    }
    if(!(length>1e-7f))break;
    float scale=1.f/length;
    blasOk(cublasSscal(blas,n,&scale,ptr(product),1));
    cudaOk(cuMemcpyDtoDAsync(vectors+bytes*(k+1),product,bytes,CU_STREAM_PER_THREAD));
  }
  return false;
}
