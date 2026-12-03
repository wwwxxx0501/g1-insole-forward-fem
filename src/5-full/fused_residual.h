void finishInputUploads(){check(cuStreamSynchronize(nullptr));}
// One upload and one synchronized readback for the complete FP64 residual.
CUstream residualStream{};
CUfunction packKernel{};
CUdeviceptr packed{};
double* pinned=nullptr;
void joinedResidual(const double* q, double slope, double kn, double kt, double friction,
                    double damping, double* residual, double& smallest) {
  check(cuCtxSetCurrent(ctx));
  if(!residualStream) {
    check(cuStreamCreate(&residualStream,CU_STREAM_NON_BLOCKING));
    check(cuModuleGetFunction(&packKernel,mod,"packResidual"));
    packed=allocate((nq+1)*sizeof(double));
    check(cuMemAllocHost(reinterpret_cast<void**>(&pinned),(nq+1)*sizeof(double)));
  }
  std::copy_n(q,nq,pinned);
  check(cuMemcpyHtoDAsync(coordinates,pinned,nq*sizeof(double),residualStream));
  auto launch=[&](CUfunction kernel,int grid,void** args){
    check(cuLaunchKernel(kernel,grid,1,1,128,1,1,0,residualStream,args,nullptr));
  };
  void* expandArgs[]={&nn,&basisOffset,&basisIndex,&basisWeight,&coordinates,&u};
  void* materialArgs[]={&nc,&verts,&grad,&vol,&shear,&lambda,&u,&local,&minJ};
  void* gatherArgs[]={&nc,&nn,&dofs,&offsets,&keys,&local,&out};
  void* projectArgs[]={&transposeOffset,&transposeIndex,&transposeWeight,&out,&projected};
  void* contactArgs[]={&ntop,&surfaceNode,&surfaceX,&surfaceArea,&basisOffset,&basisIndex,
    &basisWeight,&coordinates,&surfacePose,&surfaceHistory,&surfaceVelocity,&surfaceDual,
    &slope,&kn,&kt,&friction,&damping,&surfaceForce,&surfaceJac};
  auto& sum=residualSum;
  void* sumArgs[]={&sum.stride,&sum.offset,&sum.index,&sum.weight,&surfaceForce,&sum.out};
  void* packArgs[]={&nq,&projected,&sum.out,&blocks,&minJ,&packed};
  launch(expand,(nn+127)/128,expandArgs);
  launch(mixedActive?mixedKernel:material,blocks,materialArgs);
  launch(gather,(nn+127)/128,gatherArgs);
  void* pieces[]={&pieceCount,&pieceBegin,&pieceEnd,&transposeIndex,&transposeWeight,&out,&pieceWork};
  void* sums[]={&nq,&pieceOffset,&pieceWork,&projected};
  launch(piecesKernel,pieceCount,pieces);
  launch(finishKernel,(nq+127)/128,sums);
  launch(surfaceKernel,(ntop+127)/128,contactArgs);
  launch(sumKernel,sum.num*sum.stride,sumArgs);
  launch(packKernel,(nq+128)/128,packArgs);
  check(cuMemcpyDtoHAsync(pinned,packed,(nq+1)*sizeof(double),residualStream));
  check(cuStreamSynchronize(residualStream));
  std::copy_n(pinned,nq,residual);
  smallest=pinned[nq];
}
