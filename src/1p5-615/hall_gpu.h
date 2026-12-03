  int nmag=0,nchips=0,fieldBlocks=0;
  CUdeviceptr sourceTet{},centers{},sourceBary{},sourceM0{},chipPos{},sourcePos{},sourceMoment{},fieldSum{};
  CUfunction deformSourcesKernel{},fieldKernel{};
  std::vector<double> fieldParts;
  template<class Magnets,class Chips,class Points,class Cells>
  void prepareField(const Magnets& magnets,const Chips& chips,const Points& X,const Cells& cells) {
    nmag=magnets.size();nchips=chips.size();if(!nmag||!nchips)return;
    std::vector<int> tet;std::vector<double> c,b,m,obs;
    for(auto& d:magnets) {
      tet.push_back(d.tet);Eigen::Vector3d center=Eigen::Vector3d::Zero();
      for(int j=0;j<4;++j){b.push_back(d.bary[j]);center+=d.bary[j]*X[cells[d.tet].v[j]];}
      for(int j=0;j<3;++j){c.push_back(center[j]);m.push_back(d.moment[j]);}
    }
    for(auto& chip:chips)for(int j=0;j<3;++j)obs.push_back(chip.x[j]);
    sourceTet=upload(tet);centers=upload(c);sourceBary=upload(b);sourceM0=upload(m);chipPos=upload(obs);
    sourcePos=allocate(3ULL*nmag*sizeof(double));sourceMoment=allocate(3ULL*nmag*sizeof(double));
    fieldBlocks=std::min(256,(nmag+127)/128);fieldParts.resize(3ULL*fieldBlocks*nchips);
    fieldSum=allocate(fieldParts.size()*sizeof(double));
    check(cuModuleGetFunction(&deformSourcesKernel,mod,"deformSources"));
    check(cuModuleGetFunction(&fieldKernel,mod,"chipField"));
  }
  template<class Points> void fields(const Points& displacements,Points& result) {
    check(cuCtxSetCurrent(ctx));check(cuMemcpyHtoD(u,displacements.front().data(),3ULL*nn*sizeof(double)));
    void* d[]={&nmag,&nc,&sourceTet,&verts,&grad,&centers,&sourceBary,&sourceM0,&u,&sourcePos,&sourceMoment};
    void* f[]={&nmag,&sourcePos,&sourceMoment,&chipPos,&fieldSum};
    check(cuLaunchKernel(deformSourcesKernel,(nmag+127)/128,1,1,128,1,1,0,nullptr,d,nullptr));
    check(cuLaunchKernel(fieldKernel,fieldBlocks,nchips,1,128,1,1,0,nullptr,f,nullptr));
    check(cuMemcpyDtoH(fieldParts.data(),fieldSum,fieldParts.size()*sizeof(double)));
    for(int i=0;i<nchips;++i){
      for(int block=0;block<fieldBlocks;++block)
        for(int j=0;j<3;++j) result[i][j]+=fieldParts[(i*fieldBlocks+block)*3+j];
      if(!result[i].allFinite())throw std::runtime_error("Hall overlaps magnetic quadrature source");
    }
  }
