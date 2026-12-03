  CUdeviceptr surfaceRow{},pressureRows{};
  std::vector<double> pressureHost;
  CUdeviceptr positiveValues{},positiveBoundary{};
  CUfunction positiveKernel{};
  std::vector<double> positiveContact;
  void updatePositiveMatrix(){
    check(cuMemcpyHtoD(positiveBoundary,positiveContact.data(),positiveContact.size()*sizeof(double)));
    void* args[]={&nc,&numBlocks,&blockOffsets,&blockCodes,&surfaceOfBlock,&pushed,&vol,&shear,&lambda,&positiveBoundary,&blockValues};
    check(cuLaunchKernel(positiveKernel,(numBlocks+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));
    void* pack[]={&blockRows,&rowAddresses,&blockValues,&positiveValues};
    check(cuLaunchKernel(convertKernel,(blockRows+127)/128,1,1,128,1,1,0,nullptr,pack,nullptr));
  }
  int blockRows=0;
  std::unique_ptr<BlockDirect> directBlocks;
  CUdeviceptr scalarValues{},rowAddresses{};
  CUfunction pushKernel{},blockKernel{},convertKernel{};
  CUdeviceptr blockOffsets{},blockCodes{},surfaceOfBlock{},pushed{},invCoeff{},boundary{},blockValues{};
  int numBlocks=0;
  std::vector<double> boundaryHost;
  template<class Cells, class Nodes, class Sparse>
  void prepareFull(const Cells& cells,const Nodes& dof,const Nodes& surface,const Sparse& K) {
    blockRows=nf/3;
    std::vector<int> rows,cols;
    rows.resize(blockRows+1);
    std::vector<int> skin(blockRows,-1),contactIndex;
    for (size_t i=0;i<surface.size();++i) skin[dof[surface[i]]/3]=i;
    for(int node=0;node<blockRows;++node) {
      int col=3*node, last=-1;
      for(int k=K.outerIndexPtr()[col];k<K.outerIndexPtr()[col+1];++k) {
        int other=K.innerIndexPtr()[k]/3;
        if(other==last) continue;
        cols.push_back(other); contactIndex.push_back(other==node?skin[node]:-1); last=other;
      }
      rows[node+1]=cols.size();
    }
    numBlocks=cols.size();
    std::vector<int> rowSurface(numBlocks,-1);
    for (int row=0; row<blockRows; ++row)
      for (int k=rows[row]; k<rows[row+1]; ++k) rowSurface[k]=skin[row];
    surfaceRow=upload(rowSurface);
    pressureHost.resize(3*surface.size()+3);
    pressureRows=allocate(pressureHost.size()*sizeof(double));
    std::vector<int> counts(numBlocks+1),codes,cellSlots(16*cells.size(),-1);
    for(size_t e=0;e<cells.size();++e) for(int a=0;a<4;++a) {
      int da=dof[cells[e].v[a]];
      if(da<0) continue;
      for(int b=0;b<4;++b) {
        int db=dof[cells[e].v[b]];
        if(db<0) continue;
        auto end=cols.begin()+rows[da/3+1];
        auto slot=std::lower_bound(cols.begin()+rows[da/3],end,db/3);
        if(slot==end||*slot!=db/3) throw std::runtime_error("incomplete block adjacency");
        int k=slot-cols.begin(); cellSlots[e*16+4*a+b]=k; ++counts[k+1];
      }
    }
    for(int i=0;i<numBlocks;++i) counts[i+1]+=counts[i];
    codes.resize(counts.back()); auto cursor=counts;
    for(size_t code=0;code<cellSlots.size();++code) if(cellSlots[code]>=0) codes[cursor[cellSlots[code]]++]=code;
    blockOffsets=upload(counts); blockCodes=upload(codes); surfaceOfBlock=upload(contactIndex);
    pushed=allocate(12ULL*nc*sizeof(double)); invCoeff=allocate(nc*sizeof(double));
    boundaryHost.resize(9*surface.size()); boundary=allocate(boundaryHost.size()*sizeof(double));
    blockValues=allocate(9ULL*numBlocks*sizeof(float));
    {
      rowAddresses=upload(rows); scalarValues=allocate(9ULL*numBlocks*sizeof(float));
      if(std::getenv("G1_GAUSS_FACTOR")){
        positiveValues=allocate(9ULL*numBlocks*sizeof(float));
        positiveContact.resize(9*surface.size());positiveBoundary=allocate(positiveContact.size()*sizeof(double));
        check(cuModuleGetFunction(&positiveKernel,mod,"positiveBlocks"));
      }
      directBlocks=std::make_unique<BlockDirect>(rows,cols,scalarValues,mod,positiveValues,[this]{updatePositiveMatrix();});
      check(cuModuleGetFunction(&convertKernel,mod,"expandBlockCSR"));
    }
    check(cuModuleGetFunction(&pushKernel,mod,"pushGradients"));
    check(cuModuleGetFunction(&blockKernel,mod,"assembleBlocks"));
  }
  template<class Contacts> bool fullDirection(const double* positions,const Contacts& contacts,
       const Eigen::VectorXd& residual,Eigen::VectorXd& dx,const Eigen::Vector3d& normal,bool activeGraph) {
    check(cuCtxSetCurrent(ctx));
    for(size_t a=0;a<contacts.size();++a) for(int i=0;i<3;++i) for(int j=0;j<3;++j)
      boundaryHost[a*9+3*i+j]=contacts[a].tangent(i,j)+contacts[a].slipDerivative(i,j);
    if(positiveValues)for(size_t a=0;a<contacts.size();++a) for(int i=0;i<3;++i) for(int j=0;j<3;++j)
      positiveContact[9*a+3*i+j]=contacts[a].tangent(i,j);
    check(cuMemcpyHtoD(boundary,boundaryHost.data(),boundaryHost.size()*sizeof(double)));
    check(cuMemcpyHtoD(u,positions,3ULL*nn*sizeof(double)));
    void* p[]={&nc,&verts,&grad,&u,&shear,&lambda,&pushed,&invCoeff};
    if (activeGraph) {
      for (int k=0;k<3;++k) pressureHost[k]=normal[k];
      for (size_t i=0;i<contacts.size();++i) for (int k=0;k<3;++k)
        pressureHost[3+3*i+k]=contacts[i].pressureDirection[k];
      check(cuMemcpyHtoD(pressureRows,pressureHost.data(),pressureHost.size()*sizeof(double)));
    }
    int graphFlag=activeGraph;
    void* a[]={&nc,&numBlocks,&blockOffsets,&blockCodes,&surfaceOfBlock,&grad,&pushed,&vol,&shear,&lambda,&invCoeff,&boundary,&blockValues,&surfaceRow,&pressureRows,&graphFlag};
    check(cuLaunchKernel(pushKernel,blocks,1,1,128,1,1,0,nullptr,p,nullptr));
    check(cuLaunchKernel(blockKernel,(numBlocks+127)/128,1,1,128,1,1,0,nullptr,a,nullptr));
    if(directBlocks){
      void* c[]={&blockRows,&rowAddresses,&blockValues,&scalarValues};
      check(cuLaunchKernel(convertKernel,(blockRows+127)/128,1,1,128,1,1,0,nullptr,c,nullptr));
      return directBlocks->solve(residual,dx);
    }
    throw std::runtime_error("missing full tangent solver");
  }
