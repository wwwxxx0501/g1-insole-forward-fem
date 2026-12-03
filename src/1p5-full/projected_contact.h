  struct Reduction { CUdeviceptr offset{},index{},weight{},out{}; int num=0,stride=0; };
  Reduction residualSum,tangentSum;
  int ntop=0;
  CUdeviceptr surfaceNode{},surfaceX{},surfaceArea{},surfaceForce{},surfaceJac{},surfacePose{},
    surfaceHistory{},surfaceVelocity{},surfaceDual{};
  CUfunction surfaceKernel{},sumKernel{};
  std::vector<int> tangentSlot;
  std::vector<double> contactMatrix,contactForce;
  void prepareReduction(Reduction& r,const std::vector<std::vector<std::pair<int,double>>>& bins,int stride) {
    std::vector<int> off{0},ix; std::vector<double>w;
    for(const auto& bin:bins){for(auto [i,weight]:bin){ix.push_back(i);w.push_back(weight);} off.push_back(ix.size());}
    r.offset=upload(off);r.index=upload(ix);r.weight=upload(w);r.num=bins.size();r.stride=stride;
    r.out=allocate(size_t(stride)*bins.size()*sizeof(double));
  }
  template<class Nodes,class Points,class Basis,class Sparse> void prepareSurface(
      const Nodes& surface,const Points& X,const std::vector<double>& areas,const Basis& basis,const Sparse& K) {
    ntop=surface.size();
    std::vector<double> xx;
    std::vector<std::vector<std::pair<int,double>>> weights(nq/3),pairs;
    std::map<std::pair<int,int>,int> pairIndex;
    for(int a=0;a<ntop;++a) {
      int i=surface[a];
      for(int k=0;k<3;++k)xx.push_back(X[i][k]);
      for(auto u:basis[i]){
        weights[u.row/3].emplace_back(a,u.w);
        for(auto v:basis[i]){
          auto [it,added]=pairIndex.emplace(std::make_pair(u.row,v.row),pairs.size());
          if(added){
            pairs.emplace_back();
            for(int b=0;b<3;++b)for(int c=0;c<3;++c){
              int col=v.row+c,row=u.row+b;
              auto first=K.innerIndexPtr()+K.outerIndexPtr()[col],last=K.innerIndexPtr()+K.outerIndexPtr()[col+1];
              auto found=std::lower_bound(first,last,row);
              if(found==last||*found!=row)throw std::runtime_error("missing surface tangent slot");
              tangentSlot.push_back(found-K.innerIndexPtr());
            }
          }
          pairs[it->second].emplace_back(a,u.w*v.w);
        }
      }
    }
    prepareReduction(residualSum,weights,3);prepareReduction(tangentSum,pairs,9);
    surfaceNode=upload(surface);surfaceX=upload(xx);surfaceArea=upload(areas);
    surfaceForce=allocate(3ULL*ntop*8);surfaceJac=allocate(9ULL*ntop*8);
    surfacePose=allocate(12*8);surfaceHistory=allocate(3ULL*ntop*8);
    surfaceVelocity=allocate(ntop*8);surfaceDual=allocate(ntop*8);
    contactMatrix.resize(tangentSlot.size());contactForce.resize(nq);
    check(cuModuleGetFunction(&surfaceKernel,mod,"surfaceLaw"));
    check(cuModuleGetFunction(&sumKernel,mod,"surfaceSum"));
  }
  template<class Pose> void contactState(const Pose& pose,const double* history,const double* speed,const double* dual) {
    check(cuCtxSetCurrent(ctx));double rigid[12];
    for(int i=0;i<3;++i){rigid[9+i]=pose.p[i];for(int j=0;j<3;++j)rigid[3*i+j]=pose.R(i,j);}
    check(cuMemcpyHtoD(surfacePose,rigid,sizeof(rigid)));
    check(cuMemcpyHtoD(surfaceHistory,history,ntop*3ULL*8));
    check(cuMemcpyHtoD(surfaceVelocity,speed,ntop*8));check(cuMemcpyHtoD(surfaceDual,dual,ntop*8));
  }
  void reduceSurface(Reduction& r,CUdeviceptr data,double* host){
    void* p[]={&r.stride,&r.offset,&r.index,&r.weight,&data,&r.out};
    check(cuLaunchKernel(sumKernel,r.num*r.stride,1,1,128,1,1,0,nullptr,p,nullptr));
    check(cuMemcpyDtoH(host,r.out,size_t(r.num)*r.stride*sizeof(double)));
  }
  void contactResidual(const double* q,double slope,double kn,double kt,double mu,double cn,double* r){
    check(cuCtxSetCurrent(ctx));check(cuMemcpyHtoD(coordinates,q,nq*8));
    void* p[]={&ntop,&surfaceNode,&surfaceX,&surfaceArea,&basisOffset,&basisIndex,&basisWeight,&coordinates,
      &surfacePose,&surfaceHistory,&surfaceVelocity,&surfaceDual,&slope,&kn,&kt,&mu,&cn,&surfaceForce,&surfaceJac};
    check(cuLaunchKernel(surfaceKernel,(ntop+127)/128,1,1,128,1,1,0,nullptr,p,nullptr));
    reduceSurface(residualSum,surfaceForce,contactForce.data());
    for(int j=0;j<nq;++j)r[j]-=contactForce[j];
  }
  template<class Sparse> void addContactTangent(Sparse& h){
    reduceSurface(tangentSum,surfaceJac,contactMatrix.data());
    for(size_t k=0;k<tangentSlot.size();++k) h.valuePtr()[tangentSlot[k]]+=contactMatrix[k];
  }
