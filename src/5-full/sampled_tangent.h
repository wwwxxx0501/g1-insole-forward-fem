// Approximate only the Newton matrix. Every accepted trial evaluates all cells.
struct MaterialSample {
  int layer;
  double volume;
  std::vector<int> rows;
  std::vector<V> gradients;
};
std::vector<MaterialSample> materialSamples;
Eigen::MatrixXd sampledBase, sampledLU;
std::vector<int> sampledPivots;
void prepareSamples(int target) {
  for(size_t layer=0;layer<shear.size();++layer) {
    double total=0.;
    for(const auto& cell:cells)if(cell.layer==int(layer)) total+=cell.volume;
    if(total<=0.)continue;
    const int count=std::max(16,int(std::round(double(target)*
        std::count_if(cells.begin(),cells.end(),[&](const auto& t){return t.layer==int(layer);})/cells.size())));
    const double bucket=total/count;
    double cumulative=0.; int next=0;
    for(const auto& cell:cells) {
      if(cell.layer!=int(layer))continue;
      cumulative+=cell.volume;
      int hits=0;
      while(next<count && (next+.5)*bucket<=cumulative){ ++next; ++hits; }
      if(!hits)continue;
      MaterialSample sample;
      sample.layer=layer;sample.volume=bucket*hits;
      std::map<int,V> grad;
      for(int a=0;a<4;++a) for(const auto& shape:basis[cell.v[a]]){
        auto slot=grad.emplace(shape.row,V::Zero()).first;
        slot->second+=shape.w*cell.grad.col(a);
      }
      for(const auto& kv:grad) if(kv.second.squaredNorm()>1e-24){
        sample.rows.push_back(kv.first);sample.gradients.push_back(kv.second);
      }
      materialSamples.push_back(std::move(sample));
    }
  }
  sampledPivots.resize(P.cols());
}
void updateSampledMaterial(const DV& q) {
  sampledBase=Eigen::MatrixXd(projectedK);
  std::vector<V> pushed;
  for(const auto& s:materialSamples){
    M F=M::Identity();
    for(size_t a=0;a<s.rows.size();++a)
      F.noalias()+=q.segment<3>(s.rows[a])*s.gradients[a].transpose();
    double J=F.determinant();
    if(!(J>1e-8))throw SolveFailure("sampled tangent outside material domain");
    double mu=shear[s.layer],lambda=bulk[s.layer]-2.*mu/3.;
    const double l=s.volume*lambda,m=s.volume*mu,c=s.volume*(mu-lambda*std::log(J));
    const M invT=F.inverse().transpose();
    pushed.resize(s.rows.size());
    for(size_t a=0;a<pushed.size();++a)pushed[a]=invT*s.gradients[a];
    for(size_t a=0;a<s.rows.size();++a)for(size_t b=0;b<=a;++b){
      M delta=l*(pushed[a]*pushed[b].transpose()-s.gradients[a]*s.gradients[b].transpose())
              +c*pushed[b]*pushed[a].transpose()-m*s.gradients[b]*s.gradients[a].transpose();
      sampledBase.block<3,3>(s.rows[a],s.rows[b])+=delta;
      if(a!=b)sampledBase.block<3,3>(s.rows[b],s.rows[a])+=delta.transpose();
    }
  }
}
DV sampledCoordinates(Frame& s,DV q,const Pose& pose,const double* hist,int count) {
  if(materialSamples.empty())prepareSamples(count);
  DV r,trial; s.residual=reducedBalance(s,q,pose,hist,r);
  if(!std::isfinite(s.residual))throw SolveFailure("invalid sampled tangent start");
  const int n=q.size(), one=1; int status=0; const char trans='N';
  int age=0;bool refresh=true, update=true;
  for(int it=0;it<maxIterations && s.residual>tol;++it){
    if(update){updateSampledMaterial(q);refresh=true;update=false;}
    if(refresh){
      gpu->updateContactValues(); sampledLU=sampledBase;
      for(size_t k=0;k<gpu->tangentSlot.size();++k){
        const int slot=gpu->tangentSlot[k];
        sampledLU.data()[sampleDenseSlots[k]]+=gpu->contactMatrix[k];
      }
      scipy_dgetrf_(&n,&n,sampledLU.data(),&n,sampledPivots.data(),&status);
      if(status)throw SolveFailure("sampled projected factorization failed");
      refresh=false; age=0;
    }
    DV dx=-r;
    scipy_dgetrs_(&trans,&n,&one,sampledLU.data(),&n,sampledPivots.data(),dx.data(),&n,&status);
    if(status || !dx.allFinite())throw SolveFailure("sampled projected direction failed");
    const double previous=r.norm();bool accepted=false;
    for(int k=0;k<5;++k){
      DV next=q+std::ldexp(1.,-k)*dx;
      const double balance=reducedBalance(s,next,pose,hist,trial);
      if(std::isfinite(balance) && (balance<=tol || trial.norm()<previous)){
        q.swap(next);r.swap(trial);s.residual=balance;accepted=true;break;
      }
    }
    if(!accepted){
      if(!age)throw SolveFailure("sampled projected step failed");
      s.residual=reducedBalance(s,q,pose,hist,r);
      update=true;continue;
    }
    ++age;++linearizations;s.iterations=it+1;
    refresh=(age>=5 || r.norm()>.32*previous);
    update=(age>=4 && r.norm()>.72*previous);
  }
  if(!(s.residual<=tol))throw SolveFailure("sampled projected residual failed");
  return q;
}
std::vector<int> sampleDenseSlots;
void prepareSampleSlots() {
  if(!sampleDenseSlots.empty())return;
  std::vector<int> slots(projectedK.nonZeros());
  for(int c=0;c<projectedK.cols();++c)
    for(int k=projectedK.outerIndexPtr()[c];k<projectedK.outerIndexPtr()[c+1];++k)
      slots[k]=projectedK.rows()*c+projectedK.innerIndexPtr()[k];
  for(int k:gpu->tangentSlot)sampleDenseSlots.push_back(slots[k]);
}
