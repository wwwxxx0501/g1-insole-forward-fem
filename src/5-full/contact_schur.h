// Only the contact block of the projected reference tangent changes online.
// LU with pivoting handles the nonsymmetric friction contribution.
extern "C" {
void scipy_dgetrf_(const int*,const int*,double*,const int*,int*,int*);
void scipy_dgetrs_(const char*,const int*,const int*,const double*,const int*,const int*,double*,const int*,int*);
}
struct ContactSchur {
  using Dense=Eigen::MatrixXd;
  struct Entry { int input, output; };
  std::vector<int> inside, skin, piv;
  std::vector<Entry> entries;
  Dense lift, coupling, fixedCorrection, schur, baseSchur;
  std::vector<int> borderSlots;
  Eigen::PartialPivLU<Dense> core;
  int status=0;
  Eigen::SparseLU<Sp> sparse;
  bool useSparse=false;
  void analyzePattern(const Sp& k) { useSparse=true; sparse.analyzePattern(k); }
  template<class Surface,class Basis>
  void prepare(const Sp& stiffness,const Surface& surface,const Basis& basis) {
    std::vector<int> index(stiffness.rows(),-1);
    for(int node:surface) for(auto shape:basis[node])
      for(int j=0;j<3;++j) index[shape.row+j]=0;
    for(int i=0;i<stiffness.rows();++i) {
      if(index[i]<0) inside.push_back(i);
      else {index[i]=skin.size();skin.push_back(i);}
    }
    Dense k=stiffness;
    core.compute(k(inside,inside));
    lift=core.solve(k(inside,skin));
    coupling=k(skin,inside);
    fixedCorrection.noalias()=coupling*lift;
    baseSchur=k(skin,skin)-fixedCorrection;
    schur.resize(skin.size(),skin.size());
    piv.resize(skin.size());
    for(int c:skin) for(Sp::InnerIterator it(stiffness,c);it;++it)
      if(index[it.row()]>=0) entries.push_back({int(&it.value()-stiffness.valuePtr()),
                         int(index[c]*skin.size()+index[it.row()])});
    std::fprintf(stderr,"contact Schur: interior=%zu surface=%zu\n",inside.size(),skin.size());
  }
  void factorContact(const std::vector<int>& slots,const std::vector<double>& delta,int nnz) {
    if(borderSlots.empty()){
      std::vector<int> index(nnz,-1);
      for(const auto& e:entries)index[e.input]=e.output;
      for(int slot:slots){
        if(index.at(slot)<0)throw std::runtime_error("unexpected interior contact");
        borderSlots.push_back(index[slot]);
      }
    }
    schur=baseSchur;
    for(size_t i=0;i<delta.size();++i)schur.data()[borderSlots[i]]+=delta[i];
    const int n=skin.size();
    scipy_dgetrf_(&n,&n,schur.data(),&n,piv.data(),&status);
  }
  void factorize(const Sp& k) {
    if(useSparse){ sparse.factorize(k); return; }
    schur=-fixedCorrection;
    for(auto item:entries) schur.data()[item.output]+=k.valuePtr()[item.input];
    const int n=skin.size();
    scipy_dgetrf_(&n,&n,schur.data(),&n,piv.data(),&status);
  }
  Eigen::ComputationInfo info() const {return useSparse?sparse.info():(status?Eigen::NumericalIssue:Eigen::Success);}
  DV solve(const DV& rhs) const {
    if(useSparse) return sparse.solve(rhs);
    DV inner=core.solve(rhs(inside));
    DV border=rhs(skin)-coupling*inner;
    const int n=skin.size(),nrhs=1;
    const char trans='N'; int error=0;
    scipy_dgetrs_(&trans,&n,&nrhs,schur.data(),&n,piv.data(),border.data(),&n,&error);
    if(error)throw std::runtime_error("contact Schur backward solve");
    DV x(rhs.size());
    x(skin)=border;
    x(inside)=inner-lift*border;
    return x;
  }
};
