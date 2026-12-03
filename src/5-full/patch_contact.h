// Discrete patch virtual work: the force is conjugate to the area-mean displacement.
struct Patch {
  V center=V::Zero();
  double area=0;
  int nearest=-1;
  std::vector<int> members;
  std::vector<Weight> weights;
  Contact contact;
};
std::vector<Patch> patches;
bool linearMaterial=false;
void makePatches() {
  std::map<std::pair<int,int>,int> bins;
  for(int a=0;a<size.top;++a) {
    const V& x=X[surface[a]];
    auto key=std::make_pair(int(std::floor(x.x()/10)),int(std::floor(x.y()/10)));
    int j=bins.emplace(key,int(bins.size())).first->second;
    if(j==int(patches.size())) patches.emplace_back();
    auto& p=patches[j];
    p.members.push_back(a);p.center+=areas[a]*x;p.area+=areas[a];
  }
  for(auto& p:patches){
    p.center/=p.area;
    std::map<int,double> coefficients;
    p.nearest=p.members.front();
    for(int a:p.members) {
      if((X[surface[a]]-p.center).squaredNorm()<(X[surface[p.nearest]]-p.center).squaredNorm())p.nearest=a;
      for(auto w:basis[surface[a]])coefficients[w.row]+=w.w*areas[a]/p.area;
    }
    for(auto [row,w]:coefficients)p.weights.push_back({row,w});
    for(auto u:p.weights)for(auto v:p.weights)
      for(int i=0;i<3;++i)for(int j=0;j<3;++j)projectedK.coeffRef(u.row+i,v.row+j)+=0.;
  }
  projectedK.makeCompressed();
  reducedFactor.analyzePattern(projectedK);
}
void patchResidual(const DV& q,const Pose& pose,const double* history,DV& r){
  for(auto& p:patches){
    V x=p.center;
    for(auto w:p.weights)x+=w.w*q.segment<3>(w.row);
    V anchor=Eigen::Map<const V>(history+3*p.nearest);
    if(anchor.z()>0)anchor.head<2>()-=(pose.R*(X[surface[p.nearest]]-p.center)).head<2>();
    p.contact=pointContact(p.nearest,x,pose,anchor.data());
    double ratio=p.area/areas[p.nearest];
    p.contact.f*=ratio;p.contact.tangent*=ratio;p.contact.slipDerivative*=ratio;
    for(auto w:p.weights)r.segment<3>(w.row)-=w.w*p.contact.f;
  }
}
void patchTangent(Sp& h) const {
  for(const auto& p:patches)if(p.contact.pressure>0){
    M block=p.contact.tangent+p.contact.slipDerivative;
    for(auto u:p.weights)for(auto v:p.weights)
      for(int i=0;i<3;++i)for(int j=0;j<3;++j)
        h.coeffRef(u.row+i,v.row+j)+=u.w*v.w*block(i,j);
  }
}
void finishPatches(Frame& s,const Pose& pose) const{
  s.force.setZero();s.moment.setZero();
  for(const auto& p:patches) for(int a:p.members){
    auto& out=s.contacts[a];out=p.contact;
    int i=surface[a];V x=X[i]+s.u[i];
    out.f*=areas[a]/p.area;out.gap=(pose.R*x+pose.p).z();
    if(out.anchor.z()>0)out.anchor.head<2>()+=(pose.R*(X[i]-p.center)).head<2>();
    s.force+=out.f;s.moment+=x.cross(out.f);
  }
}
