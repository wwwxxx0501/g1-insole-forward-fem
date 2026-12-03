// Update a local material model using exact full-grid evaluations. Contact is
// reevaluated pointwise in every inner step. Return only a true equilibrium.
DV lastMaterialQ, lastDefect;
Eigen::MatrixXd materialSteps, materialChanges;
int materialCount=0;
void addMaterialObservation(const DV& q,const DV& h){
  constexpr int cap=6;
  if(lastMaterialQ.size()!=q.size()){
    materialSteps.resize(q.size(),cap);materialChanges.resize(q.size(),cap);materialCount=0;
  }else{
    DV step=q-lastMaterialQ;double length=step.norm();
    if(step.lpNorm<Eigen::Infinity>()>2.)materialCount=0;
    else if(length>1e-5){
      if(materialCount==cap){
        materialSteps.leftCols(cap-1)=materialSteps.rightCols(cap-1).eval();
        materialChanges.leftCols(cap-1)=materialChanges.rightCols(cap-1).eval();--materialCount;
      }
      materialSteps.col(materialCount)=step/length;
      materialChanges.col(materialCount)=(h-lastDefect)/length;
      ++materialCount;
    }else return;
  }
  lastMaterialQ=q;lastDefect=h;
}
DV defectCoordinates(Frame& s,DV q,const Pose& pose,const double* hist){
  DV r,material(q.size()),trial;
  gpu->mixedActive=false;
  s.residual=reducedBalance(s,q,pose,hist,r);
  for(int outer=0;outer<20 && s.residual>tol;++outer){
    if(!std::isfinite(s.residual))throw SolveFailure("inadmissible material anchor");
    gpu->readMaterial(material.data());
    const DV h=material-projectedK*q;
    addMaterialObservation(q,h);
    const auto S=materialSteps.leftCols(materialCount),Y=materialChanges.leftCols(materialCount);
    Eigen::MatrixXd gram=S.transpose()*S;
    gram.diagonal().array()+=1e-4;
    Eigen::LDLT<Eigen::MatrixXd> fitGram(gram);
    const DV anchor=q;
    const double old=r.norm(),start=s.residual;
    DV modelR=r,proposal=q;
    for(int it=0;it<8;++it){
      gpu->updateContactValues();
      reducedFactor.factorContact(gpu->tangentSlot,gpu->contactMatrix,projectedK.nonZeros());
      if(reducedFactor.info()!=Eigen::Success)throw SolveFailure("defect contact factor");
      DV dx=reducedFactor.solve(-modelR);
      if(materialCount){
        Eigen::MatrixXd Z(q.size(),materialCount);
        for(int j=0;j<materialCount;++j) Z.col(j)=reducedFactor.solve(Y.col(j));
        Eigen::MatrixXd small=gram+S.transpose()*Z;
        dx.noalias()-=Z*small.colPivHouseholderQr().solve(S.transpose()*dx).eval();
      }
      double before=modelR.norm();bool advanced=false;
      for(int line=0;line<5;++line){
        DV attempt=proposal+std::ldexp(1.,-line)*dx;
        trial=h+projectedK*attempt;
        if(materialCount)trial.noalias()+=Y*fitGram.solve(S.transpose()*(attempt-anchor));
        gpu->contactResidual(attempt.data(),multiplierSlope,kn,kt,mu,cn,trial.data());
        if(trial.norm()<before){
          proposal.swap(attempt);modelR.swap(trial);advanced=true;break;
        }
      }
      if(!advanced || modelR.lpNorm<Eigen::Infinity>()<std::max(.25*tol,.08*start))break;
    }
    DV delta=proposal-anchor;
    bool accepted=false;
    for(int line=0;line<5;++line){
      DV next=anchor+std::ldexp(1.,-line)*delta;
      s.residual=reducedBalance(s,next,pose,hist,trial);
      if(std::isfinite(s.residual) && (s.residual<=tol || trial.norm()<old)){
        q.swap(next);r.swap(trial);accepted=true;break;
      }
    }
    if(!accepted)throw SolveFailure("material surrogate needs original Newton");
    ++linearizations;s.iterations=outer+1;
  }
  if(!(s.residual<=tol))throw SolveFailure("material defect did not converge");
  return q;
}
