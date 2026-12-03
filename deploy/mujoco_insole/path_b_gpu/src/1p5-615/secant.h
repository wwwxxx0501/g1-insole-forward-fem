// Multisecant corrections for the exact projected residual. If the fast route
// cannot decrease it, restart the archived solver from its original warm start.
DV acceleratedCoordinates(Frame& s, DV q, const Pose& pose, const double* hist) {
  constexpr int memory = 8;
  Eigen::MatrixXd steps(q.size(), memory), changes(q.size(), memory);
  DV r;
  int count = 0;
  s.residual = reducedBalance(s, q, pose, hist, r);
  int age = 0;
  bool refresh = true;
  for (int it = 0; it < maxIterations && s.residual > tol; ++it) {
    if (!std::isfinite(s.residual)) throw SolveFailure("nonfinite accelerated residual");
    if (refresh) {
      Stopwatch timer(tangentTime);
      Sp tangent = projectedK;
      gpu->addContactTangent(tangent);
      { Stopwatch factorTimer(factorTime); reducedFactor.factorize(tangent); }
      if (reducedFactor.info()!=Eigen::Success) throw SolveFailure("accelerated factorization");
      count = age = 0;
      refresh = false;
    }
    DV rhs = -r, dx = DV::Zero(q.size());
    if (count) {
      const auto Y = changes.leftCols(count);
      DV coeff = Y.colPivHouseholderQr().solve(r);
      rhs.noalias() += Y * coeff;
      dx.noalias() -= steps.leftCols(count) * coeff;
    }
    { Stopwatch timer(triangularTime); dx += reducedFactor.solve(rhs); }
    const double old = r.norm();
    DV trialR, trialQ;
    double alpha = 1, next = 0;
    bool accepted = false;
    for (int line = 0; line < 6; ++line, alpha *= .5) {
      trialQ = q + alpha * dx;
      next = reducedBalance(s, trialQ, pose, hist, trialR);
      if (std::isfinite(next) && (next <= tol || trialR.norm() < old)) {
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      if (!age) throw SolveFailure("accelerated search needs original Newton");
      s.residual = reducedBalance(s,q,pose,hist,r);
      refresh = true;
      continue;
    }
    if (count == memory) {
      steps.leftCols(memory-1) = steps.rightCols(memory-1).eval();
      changes.leftCols(memory-1) = changes.rightCols(memory-1).eval();
      --count;
    }
    steps.col(count) = trialQ-q;
    changes.col(count) = trialR-r;
    ++count;
    ++age;
    refresh = (age >= 16 || (age >= 3 && trialR.norm() > .93 * old));
    q.swap(trialQ);
    r.swap(trialR);
    s.residual = next;
    s.iterations = it+1;
    ++linearizations;
  }
  if (!(s.residual <= tol)) throw SolveFailure("accelerated tolerance");
  return q;
}
