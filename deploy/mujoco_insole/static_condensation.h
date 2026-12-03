// Offline spherical indentation. Factor the exterior reference tangent once,
// then eliminate every exterior DOF from each Newton search direction. The
// exterior RHS always contains the current nonlinear residual of the full mesh.
#pragma once
#include <Eigen/PardisoSupport>
#include <algorithm>
#include <mkl.h>
#include <vector>

class SphereCondensation {
  using Sp = Eigen::SparseMatrix<double>;
  using Trip = Eigen::Triplet<double>;
  using Vec = Eigen::VectorXd;
  using Mat = Eigen::MatrixXd;
  Eigen::PardisoLDLT<Sp> exterior, interior;
  Sp coupling, local;
  std::vector<int> inner, outer, boundary, localSlot, fullSlot;
  Vec fixedPart;
  bool patterned = false;

  // Intel oneMKL PARDISO iparm[35]=1 returns the explicit Schur matrix
  // of the selected interface variables during factorization.
  Mat boundaryCorrection(const Sp &K, const std::vector<int> &no) const {
    std::vector<int> b(K.rows(), -1), map(K.rows(), -1), selected, ia, ja;
    std::vector<double> values;
    for (size_t k = 0; k < boundary.size(); ++k)
      b[inner[boundary[k]]] = k;
    for (int k = 0; k < K.rows(); ++k)
      if (no[k] >= 0 || b[k] >= 0) {
        map[k] = selected.size();
        selected.push_back(b[k] >= 0);
      }
    Mat bb = Mat::Zero(boundary.size(), boundary.size());
    for (int j = 0; j < K.outerSize(); ++j)
      if (map[j] >= 0) {
        ia.push_back(values.size());
        for (Sp::InnerIterator v(K, j); v; ++v) {
          int i = v.row();
          if (i >= j && map[i] >= 0) {
            ja.push_back(map[i]);
            values.push_back(v.value());
            if (b[i] >= 0 && b[j] >= 0)
              bb(b[i], b[j]) = bb(b[j], b[i]) = v.value();
          }
        }
      }
    ia.push_back(values.size());
    int n = selected.size(), type = 2, one = 1, phase = 12, msg = 0, error = 0;
    int iparm[64] = {};
    void *handles[64] = {};
    pardisoinit(handles, &type, iparm);
    iparm[34] = 1;
    iparm[35] = 1;
    Mat schur(boundary.size(), boundary.size());
    double ignored = 0;
    pardiso(handles, &one, &one, &type, &phase, &n, values.data(), ia.data(),
            ja.data(), selected.data(), &one, iparm, &msg, &ignored,
            schur.data(), &error);
    bool ok = error == 0;
    phase = -1;
    pardiso(handles, &one, &one, &type, &phase, &n, values.data(), ia.data(),
            ja.data(), selected.data(), &one, iparm, &msg, &ignored,
            schur.data(), &error);
    if (!ok)
      return {};
    return bb - schur;
  }

public:
  Eigen::Vector2d center;
  std::vector<int> elements;
  template <class Points, class Cells>
  bool prepare(const Sp &K, const Points &x, const std::vector<int> &dof,
               const Cells &cells, const Eigen::Vector2d &xy) {
    center = xy;
    const int n = K.rows();
    std::vector<int> ni(n, -1), no(n, -1);
    constexpr double radius = 10.; // preconditioner only, in millimetres
    for (size_t j = 0; j < x.size(); ++j) {
      if (dof[j] < 0)
        continue;
      bool inside =
          (x[j].template head<2>() - xy).squaredNorm() <= radius * radius;
      auto &ids = inside ? inner : outer;
      auto &lut = inside ? ni : no;
      for (int k = 0; k < 3; ++k) {
        lut[dof[j] + k] = ids.size();
        ids.push_back(dof[j] + k);
      }
    }
    if (inner.empty() || outer.empty())
      return false;
    for (size_t k = 0; k < cells.size(); ++k) {
      for (int v : cells[k].v)
        if (dof[v] >= 0 && ni[dof[v]] >= 0) {
          elements.push_back(static_cast<int>(k));
          break;
        }
    }
    std::vector<Trip> oo, ii, oi;
    std::vector<bool> touches(inner.size(), false);
    for (int j = 0; j < K.outerSize(); ++j)
      for (Sp::InnerIterator v(K, j); v; ++v) {
        int i = v.row();
        if (ni[i] >= 0 && ni[j] >= 0)
          ii.emplace_back(ni[i], ni[j], 0.);
        if (no[i] >= 0 && no[j] >= 0)
          oo.emplace_back(no[i], no[j], v.value());
        if (no[i] >= 0 && ni[j] >= 0 && v.value() != 0.) {
          oi.emplace_back(no[i], ni[j], v.value());
          touches[ni[j]] = true;
        }
      }
    for (size_t j = 0; j < touches.size(); ++j)
      if (touches[j])
        boundary.push_back(j);
    coupling.resize(outer.size(), inner.size());
    coupling.setFromTriplets(oi.begin(), oi.end());
    Sp exteriorK(outer.size(), outer.size());
    exteriorK.setFromTriplets(oo.begin(), oo.end());
    std::vector<Trip>().swap(oo);
    Mat schur = boundaryCorrection(K, no);
    if (schur.size() == 0 || !schur.allFinite())
      return false;
    exterior.compute(exteriorK);
    if (exterior.info() != Eigen::Success)
      return false;
    Vec probe(boundary.size());
    Vec scattered = Vec::Zero(inner.size());
    for (size_t j = 0; j < boundary.size(); ++j) {
      probe[j] = std::cos(.3 * j);
      scattered[boundary[j]] = probe[j];
    }
    Vec check =
        coupling.transpose() * exterior.solve((coupling * scattered).eval());
    Vec exact = schur * probe;
    for (size_t j = 0; j < boundary.size(); ++j)
      if (std::abs(check[boundary[j]] - exact[j]) > 1e-8 * (1 + exact.norm()))
        return false;
    for (size_t j = 0; j < boundary.size(); ++j)
      for (size_t i = 0; i < boundary.size(); ++i)
        ii.emplace_back(boundary[i], boundary[j],
                        -.5 * (schur(i, j) + schur(j, i)));
    local.resize(inner.size(), inner.size());
    local.setFromTriplets(ii.begin(), ii.end());
    fixedPart = Eigen::Map<const Vec>(local.valuePtr(), local.nonZeros());
    for (int j : inner)
      for (int k = K.outerIndexPtr()[j]; k < K.outerIndexPtr()[j + 1]; ++k) {
        int i = ni[K.innerIndexPtr()[k]];
        if (i >= 0) {
          int col = ni[j];
          const int *at = std::lower_bound(
              local.innerIndexPtr() + local.outerIndexPtr()[col],
              local.innerIndexPtr() + local.outerIndexPtr()[col + 1], i);
          localSlot.push_back(static_cast<int>(at - local.innerIndexPtr()));
          fullSlot.push_back(k);
        }
      }
    return true;
  }
  Vec solve(const Sp &H, const Vec &b) {
    Eigen::Map<Vec>(local.valuePtr(), local.nonZeros()) = fixedPart;
    for (size_t k = 0; k < localSlot.size(); ++k)
      local.valuePtr()[localSlot[k]] += H.valuePtr()[fullSlot[k]];
    if (!patterned) {
      interior.analyzePattern(local);
      patterned = true;
    }
    interior.factorize(local);
    if (interior.info() != Eigen::Success)
      return {};
    Vec bi(inner.size()), bo(outer.size());
    for (size_t j = 0; j < inner.size(); ++j)
      bi[j] = b[inner[j]];
    for (size_t j = 0; j < outer.size(); ++j)
      bo[j] = b[outer[j]];
    Vec extension = exterior.solve(bo);
    Vec di = interior.solve((bi - coupling.transpose() * extension).eval());
    Vec de = exterior.solve((bo - coupling * di).eval());
    Vec out(b.size());
    for (size_t j = 0; j < inner.size(); ++j)
      out[inner[j]] = di[j];
    for (size_t j = 0; j < outer.size(); ++j)
      out[outer[j]] = de[j];
    return out;
  }
};
