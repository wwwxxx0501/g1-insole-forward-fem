// MPa, reference-volume energy. Keep in sync with magnetic_skin/constitutive.py
// and mechanics.py::_patch_response_batch.
#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>

namespace insole {
using Mat = Eigen::Matrix3d;
using Vec = Eigen::Vector3d;

inline Mat pk1(const Mat &f, const Mat &cof, double j, double mu, double bulk,
               bool stable) {
  const double lam = bulk - 2 * mu / 3;
  if (!stable)
    return mu * f + ((lam * std::log(j) - mu) / j) * cof;
  const double mh = 4 * mu / 3, lh = lam + 5 * mu / 6;
  return mh * (1 - 1 / (1 + f.squaredNorm())) * f +
         (lh * (j - 1) - .75 * mh) * cof;
}

inline void patch_pk1(int count, const Mat *f, const Mat *cof, const double *j,
                      const double *volume, double mu, double bulk, bool stable,
                      Mat *p) {
  if (count == 1) {
    p[0] = pk1(f[0], cof[0], j[0], mu, bulk, stable);
    return;
  }
  double total = 0, vj = 0, va = 0, a[6];
  for (int k = 0; k < count; ++k) {
    total += volume[k];
    vj += volume[k] * j[k];
  }
  const double jb = vj / total;
  for (int k = 0; k < count; ++k) {
    double s = std::cbrt(jb / j[k]);
    p[k] = s * pk1(s * f[k], (s * s) * cof[k], jb, mu, bulk, stable);
    a[k] = p[k].cwiseProduct(f[k]).sum() / 3;
    va += volume[k] * a[k];
  }
  for (int k = 0; k < count; ++k)
    p[k] += (va / vj - a[k] / j[k]) * cof[k];
}

// Both laws have the same infinitesimal Lamé moduli. F-bar replaces the
// local trace with its volume-weighted patch average at the reference state.
inline Mat reference_deviatoric(const Vec &g, const Vec &h, double mu) {
  return mu * (g.dot(h) * Mat::Identity() + h * g.transpose() -
               (2. / 3) * g * h.transpose());
}
inline Mat reference_volume(const Vec &g, const Vec &h, double bulk,
                            double volume) {
  return (bulk / volume) * g * h.transpose();
}

struct Tet {
  int v[4], layer;
  double volume;
  Eigen::Matrix<double, 3, 4> grad;
};

template <class Add>
inline void assemble_reference_patch(const Tet *tets, int group, double mu,
                                     double bulk, Add add) {
  int ids[24], count = 0;
  Vec H[24];
  double vol = 0;

  for (int k = 0; k < group; ++k) {
    auto &t = tets[k];
    vol += t.volume;
    if (t.layer != tets[0].layer)
      throw std::runtime_error("mixed material group");
    for (int i = 0; i < 4; ++i) {
      Vec g = t.grad.col(i);
      int loc = 0;
      while (loc < count && ids[loc] != t.v[i])
        ++loc;
      if (loc == count) {
        ids[count] = t.v[i];
        H[count++] = Vec::Zero();
      }
      H[loc] += t.volume * g;
      for (int j = 0; j < 4; ++j) {
        Vec h = t.grad.col(j);
        add(t.v[i], t.v[j], t.volume * insole::reference_deviatoric(g, h, mu));
      }
    }
  }
  for (int i = 0; i < count; ++i)
    for (int j = 0; j < count; ++j)
      add(ids[i], ids[j], insole::reference_volume(H[i], H[j], bulk, vol));
}
} // namespace insole
