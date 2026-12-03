// stdin rows: group-sized batch preceded by count, law, mu, bulk, then
// reference volumes and row-major F. --tangent checks the reference stiffness.
#include "constitutive.h"
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

using namespace insole;
Mat cofactor(const Mat &f) {
  Mat c;
  for (int i = 0; i < 3; ++i)
    c.col(i) = f.col((i + 1) % 3).cross(f.col((i + 2) % 3));
  return c;
}
double tangent_error(int count, bool stable) {
  // Six tetrahedra around the 0--7 diagonal. Distort the reference brick so
  // reference volumes differ, and use all 24 DOFs for nonaffine directions.
  Vec x[8];
  for (int i = 0; i < 8; ++i)
    x[i] = Vec(i & 1, (i >> 1) & 1, (i >> 2) & 1);
  x[7] += Vec(.09, -.16, .12);
  int ids[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                   {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
  Eigen::Matrix<double, 3, 4> grad[6];
  double v[6], total = 0, mu = .12, bulk = 2.4;
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(24, 24);
  Tet tets[6];
  for (int k = 0; k < count; ++k) {
    Mat dm;
    for (int j = 1; j < 4; ++j)
      dm.col(j - 1) = x[ids[k][j]] - x[ids[k][0]];
    v[k] = std::abs(dm.determinant()) / 6;
    total += v[k];
    grad[k].rightCols<3>() = dm.inverse().transpose();
    grad[k].col(0) = -grad[k].rightCols<3>().rowwise().sum();
    for (int a = 0; a < 4; ++a)
      tets[k].v[a] = ids[k][a];
    tets[k].grad = grad[k];
    tets[k].layer = 0;
    tets[k].volume = v[k];
  }
  assemble_reference_patch(tets, count, mu, bulk,
                           [&](int a, int b, const Mat &block) {
                             K.block<3, 3>(3 * a, 3 * b) += block;
                           });
  auto residual = [&](const Eigen::VectorXd &u) {
    Mat f[6], c[6], p[6];
    double j[6];
    for (int k = 0; k < count; ++k) {
      f[k].setIdentity();
      for (int a = 0; a < 4; ++a)
        f[k] += u.segment<3>(3 * ids[k][a]) * grad[k].col(a).transpose();
      c[k] = cofactor(f[k]);
      j[k] = f[k].determinant();
    }
    patch_pk1(count, f, c, j, v, mu, bulk, stable, p);
    Eigen::VectorXd r = Eigen::VectorXd::Zero(24);
    for (int k = 0; k < count; ++k)
      for (int a = 0; a < 4; ++a)
        r.segment<3>(3 * ids[k][a]) += v[k] * p[k] * grad[k].col(a);
    return r;
  };
  double worst = 0;
  std::mt19937 gen(19);
  std::normal_distribution<double> normal;
  for (int i = 0; i < 12; ++i) {
    Eigen::VectorXd d(24);
    for (int k = 0; k < 24; ++k)
      d[k] = normal(gen);
    d.normalize();
    const double eps = 1e-6;
    Eigen::VectorXd fd = (residual(eps * d) - residual(-eps * d)) / (2 * eps);
    worst = std::max(worst, (K * d - fd).norm() / fd.norm());
  }
  return worst;
}
int main(int argc, char **argv) {
  std::cout << std::setprecision(17);
  if (argc == 2 && std::string(argv[1]) == "--tangent") {
    for (bool stable : {false, true})
      for (int count : {1, 6})
        std::cout << tangent_error(count, stable) << ' ';
    return 0;
  }
  int n, stable;
  double mu, bulk;
  while (std::cin >> n >> stable >> mu >> bulk) {
    if (n != 1 && n != 6)
      return 2;
    Mat f[6], c[6], p[6];
    double vol[6], j[6];
    for (int k = 0; k < n; ++k) {
      if (!(std::cin >> vol[k]))
        return 2;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          if (!(std::cin >> f[k](a, b)))
            return 2;
      c[k] = cofactor(f[k]);
      j[k] = f[k].determinant();
    }
    patch_pk1(n, f, c, j, vol, mu, bulk, stable, p);
    for (int k = 0; k < n; ++k) {
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          std::cout << p[k](a, b) << ' ';
      std::cout << '\n';
    }
  }
}
