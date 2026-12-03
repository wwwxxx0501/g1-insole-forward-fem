// Unit-modulus strain energies on an archived full log-law displacement field.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

extern "C" int log_layer_energy(int nt, const int *cells, const int *material,
                                const double *volume, const double *inverse,
                                const float *u, double nu, double *result) {
  using M = Eigen::Matrix3d;
  using V = Eigen::Vector3d;
  using RowM = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
  const double shear = .5 / (1. + nu), lambda = nu / ((1. + nu) * (1. - 2. * nu));
  double silicone = 0., film = 0., minJ = 1.;
  int invalid = 0;
#pragma omp parallel for reduction(+:silicone,film) reduction(min:minJ) reduction(|:invalid)
  for (int i = 0; i < nt; ++i) {
    const int *v = cells + 4 * i;
    V u0 = Eigen::Map<const Eigen::Vector3f>(u + 3 * v[0]).cast<double>();
    M du;
    for (int j = 0; j < 3; ++j)
      du.col(j) = Eigen::Map<const Eigen::Vector3f>(u + 3 * v[j + 1]).cast<double>() - u0;
    M f = M::Identity() + du * Eigen::Map<const RowM>(inverse + 9 * i);
    double det = f.determinant();
    if (!(det > 0.) || (material[i] != 0 && material[i] != 1)) {
      invalid = 1;
      continue;
    }
    minJ = std::min(minJ, det);
    double j = std::log(det);
    double energy = volume[i] * (.5 * shear * (f.squaredNorm() - 3.) - shear*j + .5*lambda*j*j);
    if (material[i] == 0) silicone += energy;
    else film += energy;
  }
  result[0] = silicone;
  result[1] = film;
  result[2] = minJ;
  return invalid;
}
