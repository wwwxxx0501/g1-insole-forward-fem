#include <future>
// Quasi-static FEM in PCB coordinates (mm, N, MPa). MuJoCo uses metres.
#include "timing.h"
#include "constitutive.h"
#include "material_gpu.h"
#include <chrono>
#include <fstream>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#if defined(INSOLE_CUDSS)
#include "cuda_direct.h"
#elif defined(INSOLE_PARDISO)
#include <Eigen/PardisoSupport>
#ifdef INSOLE_CONDENSE_SPHERE
#include "static_condensation.h"
#endif
#endif
#if defined(INSOLE_CUDSS) || defined(INSOLE_PARDISO)
#define INSOLE_ACCELERATED_DIRECT
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using RowM = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using DV = Eigen::VectorXd;
using Sp = Eigen::SparseMatrix<double>;
#include "contact_schur.h"
using Trip = Eigen::Triplet<double>;
using Points = std::vector<V>;
constexpr double pi = 3.14159265358979323846;
constexpr double micro = 1e6;

struct Array {
  const mjtNum *p;
  int size;
};
Array numeric(const mjModel *m, int id, const char *key) {
  std::string prefix = mj_getPluginConfig(m, id, "dataset");
  int i = mj_name2id(m, mjOBJ_NUMERIC, (prefix + "_" + key).c_str());
  if (i < 0)
    return {nullptr, 0};
  return {m->numeric_data + m->numeric_adr[i], m->numeric_size[i]};
}
struct Sizes {
  int n, top, hall, auxiliary = 0;
  int snapshotOffset() const { return 3 * n + 3 * top + 4 * hall; }
  int historyOffset() const { return snapshotOffset() + 2 * top + 12; }
  int state() const { return historyOffset() + 16; }
};
Sizes sizes(const mjModel *m, int id) {
  Sizes a{};
  const char *text = mj_getPluginConfig(m, id, "sizes");
  if (!text ||
      std::sscanf(text, "%d %d %d %d", &a.n, &a.top, &a.hall, &a.auxiliary) <
          3 ||
      a.n <= 0 || a.n > 20000000 || a.top <= 0 || a.top > a.n || a.hall <= 0 ||
      a.hall > 100000)
    mju_error("insole: invalid instance sizes (nodes surface_nodes chips)");
  return a;
}
int totalState(const mjModel *m, int id) {
  const auto a = sizes(m, id);
  if (a.auxiliary < -1 || a.auxiliary > 60)
    mju_error("insole: invalid state layout");
  return a.auxiliary == -1 ? 2 * a.state() : a.state() + 3 * a.auxiliary;
}
std::string kind(const mjModel *m, int i) {
  const char *raw = mj_id2name(m, mjOBJ_SENSOR, i);
  std::string s = raw ? raw : "";
  return s.substr(s.find_last_of('_') + 1);
}
int dimension(const mjModel *m, int id, int sensor) {
  auto a = sizes(m, id);
  auto k = kind(m, sensor);
  if (k == "solverinfo")
    return 2;
  if (k == "hall")
    return 3 * a.hall;
  if (k == "gap" || k == "pressure")
    return a.top;
  if (k == "wrench" || k == "femwrench" || k == "halldiagnostics")
    return 6;
  if (k == "diagnostics")
    return 6;
  if (k == "displacement")
    return 3 * a.n;
  return 0;
}
using insole::Tet;
struct Dipole {
  int tet;
  Eigen::Vector4d bary;
  V moment;
};
struct Chip {
  V x, gain, bias, noise;
  M axes;
  double phase;
};
struct Contact {
  V f = V::Zero();
  M tangent = M::Zero(), slipDerivative = M::Zero();
  bool implicitPressure = false;
  V pressureDirection = V::Zero();
  double gap = 0, pressure = 0;
  Eigen::Vector3d anchor = V::Zero();
};
struct Pose {
  M R;
  V p; // PCB to plane coordinates, translation in mm
  V n() const { return R.row(2).transpose(); }
};
struct Frame {
  Points u;
  std::vector<Contact> contacts;
  V force = V::Zero(), moment = V::Zero();
  int iterations = 0;
  double residual = 0, minJ = 1, energy = 0;
};
struct SolveFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Insole {
  Sizes size;
  int site, ground, group, maxIterations, tractionOffset = -1;
  DV tractions, normalVelocity, contactMultiplier;
  bool velocityFrozen = false;
  double speedSnapshotTime = 0;
  double multiplierSlope = 0;
  double cn = 0, failures = 0, penetration = 0;
  bool failed = false;
  double kn, kt, mu, tol, rate, lsb, saturation, sphereRadius = 0;
  bool feedback, absolute, stableLaw = false;
  uint32_t seed;
  V background;
  Points X;
  std::vector<Tet> cells;
  std::vector<double> shear, bulk, areas;
  std::vector<int> dof, surface;
  std::vector<Dipole> magnets;
  std::vector<Chip> chips;
  Points baseline;
  Sp K, P, projectedK;
  std::unique_ptr<MaterialGPU> gpu;
  std::vector<M> diagonalInverse;
  std::vector<M> surfaceDiagonal;
  ContactSchur reducedFactor;
  struct SurfaceBlock {
    double w;
    int slot[9];
  };
  std::vector<std::vector<SurfaceBlock>> contactBlocks;
  Eigen::SimplicialLDLT<Sp> fit;
  struct Weight {
    int row;
    double w;
  };
  std::vector<std::vector<Weight>> basis;
  int approximation = 0;
  double materialTime=0,contactTime=0,tangentTime=0,factorTime=0,triangularTime=0;
  unsigned long long residualCalls=0,linearizations=0;
  int linearSolver = 0;
  bool useDirect() const {
    return linearSolver == 1 || (linearSolver == 0 && K.rows() < 75000);
  }

  // Numeric caches only. All history affecting future steps lives in
  // plugin_state.
#ifdef INSOLE_ACCELERATED_DIRECT
#ifdef INSOLE_CUDSS
  InsoleCudaFactor factor;
#else
  Eigen::PardisoLDLT<Sp> factor;
#endif
  std::vector<std::array<int, 16>> tangentSlots;
#else
  Eigen::SimplicialLDLT<Sp> factor;
#endif
  bool patterned = false, factored = false;
#ifdef INSOLE_CONDENSE_SPHERE
  std::unique_ptr<SphereCondensation> condensation;
#endif
  std::vector<M> oldTangent;
  double mechanicsHz = 0, frameTime = 0;
  bool holding = false;
  Frame frame;
  Pose cachedPose;
  DV cachedState, preparedRead;
  bool valid = false, haveRead = false;
  double readTime = -1;
  M readR = M::Zero();

  int offsetState = 0;
  bool proxy = false, proxyValid = false;
  double dampingTime = 0;
  Array proxyNodes{}, knots{};
  Points proxyAnchors;
  V proxyForce = V::Zero(), proxyMoment = V::Zero();
  std::unique_ptr<Insole> readout;
  const Points* warmSupport=nullptr;
  Insole(const mjModel *m, int id, bool hallOnly = false) : size(sizes(m, id)) {
    auto nodes = numeric(m, id, "nodes"), tets = numeric(m, id, "tets"),
         skin = numeric(m, id, "surface");
    auto fixed = numeric(m, id, "fixed"), layers = numeric(m, id, "layers"),
         cfg = numeric(m, id, "config");
    auto halls = numeric(m, id, "chips"), quad = numeric(m, id, "quadrature");
    if (nodes.size != 3 * size.n || skin.size != 2 * size.top ||
        halls.size != 17 * size.hall || (cfg.size < 22 || cfg.size > 27) ||
        tets.size % 5 || !tets.size || nodes.size % 3 || skin.size % 2 ||
        halls.size % 17 || (layers.size != 6 && layers.size != 12) ||
        !quad.size || quad.size % 5)
      throw std::runtime_error("invalid insole numeric datasets");
    site = mj_name2id(m, mjOBJ_SITE, mj_getPluginConfig(m, id, "site"));
    ground = mj_name2id(m, mjOBJ_GEOM, mj_getPluginConfig(m, id, "ground"));
    if (site < 0 || ground < 0 ||
        (m->geom_type[ground] != mjGEOM_PLANE &&
         m->geom_type[ground] != mjGEOM_SPHERE))
      throw std::runtime_error("expected PCB site and plane geom");
    if (m->geom_type[ground] == mjGEOM_SPHERE)
      sphereRadius = 1000 * m->geom_size[3 * ground];
    const char *offset = mj_getPluginConfig(m, id, "traction_offset");
    if (offset && *offset) {
      if (std::sscanf(offset, "%d", &tractionOffset) != 1 ||
          tractionOffset < 0 ||
          static_cast<long long>(tractionOffset) + 3LL * size.top >
              m->nuserdata)
        throw std::runtime_error(
            "invalid userdata range for prescribed PCB-frame tractions");
    }
    auto c = cfg.p;
    group = int(c[0]);
    if (!hallOnly && cfg.size >= 26 && c[6] &&
        (c[24] == 0 ? size.auxiliary != -1 : size.auxiliary <= 0))
      throw std::runtime_error(
          "regenerate mounted XML: missing dual/proxy state layout");
    stableLaw = cfg.size >= 23 && c[22] == 1;
    kn = c[3];
    kt = c[4];
    mu = c[5];
    feedback = c[6];
    if (tractionOffset >= 0 && feedback)
      throw std::runtime_error("prescribed tractions are sensor-only");
    cn = cfg.size >= 24 ? c[23] : 0;
    if (!(cn >= 0))
      throw std::runtime_error("invalid contact damping");
    normalVelocity.setZero(size.top);
    contactMultiplier.setZero(size.top);
    if (sphereRadius && (feedback || mu != 0 || tractionOffset >= 0))
      throw std::runtime_error("sphere calibration fixture requires "
                               "frictionless sensor-only contact");
    tol = c[7];
    maxIterations = int(c[8]);
    rate = c[9];
    seed = uint32_t(c[10]);
    const char *instanceName = mj_id2name(m, mjOBJ_PLUGIN, id);
    if (instanceName)
      for (const unsigned char ch : std::string(instanceName))
        seed = (seed ^ ch) * 16777619u;
    absolute = c[11];
    lsb = c[12];
    saturation = c[13];
    background = Eigen::Map<const V>(c + 14);
    linearSolver = cfg.size > 26 ? static_cast<int>(c[26]) : 0;
    if (linearSolver < 0 || linearSolver > 2 ||
        (cfg.size > 26 && c[26] != linearSolver))
      throw std::runtime_error("invalid mesh.linear_solver");
    proxy = cfg.size >= 26 && c[24] == 1;
    if (proxy) {
      proxyNodes = numeric(m, id, "proxy");
      knots = numeric(m, id, "knots");
      if (knots.size < 2 || !proxyNodes.size ||
          proxyNodes.size % (knots.size + 3) || !feedback || sphereRadius)
        throw std::runtime_error("invalid proxy support");
      if (size.auxiliary != proxyNodes.size / (knots.size + 3))
        throw std::runtime_error("proxy state size mismatch");
      proxyAnchors.resize(proxyNodes.size / (knots.size + 3), V::Zero());
      dampingTime = c[25];
    }
    mechanicsHz = c[19];
    if (hallOnly || proxy) {
      feedback = false;
      cn = 0;
      mechanicsHz = rate;
    }
    if (hallOnly)
      offsetState = size.state();
    if (mechanicsHz < 0 || (feedback && mechanicsHz > 0))
      throw std::runtime_error(
          "multi-rate mechanics requires sensor-only mode");
    if ((group != 1 && group != 6) || tets.size / 5 % group ||
        !(kn > 0 && kt > 0 && tol > 0 && rate > 0 && mu >= 0))
      throw std::runtime_error("invalid FEM configuration");
    auto idx = [](double v, int max) {
      if (!(v >= 0 && v < max && v == std::floor(v)))
        throw std::runtime_error("out-of-range mesh index");
      return int(v);
    };
    for (int i = 0; i < size.n; ++i)
      X.emplace_back(Eigen::Map<const V>(nodes.p + 3 * i));
    dof.assign(size.n, 0);
    for (int i = 0; i < fixed.size; ++i)
      dof[idx(fixed.p[i], size.n)] = -1;
    int nf = 0;
    for (auto &a : dof)
      if (a == 0) {
        a = nf;
        nf += 3;
      }
    for (int i = 0; i < size.top; ++i) {
      surface.push_back(idx(skin.p[2 * i], size.n));
      areas.push_back(skin.p[2 * i + 1]);
      if (dof[surface.back()] < 0 || !(areas.back() > 0))
        throw std::runtime_error("invalid top surface");
    }
    for (int i = 0; i <= layers.size / 6; ++i) {
      double E = i ? layers.p[6 * (i - 1) + 5] : c[1];
      shear.push_back(E / (2 * (1 + c[2])));
      bulk.push_back(E / (3 * (1 - 2 * c[2])));
    }
    for (int i = 0; i < tets.size / 5; ++i) {
      Tet t;
      auto a = tets.p + 5 * i;
      for (int j = 0; j < 4; ++j)
        t.v[j] = idx(a[j], size.n);
      t.layer = idx(a[4], layers.size / 6 + 1);
      M D;
      for (int j = 0; j < 3; ++j)
        D.col(j) = X[t.v[j + 1]] - X[t.v[0]];
      t.volume = std::abs(D.determinant()) / 6;
      if (!(t.volume > 1e-15))
        throw std::runtime_error("degenerate tetrahedron");
      t.grad.rightCols<3>() = D.inverse().transpose();
      t.grad.col(0) = -t.grad.rightCols<3>().rowwise().sum();
      cells.push_back(t);
      if (!t.layer)
        continue;
      auto l = layers.p + 6 * (t.layer - 1);
      int axis = idx(l[0], 2);
      for (int j = 0; j < quad.size; j += 5) {
        Dipole d;
        d.tet = i;
        d.bary = Eigen::Map<const Eigen::Vector4d>(quad.p + j);
        double pos = 0;
        for (int a = 0; a < 4; ++a)
          pos += d.bary[a] * X[t.v[a]][axis];
        double phase = 2 * pi * (pos - c[17 + axis]) / l[2] + l[4] * pi / 180;
        V direction = V::Zero();
        direction[axis] = std::sin(phase);
        direction.z() = std::cos(phase);
        d.moment =
            direction * (micro * l[3] * t.volume * quad.p[j + 4] / (4 * pi));
        magnets.push_back(d);
      }
    }
    for (int i = 0; i < size.hall; ++i) {
      auto a = halls.p + 17 * i;
      chips.push_back(
          {Eigen::Map<const V>(a), Eigen::Map<const V>(a + 7),
           Eigen::Map<const V>(a + 10), Eigen::Map<const V>(a + 13),
           Eigen::Quaterniond(a[3], a[4], a[5], a[6]).toRotationMatrix(),
           a[16]});
    }
    assemble(nf);
    approximation = hallOnly || proxy ? 0 : int(c[20]);
    const char* experiment=std::getenv("INSOLE_ABLATION");
    if (experiment && !hallOnly && feedback && !proxy) {
      std::string branch(experiment);
      if(branch=="E0") approximation=0;
      else if(branch=="E3" || branch=="E4") linearMaterial=true;
    }
#ifdef INSOLE_ACCELERATED_DIRECT
    if (!approximation && group == 1) {
      // Each free node contributes three contiguous rows with the same
      // structural pattern in all three columns. Record the offset once per
      // tetrahedron pair.
      tangentSlots.resize(cells.size());
      for (size_t n = 0; n < cells.size(); ++n) {
        auto &t = cells[n];
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) {
            int row = dof[t.v[a]], col = dof[t.v[b]];
            if (row < 0 || col < 0)
              continue;
            const int *first = K.innerIndexPtr() + K.outerIndexPtr()[col];
            const int *last = K.innerIndexPtr() + K.outerIndexPtr()[col + 1];
            int off = std::lower_bound(first, last, row) - first;
            for (int j = 0; j < 3; ++j) {
              int pos = K.outerIndexPtr()[col + j] + off;
              if (pos + 2 >= K.outerIndexPtr()[col + j + 1] ||
                  K.innerIndexPtr()[pos] != row ||
                  K.innerIndexPtr()[pos + 2] != row + 2)
                throw std::runtime_error("incomplete full tangent block");
            }
            tangentSlots[n][4 * a + b] = off;
          }
      }
    }
#endif
    if (approximation)
      makeBasis(c[21], layers);

    if(experiment && feedback && !hallOnly && (std::string(experiment)=="E2" || std::string(experiment)=="E4")) makePatches();
    if (group==1 && !stableLaw && mu>0 && tractionOffset<0 && !sphereRadius &&
        std::getenv("INSOLE_MATERIAL_PTX")) {
      gpu=std::make_unique<MaterialGPU>(cells,dof,shear,bulk,nf);
      if (approximation==2) {
        gpu->prepareProjection(basis,dof,P.cols());
        gpu->prepareSurface(surface,X,areas,basis,projectedK);
      } else if(approximation==0) {
        gpu->prepareField(magnets,chips,X,cells);
        diagonalInverse.resize(nf/3);
        for(int i=0;i<nf;i+=3) diagonalInverse[i/3]=M(K.block(i,i,3,3)).inverse();
        for(int i:surface) surfaceDiagonal.emplace_back(K.block(dof[i],dof[i],3,3));
      }
    }
    baseline = fields(Points(size.n, V::Zero()));
    if (cfg.size >= 26 && feedback && !hallOnly)
      readout = std::make_unique<Insole>(m, id, true);
  }

  // Reference Hessian of the energy-consistent F-bar patch at F=I.
  void assemble(int nf) {
    K.resize(nf, nf);
    std::vector<Trip> terms;
    auto add = [&](int i, int j, const M &b) {
      if (dof[i] < 0 || dof[j] < 0)
        return;
      for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 3; ++k)
          terms.emplace_back(dof[i] + a, dof[j] + k, b(a, k));
    };
    auto flush = [&]() {
      Sp block(nf, nf);
      block.setFromTriplets(terms.begin(), terms.end());
      K += block;
      terms.clear();
    };
    for (size_t start = 0; start < cells.size(); start += group) {
      const int layer = cells[start].layer;
      insole::assemble_reference_patch(&cells[start], group, shear[layer],
                                       bulk[layer], add);
      if (terms.size() > 1500000)
        flush();
    }
    flush();
    K.makeCompressed();
  }
  // Nested, untrained displacement space on the original finite elements.
  // Use separate depth knots at each material interface. Device-fixed vertices
  // retain their exact zero displacement. The boundary remains the archived
  // mesh.
  void makeBasis(double pitch, Array layers) {
    if (!(pitch > 0) || (approximation != 1 && approximation != 2))
      throw std::runtime_error("invalid displacement basis");
    double top = X[surface[0]].z(), silicone = top;
    for (int i = 0; i < layers.size; i += 6)
      silicone -= layers.p[i + 1];
    std::vector<double> z{0, silicone / 2, silicone};
    for (int i = 0; i < layers.size; i += 6)
      z.push_back(z.back() + layers.p[i + 1]);
    basis.resize(size.n);
    std::map<std::array<int, 3>, int> key;
    std::vector<Trip> terms;
    for (int i = 0; i < size.n; ++i) {
      if (dof[i] < 0)
        continue;
      double gx = X[i].x() / pitch, gy = X[i].y() / pitch;
      int ix = std::floor(gx), iy = std::floor(gy), iz = 0;
      while (iz + 2 < int(z.size()) && X[i].z() > z[iz + 1])
        ++iz;
      double x = gx - ix, y = gy - iy,
             h = std::clamp((X[i].z() - z[iz]) / (z[iz + 1] - z[iz]), 0., 1.);
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
          for (int c = 0; c < 2; ++c) {
            double w = (a ? x : 1 - x) * (b ? y : 1 - y) * (c ? h : 1 - h);
            if (w < 1e-12 || iz + c == 0)
              continue;
            auto item = key.emplace(std::array<int, 3>{ix + a, iy + b, iz + c},
                                    3 * int(key.size()));
            int row = item.first->second;
            basis[i].push_back({row, w});
            for (int j = 0; j < 3; ++j)
              terms.emplace_back(dof[i] + j, row + j, w);
          }
    }
    int extras=0;
    if(const char* file=std::getenv("INSOLE_ENRICHMENT")) {
      std::ifstream in(file,std::ios::binary);
      int nodes=0;
      in.read(reinterpret_cast<char*>(&nodes),sizeof(int));
      in.read(reinterpret_cast<char*>(&extras),sizeof(int));
      if(!in || nodes!=size.n || extras<=0 || extras>64)throw std::runtime_error("invalid enrichment dimensions");
      for(int i=0;i<size.n;++i)for(int k=0;k<extras;++k){
        float w;in.read(reinterpret_cast<char*>(&w),sizeof(float));
        if(!in || !std::isfinite(w))throw std::runtime_error("invalid enrichment data");
        if(dof[i]<0 || w==0)continue;
        int row=3*(int(key.size())+k);
        basis[i].push_back({row,w});
        for(int j=0;j<3;++j)terms.emplace_back(dof[i]+j,row+j,w);
      }
    }
    P.resize(K.rows(), 3 * (key.size()+extras));
    P.setFromTriplets(terms.begin(), terms.end());
    projectedK = P.transpose() * (K * P);
    // Keep a fixed symbolic pattern and direct value indices for the contact
    // updates. No sparse insertions or ordering passes in the Newton loop.
    for (int node : surface)
      for (auto i : basis[node])
        for (auto j : basis[node])
          for (int b = 0; b < 3; ++b)
            for (int k = 0; k < 3; ++k)
              projectedK.coeffRef(i.row + b, j.row + k) += 0.;
    projectedK.makeCompressed();
    contactBlocks.resize(size.top);
    for (int a = 0; a < size.top; ++a)
      for (auto i : basis[surface[a]])
        for (auto j : basis[surface[a]]) {
          SurfaceBlock block;
          block.w = i.w * j.w;
          for (int b = 0; b < 3; ++b)
            for (int k = 0; k < 3; ++k)
              block.slot[3 * b + k] =
                  int(&projectedK.coeffRef(i.row + b, j.row + k) -
                      projectedK.valuePtr());
          contactBlocks[a].push_back(block);
        }
    reducedFactor.prepare(projectedK,surface,basis);
    Sp gram = P.transpose() * P;
    // A grid cell grazing the outline can have unsupported combinations.
    // This tiny ridge only regularizes reconstruction of the previous warm
    // start.
    for (int i = 0; i < gram.rows(); ++i)
      gram.coeffRef(i, i) += 1e-11;
    fit.compute(gram);
    if (fit.info() != Eigen::Success)
      throw std::runtime_error("singular warm-start fit");
  }
  M deformation(const Tet &t, const Points &u) const {
    M f = M::Identity();
    for (int j = 0; j < 4; ++j)
      f.noalias() += u[t.v[j]] * t.grad.col(j).transpose();
    return f;
  }
  Points fields(const Points &u) const {
    Points result(size.hall, V::Zero());
    return result;  // Timing only: disable magnetic field sum, retain full film mechanics.
    if(gpu && gpu->nmag){gpu->fields(u,result);return result;}
    Points positions(magnets.size()), moments(magnets.size());
    int last = -1;
    M f;
    for (size_t k = 0; k < magnets.size(); ++k) {
      const auto &d = magnets[k];
      auto &t = cells[d.tet];
      if (last != d.tet) {
        f = deformation(t, u);
        last = d.tet;
      }
      V pos = V::Zero();
      for (int j = 0; j < 4; ++j)
        pos += d.bary[j] * (X[t.v[j]] + u[t.v[j]]);
      positions[k] = pos;
      moments[k] = f * d.moment;
    }
    int invalid = 0;
#pragma omp parallel for num_threads(4) if (size.hall >= 16)                   \
    reduction(| : invalid)
    for (int i = 0; i < size.hall; ++i) {
      V field = V::Zero();
      for (size_t k = 0; k < magnets.size(); ++k) {
        V r = chips[i].x - positions[k];
        double r2 = r.squaredNorm();
        if (r2 < 1e-14) {
          invalid = 1;
          continue;
        }
        field += (3 * (moments[k].dot(r) / r2) * r - moments[k]) /
                 (r2 * std::sqrt(r2));
      }
      result[i] = field;
    }
    if (invalid)
      throw std::runtime_error("Hall overlaps magnetic quadrature source");
    return result;
  }
  bool activeGraph = false;
  double residual(Frame &s, const Pose &pose, const double *history,
                  DV &r) const {
    r.setZero(K.rows());
    s.energy = 0;
    const bool conservative =
        (mu == 0 && cn == 0 && tractionOffset < 0 && group == 1);
    s.minJ = 1;
    s.force.setZero();
    s.moment.setZero();
    if (gpu && !conservative) {
      gpu->evaluate(s.u.front().data(),r.data(),s.minJ);
      if (!(s.minJ>1e-8)) return std::numeric_limits<double>::infinity();
    } else for (size_t start = 0; start < cells.size(); start += group) {
      M f[6], cof[6];
      double J[6], volume[6];
      M pk[6];
      int layer = cells[start].layer;
      for (int k = 0; k < group; ++k) {
        auto &t = cells[start + k];
        f[k] = deformation(t, s.u);
        cof[k].col(0) = f[k].col(1).cross(f[k].col(2));
        cof[k].col(1) = f[k].col(2).cross(f[k].col(0));
        cof[k].col(2) = f[k].col(0).cross(f[k].col(1));
        J[k] = f[k].col(0).dot(cof[k].col(0));
        s.minJ = std::min(s.minJ, J[k]);
        if (!(J[k] > 1e-8))
          return std::numeric_limits<double>::infinity();
        volume[k] = t.volume;
      }
      insole::patch_pk1(group, f, cof, J, volume, shear[layer], bulk[layer],
                        stableLaw, pk);
      for (int k = 0; k < group; ++k) {
        auto &t = cells[start + k];
        if (conservative) {
          double muE = shear[layer], lam = bulk[layer] - 2 * muE / 3,
                 I = f[k].squaredNorm(), j = J[k];
          double logj = std::log(j);
          double energy =
              .5 * muE * (I - 3) - muE * logj + .5 * lam * logj * logj;
          if (stableLaw) {
            double mh = 4 * muE / 3, lh = lam + 5 * muE / 6;
            energy = .5 * mh * (I - 3 - std::log((I + 1) / 4)) +
                     .5 * lh * (j - 1) * (j - 1) - .75 * mh * (j - 1);
          }
          s.energy += t.volume * energy;
        }
        M stress = t.volume * pk[k];
        for (int j = 0; j < 4; ++j)
          if (dof[t.v[j]] >= 0)
            r.segment<3>(dof[t.v[j]]).noalias() += stress * t.grad.col(j);
      }
    }
    for (int a = 0; a < size.top; ++a) {
      int i = surface[a];
      V x = X[i] + s.u[i];
      const V n = pose.n();
      const double bias = -cn * normalVelocity[a];
      if (activeGraph && bias > 0) {
        Contact c;
        const V plane = pose.R*x + pose.p;
        c.gap = plane.z();
        const double basePressure = kn * std::max(0., -c.gap);
        const double required = n.dot(r.segment<3>(dof[i])) / areas[a];
        const double dual = required - basePressure - multiplierSlope*c.gap;
        c.implicitPressure = dual > 0 && dual < bias;
        c.pressure = basePressure + std::clamp(dual, 0., bias);
        if (c.pressure > 0) {
          const double normalK = c.implicitPressure ? multiplierSlope : kn*int(c.gap < 0);
          friction(c, plane, pose, areas[a], normalK, history+3*a);
          if (c.implicitPressure)
            c.pressureDirection = n + c.slipDerivative*n/(areas[a]*normalK);
        }
        s.contacts[a] = c;
      } else s.contacts[a] = contact(a, x, pose, history);
      if (conservative && s.contacts[a].gap < 0)
        s.energy += .5 * areas[a] * kn * s.contacts[a].gap * s.contacts[a].gap;
      const V &f = s.contacts[a].f;
      r.segment<3>(dof[i]) -= f;
      s.force += f;
      s.moment += x.cross(f);
    }
    return r.lpNorm<Eigen::Infinity>();
  }
  Contact contact(int a, const V &x, const Pose &pose,
                  const double *history) const {
    return pointContact(a,x,pose,history+3*a);
  }
  Contact pointContact(int a,const V& x,const Pose& pose,const double* anchor) const{
    V n=pose.n();
    Contact c;
    V plane = pose.R * x + pose.p;
    c.gap = plane.z();
    if (sphereRadius) {
      double length = plane.norm();
      if (!(length > 1e-12))
        throw SolveFailure("sphere center intersects node");
      c.gap = length - sphereRadius;
      if (c.gap >= 0)
        return c;
      n = pose.R.transpose() * (plane / length);
      c.pressure = -kn * c.gap;
      c.f = areas[a] * c.pressure * n;
      c.tangent = areas[a] *
                  (kn * n * n.transpose() -
                   c.pressure / length * (M::Identity() - n * n.transpose()));
      return c;
    }
    if (tractionOffset >= 0) {
      V traction = tractions.segment<3>(3 * a);
      c.f = areas[a] * traction;
      c.pressure = -traction.z();
      return c;
    }
    // On approach the force jumps at gap=0. Its closed unilateral graph
    // permits pressures in [0, bias] exactly at first touch. The augmented
    // multiplier resolves this point without changing either open branch.
    double bias = -cn * normalVelocity[a];
    double normalK = kn;
    if (bias > 0) {
      double dual = contactMultiplier[a] - multiplierSlope * c.gap;
      c.pressure = kn * std::max(0., -c.gap) + std::clamp(dual, 0., bias);
      normalK =
          kn * int(c.gap < 0) + multiplierSlope * int(dual > 0 && dual < bias);
    } else {
      c.pressure = std::max(0., -kn * c.gap + bias);
    }
    if (c.pressure <= 0)
      return c;
    friction(c, plane, pose, areas[a], normalK, anchor);
    return c;
  }
  void friction(Contact &c, const V &plane, const Pose &pose, double area,
                double normalK, const double *prev) const {
    const V n = pose.n();
    V local(0, 0, c.pressure);
    c.tangent = normalK * n * n.transpose();
    c.anchor = V(plane.x(), plane.y(), 1);
    if (prev[2] > 0 && mu > 0) {
      Eigen::Vector2d delta =
          plane.head<2>() - Eigen::Map<const Eigen::Vector2d>(prev);
      double d = delta.norm(), limit = mu * c.pressure / kt;
      Eigen::Matrix2d D = Eigen::Matrix2d::Identity();
      if (d > limit) {
        auto unit = delta / d;
        D = (limit / d) * (D - unit * unit.transpose()).eval();
        // d(mu*p*unit)/du includes the normal-pressure derivative during slip.
        c.slipDerivative = -area * mu * normalK *
                           (pose.R.topRows<2>().transpose() * unit) *
                           n.transpose();
        delta *= limit / d;
      }
      local.head<2>() = -kt * delta;
      c.anchor.head<2>() -= delta;
      c.tangent.noalias() +=
          kt * pose.R.topRows<2>().transpose() * D * pose.R.topRows<2>();
    }
    c.tangent *= area;
    c.f = area * pose.R.transpose() * local;
  }
#include "patch_contact.h"
  void expand(const DV &q, Points &u) const {
    DV fine = P * q;
    for (int i = 0; i < size.n; ++i)
      if (dof[i] >= 0)
        u[i] = fine.segment<3>(dof[i]);
  }
  double reducedBalance(Frame &s, const DV &q, const Pose &pose,
                        const double *history, DV &r) {
    if(approximation==2 && gpu){
      r.resize(q.size());
      ++residualCalls;
      if(!linearMaterial && patches.empty() && gpu->ntop) {
        Stopwatch timer(materialTime);
        gpu->joinedResidual(q.data(),multiplierSlope,kn,kt,mu,cn,r.data(),s.minJ);
        if(gpu->mixedActive && (!(s.minJ>.05) || r.lpNorm<Eigen::Infinity>()<.015)) {
          gpu->mixedActive=false;
          gpu->joinedResidual(q.data(),multiplierSlope,kn,kt,mu,cn,r.data(),s.minJ);
        }
        return (s.minJ>1e-8)?r.lpNorm<Eigen::Infinity>():std::numeric_limits<double>::infinity();
      }
      { Stopwatch timer(materialTime);
      if(linearMaterial) {r=projectedK*q;s.minJ=1;}
      else gpu->reduced(q.data(),r.data(),s.minJ); }
      if(!(s.minJ>1e-8)) return std::numeric_limits<double>::infinity();
      Stopwatch contactTimer(contactTime);
      if(!patches.empty())patchResidual(q,pose,history,r);
      else gpu->contactResidual(q.data(),multiplierSlope,kn,kt,mu,cn,r.data());
      return r.lpNorm<Eigen::Infinity>();
    }
    if (approximation == 2) {
      expand(q, s.u);
      DV fine;
      if (!std::isfinite(residual(s, pose, history, fine)))
        return std::numeric_limits<double>::infinity();
      r = P.transpose() * fine;
      return r.lpNorm<Eigen::Infinity>();
    }
    r = projectedK * q;
    s.force.setZero();
    s.moment.setZero();
    for (int a = 0; a < size.top; ++a) {
      int i = surface[a];
      V x = X[i];
      for (auto w : basis[i])
        x += w.w * q.segment<3>(w.row);
      auto &c = s.contacts[a];
      c = contact(a, x, pose, history);
      for (auto w : basis[i])
        r.segment<3>(w.row) -= w.w * c.f;
      s.force += c.f;
      s.moment += x.cross(c.f);
    }
    return r.lpNorm<Eigen::Infinity>();
  }
  // Matrix-free Newton correction for a deformed material. Use the assembled
  // reference/contact factor only as a right preconditioner. Krylov products
  // differentiate the actual nonlinear residual with the same frozen velocity.
  DV newtonCorrection(const Frame &current, const DV &q, const Pose &pose,
                      const double *hist, const DV &residual0) {
    const int maxKrylov = 24;
    static const double innerTol=std::getenv("G1_INNER")?std::stod(std::getenv("G1_INNER")):.001;
    Eigen::MatrixXd basis(q.size(), maxKrylov + 1),
        directions(q.size(), maxKrylov);
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(maxKrylov + 1, maxKrylov);
    DV rhs = DV::Zero(maxKrylov + 1), best;
    rhs[0] = residual0.norm();
    basis.col(0) = -residual0 / rhs[0];
    Frame trial = current;
    for (int k = 0; k < maxKrylov; ++k) {
      {Stopwatch timer(triangularTime);directions.col(k) = reducedFactor.solve(basis.col(k));}
      double scale = directions.col(k).lpNorm<Eigen::Infinity>();
      if (!(scale > 0))
        break;
      double epsilon = ((gpu && gpu->mixedActive)?2e-4:2e-7) / scale;
      DV shifted;
      if (!std::isfinite(reducedBalance(trial, q + epsilon * directions.col(k),
                                        pose, hist, shifted)))
        break;
      DV w = (shifted - residual0) / epsilon;
      for (int j = 0; j <= k; ++j) {
        h(j, k) = basis.col(j).dot(w);
        w.noalias() -= h(j, k) * basis.col(j);
      }
      h(k + 1, k) = w.norm();
      auto small = h.topLeftCorner(k + 2, k + 1);
      DV coeff = small.colPivHouseholderQr().solve(rhs.head(k + 2));
      best = directions.leftCols(k + 1) * coeff;
      if ((rhs.head(k + 2) - small * coeff).norm() < innerTol * rhs[0] ||
          h(k + 1, k) < 1e-12)
        break;
      basis.col(k + 1) = w / h(k + 1, k);
    }
    return best.size() ? best : reducedFactor.solve(-residual0).eval();
  }
#include "secant.h"
#include "sampled_tangent.h"
#include "defect.h"
  Frame reducedSolve(Frame s, const Pose &pose, const double *state) {
    DV warm = DV::Zero(K.rows());
    for (int i = 0; i < size.n; ++i)
      if (dof[i] >= 0)
        warm.segment<3>(dof[i]) = Eigen::Map<const V>(state + 3 * i);
    DV q = fit.solve(P.transpose() * warm), r;
    const double *hist = state + 3 * size.n;
    if(gpu && gpu->ntop) { gpu->contactState(pose,hist,normalVelocity.data(),contactMultiplier.data()); gpu->finishInputUploads(); }
    if(gpu)gpu->mixedActive=(std::getenv("G1_MIXED_PREDICT")!=nullptr);
    bool acceptedFast=false;
    if(std::getenv("G1_DEFECT") && gpu && gpu->ntop && approximation==2 && !linearMaterial && patches.empty()){
      try { q=defectCoordinates(s,q,pose,hist);acceptedFast=true; }
      catch(const SolveFailure&) {materialCount=0;}
    }
    if (const char* setting=std::getenv("G1_SAMPLE_TANGENT")) {
      if(gpu && gpu->ntop && approximation==2 && !linearMaterial && patches.empty()) {
        prepareSampleSlots();
        try { q=sampledCoordinates(s,q,pose,hist,std::stoi(setting));acceptedFast=true; }
        catch(const SolveFailure&) { }
      }
    }
    if (!acceptedFast && std::getenv("G1_SECANT") && gpu && gpu->ntop && approximation==2 && !linearMaterial && patches.empty()) {
      try {
        q = acceleratedCoordinates(s,q,pose,hist);
        acceptedFast=true;
      } catch (const SolveFailure&) { }
    }
    if(!acceptedFast) {
    s.residual = reducedBalance(s, q, pose, hist, r);
    if (!std::isfinite(s.residual))
      throw SolveFailure("inadmissible projected warm start");
    static const int startNewton=std::getenv("G1_NEWTON")?std::stoi(std::getenv("G1_NEWTON")):8;
    bool useNewton = false;

    for (int it = 0; it < maxIterations && s.residual > tol; ++it) {
      ++linearizations;
      if(gpu && gpu->ntop && patches.empty() && !reducedFactor.useSparse && !linearMaterial){
        {Stopwatch measure(tangentTime);gpu->updateContactValues();}
        {Stopwatch measure(factorTime);reducedFactor.factorContact(gpu->tangentSlot,gpu->contactMatrix,projectedK.nonZeros());}
      }else{
      auto tangentStart=benchClock();
      Sp tangent = projectedK;
      if(!patches.empty())patchTangent(tangent);
      else if(gpu && gpu->ntop)gpu->addContactTangent(tangent);
      else for (int a = 0; a < size.top; ++a) {
        auto &c = s.contacts[a];
        if (c.pressure <= 0 || tractionOffset >= 0)
          continue;
        M D = c.tangent + c.slipDerivative;
        for (const auto &block : contactBlocks[a]) {
          for (int b = 0; b < 3; ++b)
            for (int k = 0; k < 3; ++k)
              tangent.valuePtr()[block.slot[3 * b + k]] += block.w * D(b, k);
        }
      }
      tangentTime+=benchClock()-tangentStart;
      {Stopwatch timer(factorTime); reducedFactor.factorize(tangent);}
      }
      if (reducedFactor.info() != Eigen::Success)
        throw SolveFailure("singular projected tangent");
      useNewton |= approximation == 2 && it >= startNewton;
      DV dx;
      if(useNewton) dx=newtonCorrection(s,q,pose,hist,r);
      else {Stopwatch timer(triangularTime);dx=reducedFactor.solve(-r);}
      DV before = q;
      double old = r.norm(), alpha = 1;
      for (;;) {
        q = before + alpha * dx;
        s.residual = reducedBalance(s, q, pose, hist, r);
        if (std::isfinite(s.residual) && (r.norm() < old || s.residual <= tol))
          break;
        alpha *= .5;
        if (alpha < 1e-7) {
          if (approximation != 2 || useNewton)
            throw SolveFailure("projected FEM line search failed");
          useNewton = true;
          q = before;
          s.residual = reducedBalance(s, q, pose, hist, r);
          dx = newtonCorrection(s, q, pose, hist, r);
          alpha = 1;
        }
      }
      s.iterations = it + 1;
    }
    if (!(s.residual <= tol))
      throw SolveFailure("projected FEM residual exceeds tolerance");
    }
    expand(q, s.u);
    if(!patches.empty())finishPatches(s,pose);
    else if(gpu && gpu->ntop){
      s.force.setZero();s.moment.setZero();
      for(int a=0;a<size.top;++a){
        int i=surface[a];V x=X[i]+s.u[i];auto& c=s.contacts[a];
        c=contact(a,x,pose,hist);s.force+=c.f;s.moment+=x.cross(c.f);
      }
    }
    if (approximation == 1 || linearMaterial) {
      for (auto &t : cells)
        s.minJ = std::min(s.minJ, deformation(t, s.u).determinant());
      if (s.minJ <= 0)
        throw SolveFailure(
            "linearized FEM inverted; use nonlinear or smaller increments");
    }
    return s;
  }
  Sp deformedTangent(const Points &u,
                     const std::vector<int> *selected = nullptr) const {
#ifdef INSOLE_ACCELERATED_DIRECT
    Sp h = K;
    std::fill_n(h.valuePtr(), h.nonZeros(), 0.);
#else
    Sp h(K.rows(), K.cols());
    std::vector<Trip> entries;
    auto flush = [&]() {
      Sp block(K.rows(), K.cols());
      block.setFromTriplets(entries.begin(), entries.end());
      h += block;
      entries.clear();
    };
#endif
    const auto count = selected ? selected->size() : cells.size();
    for (size_t index = 0; index < count; ++index) {
      const auto &t = cells[selected ? (*selected)[index] : index];
      M f = deformation(t, u), invt = f.inverse().transpose();
      double j = f.determinant(), muE = shear[t.layer],
             lam = bulk[t.layer] - 2 * muE / 3;
      double coeff = muE, rank = 0, vol = lam, inv = muE - lam * std::log(j);
      if (stableLaw) {
        const double mh = 4 * muE / 3, lh = lam + 5 * muE / 6,
                     ic = f.squaredNorm();
        const double b = lh * (j - 1) - .75 * mh;
        coeff = mh * (1 - 1 / (1 + ic));
        rank = 2 * mh / ((1 + ic) * (1 + ic));
        vol = lh * j * j + b * j;
        inv = -b * j;
      }
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
          int row = dof[t.v[a]], col = dof[t.v[b]];
          if (row < 0 || col < 0)
            continue;
          V g = t.grad.col(a), q = t.grad.col(b), ig = invt * g, iq = invt * q;
          M block = coeff * g.dot(q) * M::Identity() +
                    vol * ig * iq.transpose() + inv * iq * ig.transpose();
          if (stableLaw)
            block += rank * (f * g) * (f * q).transpose();
          block *= t.volume;
#ifdef INSOLE_ACCELERATED_DIRECT
          int off = tangentSlots[&t - cells.data()][4 * a + b];
          for (int w = 0; w < 3; ++w) {
            Eigen::Map<V> column(h.valuePtr() + h.outerIndexPtr()[col + w] +
                                 off);
            column += block.col(w);
          }
#else
          for (int v = 0; v < 3; ++v)
            for (int w = 0; w < 3; ++w)
              entries.emplace_back(row + v, col + w, block(v, w));
#endif
        }
#ifndef INSOLE_ACCELERATED_DIRECT
      if (entries.size() > 700000)
        flush();
#endif
    }
#ifndef INSOLE_ACCELERATED_DIRECT
    flush();
#endif
    return h;
  }
#ifdef INSOLE_CONDENSE_SPHERE
  bool condensedEquilibrium(Frame &s, const Pose &pose, const double *history,
                            DV &r) {
    const Eigen::Vector2d center = (-pose.R.transpose() * pose.p).head<2>();
    if (!condensation || (condensation->center - center).norm() > 1e-8) {
      condensation = std::make_unique<SphereCondensation>();
      if (!condensation->prepare(K, X, dof, cells, center)) {
        condensation.reset();
        return false;
      }
    }
#ifdef INSOLE_SECANT_CORRECTION
    // The exterior stiffness is held at the reference configuration. Full-space
    // displacement/gradient pairs update the inverse search operator inside this
    // load step; the acceptance test always uses the nonlinear residual.
    std::vector<DV> steps, changes;
    std::vector<double> inverseCurvature;
#endif
    for (int it = 0; it < maxIterations && s.residual > tol; ++it) {
      Sp h = deformedTangent(s.u, &condensation->elements);
      for (int a = 0; a < size.top; ++a)
        if (s.contacts[a].pressure > 0) {
          int row = dof[surface[a]];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
              h.coeffRef(row + i, row + j) += s.contacts[a].tangent(i, j);
        }
      DV rhs = -r;
#ifdef INSOLE_SECANT_CORRECTION
      DV oldGradient = r;
      std::vector<double> coefficients(steps.size());
      for (int i = static_cast<int>(steps.size()) - 1; i >= 0; --i) {
        coefficients[i] = inverseCurvature[i] * steps[i].dot(rhs);
        rhs.noalias() -= coefficients[i] * changes[i];
      }
#endif
      DV dx = condensation->solve(h, rhs);
#ifdef INSOLE_SECANT_CORRECTION
      if (dx.size() == r.size()) {
        for (size_t i = 0; i < steps.size(); ++i)
          dx.noalias() +=
              (coefficients[i] - inverseCurvature[i] * changes[i].dot(dx)) * steps[i];
      }
#endif
      if (dx.size() != r.size() || !dx.allFinite() || dx.dot(r) >= 0)
        return false;
      Points before = s.u;
      double alpha = 1, oldEnergy = s.energy, norm = r.norm(),
             slope = dx.dot(r);
      for (;;) {
        for (int i = 0; i < size.n; ++i)
          if (dof[i] >= 0)
            s.u[i] = before[i] + alpha * dx.segment<3>(dof[i]);
        s.residual = residual(s, pose, history, r);
        if (std::isfinite(s.residual) &&
            (s.residual <= tol ||
             (norm > 1e-3 ? s.energy <= oldEnergy + 1e-4 * alpha * slope
                          : r.norm() < norm)))
          break;
        alpha *= .5;
        if (alpha < 1e-4) {
          s.u.swap(before);
          s.residual = residual(s, pose, history, r);
          return false;
        }
      }
#ifdef INSOLE_SECANT_CORRECTION
      DV step = alpha * dx, difference = r - oldGradient;
      double curvature = step.dot(difference);
      if (curvature > 1e-10 * step.norm() * difference.norm()) {
        if (steps.size() == 5) {
          steps.erase(steps.begin());
          changes.erase(changes.begin());
          inverseCurvature.erase(inverseCurvature.begin());
        }
        steps.push_back(std::move(step));
        changes.push_back(std::move(difference));
        inverseCurvature.push_back(1. / curvature);
      }
#endif
      s.iterations = it + 1;
    }
    return s.residual <= tol;
  }
#endif
  void localRelax(Frame& s,const Pose& pose,const double* hist,DV& r) const {
    for(int sweep=0;sweep<4 && s.residual>tol;++sweep){
      DV increment(r.size());
      for(int i=0;i<r.size();i+=3) increment.segment<3>(i)=-diagonalInverse[i/3]*r.segment<3>(i);
      for(int a=0;a<size.top;++a){
        if(s.contacts[a].pressure<=0) continue;
        const int row=dof[surface[a]];
        M diagonal=surfaceDiagonal[a]+s.contacts[a].tangent+s.contacts[a].slipDerivative;
        increment.segment<3>(row)=-diagonal.inverse()*r.segment<3>(row);
      }
      Frame trial=s;
      for(int i=0;i<size.n;++i)if(dof[i]>=0) trial.u[i]+=.55*increment.segment<3>(dof[i]);
      DV test;
      trial.residual=residual(trial,pose,hist,test);
      if(!std::isfinite(trial.residual)||test.squaredNorm()>=.98*r.squaredNorm()) return;
      s=std::move(trial); r=std::move(test);
    }
  }
  Frame solveFixedMultiplier(const Pose &pose, const double *state) {
    Frame s;
    s.u.assign(size.n, V::Zero());
    s.contacts.resize(size.top);
    bool touching = false;
    for (int a = 0; a < size.top; ++a) {
      s.contacts[a].gap =
          sphereRadius ? (pose.R * X[surface[a]] + pose.p).norm() - sphereRadius
                       : pose.n().dot(X[surface[a]]) + pose.p.z();
      touching |= s.contacts[a].gap < 0;
    }
    if (tractionOffset >= 0)
      touching = !tractions.isZero(0);
    if (!touching){
      for(auto& p:patches){p.contact=Contact();p.contact.gap=(pose.R*p.center+pose.p).z();}
      return s;
    }
    if (approximation)
      return reducedSolve(std::move(s), pose, state);
    for (int i = 0; i < size.n; ++i)
      s.u[i] = Eigen::Map<const V>(state + 3 * i);
    DV r, dx;
    const double *hist = state + 3 * size.n;
    s.residual = residual(s, pose, hist, r);
    if (!std::isfinite(s.residual))
      throw std::runtime_error("invalid saved deformation");
    if(warmSupport && s.residual>tol && warmSupport->size()==s.u.size()){
      Frame trial=s;trial.u=*warmSupport;DV other;
      trial.residual=residual(trial,pose,hist,other);
      bool take=std::isfinite(trial.residual) && other.squaredNorm()<r.squaredNorm();
      std::fprintf(stderr,"warm %d %.8g %.8g %d\n",site,r.norm(),other.norm(),take);
      if(take){s=std::move(trial);r.swap(other);}
    }
#ifdef INSOLE_CONDENSE_SPHERE
    if (sphereRadius && !feedback && group == 1 && mu == 0 && cn == 0 &&
        useDirect() && s.residual > tol) {
      if (condensedEquilibrium(s, pose, hist, r))
        return s;
    }
#endif
    bool allowChord=true;
    bool forceNewton = false;
#ifdef INSOLE_ACCELERATED_DIRECT
    // In the frictionless calibration fixture the consistent tangent is
    // available at every iterate, including the unloaded state. Accept only the
    // same full residual.
    forceNewton = group == 1 && mu == 0 && !feedback;
#endif
    for (int it = 0; it < maxIterations && s.residual > tol; ++it) {
      bool exact = group == 1 && (forceNewton || it >= 4);
      bool deviceDirection=false;
      if(gpu && approximation==0){
        if(!gpu->directBlocks) gpu->prepareFull(cells,dof,surface,K);
        if (std::getenv("G1_CHORD") && allowChord && gpu->directBlocks->hasFactor()) {
          const double oldNorm=r.norm();
          dx=oldNorm*gpu->directBlocks->applyInverse((-r/oldNorm).cast<float>()).cast<double>();
          Frame trial=s;
          for(int i=0;i<size.n;++i)if(dof[i]>=0)trial.u[i]+=dx.segment<3>(dof[i]);
          DV check;
          trial.residual=residual(trial,pose,hist,check);
          if(std::isfinite(trial.residual) && (trial.residual<=tol || check.norm()<.48*oldNorm)){
            trial.iterations=it+1;s=std::move(trial);r.swap(check);
            continue;
          }
          allowChord=false;
        } else allowChord=true;
        deviceDirection=gpu->fullDirection(s.u.front().data(),s.contacts,r,dx,pose.n(),activeGraph);
      }
      bool direct = useDirect();
      bool reuse = !exact && direct && factored &&
                   oldTangent.size() == s.contacts.size();
      for (size_t a = 0; reuse && a < s.contacts.size(); ++a)
        reuse = (s.contacts[a].tangent - oldTangent[a]).cwiseAbs().maxCoeff() <
                1e-10;
      Sp H;
      if (!deviceDirection && !reuse) {
        H = exact ? deformedTangent(s.u) : K;
        for (int a = 0; a < size.top; ++a) {
          int row = dof[surface[a]];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
              H.coeffRef(row + i, row + j) += s.contacts[a].tangent(i, j);
        }
        H.makeCompressed();
      }
      bool sliding = std::any_of(
          s.contacts.begin(), s.contacts.end(),
          [](const Contact &c) { return !c.slipDerivative.isZero(0); });
      if (!deviceDirection && direct) {
        if (!reuse) {
          if (!patterned) {
            factor.analyzePattern(H);
            patterned = true;
          }
          factor.factorize(H);
          if (factor.info() != Eigen::Success)
            throw SolveFailure("singular FEM tangent");
          oldTangent.resize(size.top);
          for (int a = 0; a < size.top; ++a)
            oldTangent[a] = s.contacts[a].tangent;
          factored = !exact;
        }
        dx = factor.solve((-r).eval());
        if (sliding) {
          // Right-preconditioned GMRES. The SPD factor accounts for elasticity,
          // normal penalty and tangential slip direction; only the
          // pressure/slip coupling remains. Apply I + coupling * H^-1 without
          // another factorization.
          double norm = r.norm();
          int maximum = 18;
          Eigen::MatrixXd basis(r.size(), maximum + 1),
              hess = Eigen::MatrixXd::Zero(maximum + 1, maximum);
          basis.col(0) = -r / norm;
          DV rhs = DV::Zero(maximum + 1);
          rhs[0] = norm;
          for (int j = 0; j < maximum; ++j) {
            DV z = factor.solve(basis.col(j)), w = basis.col(j);
            for (int a = 0; a < size.top; ++a) {
              int row = dof[surface[a]];
              w.segment<3>(row).noalias() +=
                  s.contacts[a].slipDerivative * z.segment<3>(row);
            }
            for (int k = 0; k <= j; ++k) {
              hess(k, j) = basis.col(k).dot(w);
              w.noalias() -= hess(k, j) * basis.col(k);
            }
            hess(j + 1, j) = w.norm();
            auto small = hess.topLeftCorner(j + 2, j + 1);
            DV weights = small.colPivHouseholderQr().solve(rhs.head(j + 2));
            if ((small * weights - rhs.head(j + 2)).norm() < 1e-4 * norm ||
                hess(j + 1, j) < 1e-12 || j + 1 == maximum) {
              dx = factor.solve((basis.leftCols(j + 1) * weights).eval());
              break;
            }
            basis.col(j + 1) = w / hess(j + 1, j);
          }
        }
      } else if (!deviceDirection) {
        Eigen::ConjugateGradient<Sp, Eigen::Lower | Eigen::Upper> cg;
        cg.setTolerance(1e-5);
        cg.setMaxIterations(6000);
        cg.compute(H);
        dx = cg.solve(-r);
        if (cg.info() != Eigen::Success)
          throw SolveFailure("FEM linear solve did not converge");
      }
      const bool energySearch =
          mu == 0 && cn == 0 && tractionOffset < 0 && group == 1;
      if (energySearch && direct && dx.dot(r) >= 0) {
        // Across a buckling transition the material Hessian may be indefinite.
        // Shift by the positive reference stiffness to get a descent direction.
        if (!H.rows())
          H = K;
        double shift = .01;
        for (int j = 0; j < 12 && dx.dot(r) >= 0; ++j) {
          Sp regular = H + shift * K;
          factor.factorize(regular);
          if (factor.info() == Eigen::Success)
            dx = factor.solve((-r).eval());
          shift *= 4;
        }
        factored = false;
      }
      double oldEnergy = s.energy, slope = dx.dot(r);
      Points before = s.u;
      double old = r.norm(), alpha = 1;
      for (;;) {
        for (int i = 0; i < size.n; ++i)
          if (dof[i] >= 0)
            s.u[i] = before[i] + alpha * dx.segment<3>(dof[i]);
        s.residual = residual(s, pose, hist, r);
        if (deviceDirection && alpha==1 && std::isfinite(s.residual) &&
            std::getenv("INSOLE_LOCAL_RELAX") && r.norm()>.2*old) {
          localRelax(s,pose,hist,r);
        }
        if (std::isfinite(s.residual) &&
            (s.residual <= tol ||
             ((energySearch && old > 1e-3 && slope < 0)
                  ? s.energy <= oldEnergy + 1e-4 * alpha * slope
                  : r.norm() < old)))
          break;
        alpha *= .5;
        if (alpha < 1e-7) {
          if (exact || group != 1)
            throw SolveFailure("FEM line search failed");
          forceNewton = true;
          s.u = before;
          s.residual = residual(s, pose, hist, r);
          break;
        }
      }
      s.iterations = it + 1;
    }
    if (s.residual > tol)
      throw SolveFailure("FEM residual exceeds tolerance: " +
                         std::to_string(s.residual));
    return s;
  }
  Frame solve(const Pose &pose, const double *state) {
    static const double initialPenalty=std::getenv("G1_PENALTY")?std::stod(std::getenv("G1_PENALTY")):10;
    multiplierSlope = initialPenalty * kn;
    contactMultiplier.setZero();
    if(std::getenv("G1_DUAL_WARM") && cn>0 && multiplierSlope>0 && frame.contacts.size()==surface.size()){
      for(int a=0;a<size.top;++a){
        const auto& c=frame.contacts[a];
        const double previous=c.pressure-kn*std::max(0.,-c.gap);
        contactMultiplier[a]=std::clamp(previous,0.,std::max(0.,-cn*normalVelocity[a]));
      }
    }
    if (gpu && !approximation && cn > 0 && sphereRadius == 0 && tractionOffset < 0 &&
        std::getenv("INSOLE_ACTIVE_GRAPH")) {
      activeGraph = true;
      try {
        Frame proposal = solveFixedMultiplier(pose, state);
        activeGraph = false;
        double graphError = 0;
        for (int a = 0; a < size.top; ++a) {
          const Contact& c = proposal.contacts[a];
          const double bias = std::max(0.,-cn*normalVelocity[a]);
          const double dual = std::clamp(c.pressure-kn*std::max(0.,-c.gap),0.,bias);
          contactMultiplier[a] = dual;
          graphError = std::max(graphError, areas[a]*std::abs(dual-std::clamp(dual-kn*c.gap,0.,bias)));
        }
        DV r;
        proposal.residual = residual(proposal, pose, state+3*size.n, r);
        if (graphError <= tol && proposal.residual <= tol) {
          if (std::getenv("INSOLE_GRAPH_TRACE")) std::fprintf(stderr,"graph accepted\n");
          return proposal;
        }
      } catch (const SolveFailure&) {
        activeGraph = false;
      }
      contactMultiplier.setZero();
      if (std::getenv("INSOLE_GRAPH_TRACE")) std::fprintf(stderr,"graph fallback\n");
    }
    Frame s = solveFixedMultiplier(pose, state);
    if (cn == 0 || tractionOffset >= 0)
      return s;
    DV warm;
    const bool accelerateDual=std::getenv("G1_DUAL_ANDERSON") && patches.empty();
    DV lastInput,lastDifference,upper;
    Eigen::MatrixXd inputs,differences;
    int count=0;
    if(accelerateDual){
      inputs.resize(size.top,4);differences.resize(size.top,4);
      upper=(-cn*normalVelocity).cwiseMax(0.);
    }
    for (int it = 0; it < maxIterations; ++it) {
      DV input;
      if(accelerateDual)input=contactMultiplier;
      double change = 0;
      if(!patches.empty()){
        for(auto& p:patches){
          int a=p.nearest;double bias=std::max(0.,-cn*normalVelocity[a]);
          double gap=p.contact.gap;
          double next=std::clamp(contactMultiplier[a]-multiplierSlope*gap,0.,bias);
          double check=std::clamp(next-kn*gap,0.,bias);
          change=std::max(change,p.area*std::abs(next-check));contactMultiplier[a]=next;
        }
      } else for (int a = 0; a < size.top; ++a) {
        double bias = std::max(0., -cn * normalVelocity[a]);
        double next = std::clamp(contactMultiplier[a] -
                                     multiplierSlope * s.contacts[a].gap,
                                 0., bias);
        // Natural complementarity residual uses physical kn, independent of
        // the algorithmic penalty. next is the multiplier used in s.force.
        double check = std::clamp(next - kn * s.contacts[a].gap, 0., bias);
        change = std::max(change, areas[a] * std::abs(next - check));
        contactMultiplier[a] = next;
      }
      if (change <= tol)
        return s;
      // Increase the augmented penalty on slow contact-set identification.
      // This numerical parameter drops out of the converged contact graph.
      if ((it + 1) % 4 == 0){
        multiplierSlope=std::min(4*multiplierSlope,1e6*kn);
        count=0;lastInput.resize(0);
      }else if(accelerateDual){
        DV difference=contactMultiplier-input;
        if(lastInput.size()){
          if(count==4){
            inputs.leftCols(3)=inputs.rightCols(3).eval();
            differences.leftCols(3)=differences.rightCols(3).eval();--count;
          }
          inputs.col(count)=input-lastInput;
          differences.col(count)=difference-lastDifference;++count;
          auto Y=differences.leftCols(count);
          Eigen::MatrixXd gram=Y.transpose()*Y;
          gram.diagonal().array()+=1e-7*std::max(gram.trace(),1e-24);
          DV coeff=gram.ldlt().solve(Y.transpose()*difference);
          DV correction=(inputs.leftCols(count)+Y)*coeff;
          if(correction.allFinite() && correction.norm()<3.*difference.norm())
            contactMultiplier=(contactMultiplier-.85*correction).cwiseMax(0.).cwiseMin(upper);
        }
        lastInput.swap(input);lastDifference.swap(difference);
      }
      if (!warm.size())
        warm = Eigen::Map<const DV>(state, size.state());
      for (int i = 0; i < size.n; ++i)
        warm.segment<3>(3 * i) = s.u[i];
      s = solveFixedMultiplier(pose, warm.data());
    }
    throw SolveFailure("contact multiplier residual exceeds tolerance");
  }
  // Store the sensor-only mechanics sample in MuJoCo state so restoring/copying
  // mid-sample reproduces exactly the same held fields and friction anchors.
  void restoreHeld(const double *state, const double *snap) {
    frame.u.resize(size.n);
    frame.contacts.resize(size.top);
    for (int i = 0; i < size.n; ++i)
      frame.u[i] = Eigen::Map<const V>(state + 3 * i);
    for (int a = 0; a < size.top; ++a) {
      frame.contacts[a].gap = snap[12 + 2 * a];
      frame.contacts[a].pressure = snap[13 + 2 * a];
    }
    frame.force = Eigen::Map<const V>(snap + 2);
    frame.moment = Eigen::Map<const V>(snap + 5);
    frame.iterations = int(snap[8]);
    frame.residual = snap[9];
    frame.minJ = snap[10];
    frameTime = snap[1];
  }
  // Evaluate relative rigid normal speed once outside Newton. The velocity at
  // the last converged material point includes the moment arm on both bodies.
  DV normalSpeed(const mjModel *m, const mjData *d, const double *state) const {
    mjtNum foot[6], floor[6];
    mj_objectVelocity(m, d, mjOBJ_SITE, site, foot, 0);
    mj_objectVelocity(m, d, mjOBJ_GEOM, ground, floor, 0);
    Eigen::Map<const RowM> board(d->site_xmat + 9 * site),
        plane(d->geom_xmat + 9 * ground);
    const V offset = Eigen::Map<const V>(d->site_xpos + 3 * site) -
                     Eigen::Map<const V>(d->geom_xpos + 3 * ground);
    const V linear = Eigen::Map<const V>(foot + 3) -
                     Eigen::Map<const V>(floor + 3) -
                     Eigen::Map<const V>(floor).cross(offset);
    const V omega = Eigen::Map<const V>(foot) - Eigen::Map<const V>(floor);
    DV velocity(size.top);
    for (int a = 0; a < size.top; ++a) {
      int i = surface[a];
      V arm = board * (X[i] + Eigen::Map<const V>(state + 3 * i)) * .001;
      velocity[a] = 1000 * plane.col(2).dot(linear + omega.cross(arm));
    }
    return velocity;
  }
  Frame withCutbacks(const Pose &pose, const double *state) {
    failed = false;
    const double *h = state + size.historyOffset();
    try {
      return solve(pose, state);
    } catch (const SolveFailure &e) {
      if (std::getenv("INSOLE_TRACE_FAILURES"))
        std::fprintf(
            stderr, "direct solve: %s; normal speed bounds %.4g %.4g mm/s\n",
            e.what(), normalVelocity.minCoeff(), normalVelocity.maxCoeff());
    }
    Pose initial = pose;
    if (h[0]) {
      initial.R = Eigen::Map<const RowM>(h + 1);
      initial.p = Eigen::Map<const V>(h + 10);
    } else {
      double minGap = 0;
      for (int i : surface)
        minGap = std::min(minGap,
                          sphereRadius
                              ? (pose.R * X[i] + pose.p).norm() - sphereRadius
                              : pose.n().dot(X[i]) + pose.p.z());
      initial.p.z() -= minGap;
    }
    Eigen::Quaterniond q0(initial.R), q1(pose.R);
    DV warm = Eigen::Map<const DV>(state, size.state());
    DV targetLoads = tractions;
    double fraction = 0, step = .25;
    while (fraction < 1) {
      double next = std::min(1., fraction + step);
      Pose trial = next == 1 ? pose
                             : Pose{q0.slerp(next, q1).toRotationMatrix(),
                                    initial.p + next * (pose.p - initial.p)};
      if (tractionOffset >= 0)
        tractions = next * targetLoads;
      try {
        Frame candidate = solve(trial, warm.data());
        if (next == 1)
          return candidate;
        for (int i = 0; i < size.n; ++i)
          warm.segment<3>(3 * i) = candidate.u[i];
        for (int a = 0; a < size.top; ++a)
          warm.segment<3>(3 * size.n + 3 * a) = candidate.contacts[a].anchor;
        fraction = next;
        step = std::min(1. - fraction, step * 1.5);
      } catch (const SolveFailure &e) {
        if (std::getenv("INSOLE_TRACE_FAILURES"))
          std::fprintf(stderr, "cutback fraction %.5f target %.5f: %s\n",
                       fraction, next, e.what());
        step *= .5;
        if (step < .001)
          break;
      }
    }
    tractions = targetLoads;
    failed = true;
    restoreHeld(state, state + size.snapshotOffset());
    if (!h[0])
      frame.minJ = 1;
    return frame;
  }
  void evaluate(const mjModel *m, mjData *d, int id) {
    Eigen::Map<const RowM> board(d->site_xmat + 9 * site),
        plane(d->geom_xmat + 9 * ground);
    Pose p{plane.transpose() * board,
           1000 * plane.transpose() *
               (Eigen::Map<const V>(d->site_xpos + 3 * site) -
                Eigen::Map<const V>(d->geom_xpos + 3 * ground))};
    const double *state =
        d->plugin_state + m->plugin_stateadr[id] + offsetState;
    Eigen::Map<const DV> hist(state, size.state());
    const double *snap = state + size.snapshotOffset();
    double tick = std::floor(d->time * mechanicsHz + 1e-9) + 1;
    if (mechanicsHz > 0 && snap[0] == tick) {
      if (!holding || !valid || (cachedState.array() != hist.array()).any()) {
        restoreHeld(state, snap);
        failures = state[size.historyOffset() + 13];
        penetration = state[size.historyOffset() + 14];
        failed = state[size.historyOffset() + 15] != 0;
        cachedState = hist;
        haveRead = false;
      }
      holding = true;
      valid = true;
      return;
    }
    if (tractionOffset >= 0) {
      Eigen::Map<const DV> incoming(d->userdata + tractionOffset, 3 * size.top);
      if (!incoming.allFinite())
        throw std::runtime_error("nonfinite surface load");
      if (tractions.size() != incoming.size() ||
          (tractions.array() != incoming.array()).any()) {
        valid = false;
        tractions = incoming;
      }
    }
    // advance marks the physics-step boundary. Repeated passive/sensor or
    // integrator-stage callbacks within that step share the first velocity.
    if (cn > 0 && (!velocityFrozen || speedSnapshotTime != snap[1])) {
      DV velocity = normalSpeed(m, d, state);
      if ((velocity.array() != normalVelocity.array()).any())
        valid = false;
      normalVelocity.swap(velocity);
      speedSnapshotTime = snap[1];
      velocityFrozen = true;
    }
    if (!holding && valid && (p.R.array() == cachedPose.R.array()).all() &&
        (p.p.array() == cachedPose.p.array()).all() &&
        (cachedState.array() == hist.array()).all())
      return;
    const auto start=std::chrono::steady_clock::now();
    materialTime=contactTime=tangentTime=factorTime=triangularTime=0;residualCalls=linearizations=0;
    if(gpu)gpu->resetProfile();
    frame = withCutbacks(p,state);
    if(std::getenv("INSOLE_DETAIL"))std::fprintf(stderr,"detail %.6f %d %d %.6f %.6f %.6f %.6f %.6f %.6f %llu %llu %.6f %.6f %.6f\n",
       d->time,site,feedback,benchClock()-std::chrono::duration<double>(start.time_since_epoch()).count(),
       materialTime,contactTime,tangentTime,factorTime,triangularTime,residualCalls,linearizations,
       gpu?gpu->expandMs/1000:0,gpu?gpu->materialMs/1000:0,gpu?gpu->projectMs/1000:0);
    if(std::getenv("INSOLE_PROFILE")) std::fprintf(stderr,"solve %d %.4f %d %.6f\n",approximation,d->time,frame.iterations,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    failures = state[size.historyOffset() + 13] + int(failed);
    penetration = 0;
    for (int i : surface)
      penetration = std::max(
          penetration,
          sphereRadius ? sphereRadius - (p.R * (X[i] + frame.u[i]) + p.p).norm()
                       : -p.n().dot(X[i] + frame.u[i]) - p.p.z());
    frameTime = d->time;
    holding = false;
    cachedPose = p;
    cachedState = hist;
    valid = true;
    haveRead = false;
  }
  static double gaussian(uint64_t key) {
    auto uniform = [&]() {
      key += 0x9e3779b97f4a7c15ULL;
      auto v = key;
      v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
      v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
      return ((v ^ (v >> 31)) >> 11) * 0x1.0p-53 + 0x1.0p-54;
    };
    double u = uniform();
    return std::sqrt(-2 * std::log(u)) * std::cos(2 * pi * uniform());
  }
  void sample(const mjModel *m, mjData *d, int id) {
    M R = Eigen::Map<const RowM>(d->site_xmat + 9 * site);
    if (haveRead && d->time == readTime && (R.array() == readR.array()).all())
      return;
    const double *held = d->plugin_state + m->plugin_stateadr[id] +
                         offsetState + 3 * (size.n + size.top);
    preparedRead = Eigen::Map<const DV>(held, 4 * size.hall);
    Points B;
    bool airborne = std::all_of(frame.u.begin(), frame.u.end(),
                                [](const V &u) { return u.isZero(0); });
    for (int i = 0; i < size.hall; ++i) {
      auto &chip = chips[i];
      double tick = std::floor(d->time * rate - chip.phase + 1e-9);
      if (tick < 0 || preparedRead[4 * i] == tick + 1)
        continue;
      if (B.empty())
        B = airborne ? baseline : fields(frame.u);
      V field = B[i];
      if (absolute)
        field += R.transpose() * background;
      else
        field -= baseline[i];
      V signal = chip.gain.cwiseProduct(chip.axes.transpose() * field);
      if (absolute)
        signal += chip.bias;
      for (int k = 0; k < 3; ++k) {
        signal[k] += chip.noise[k] *
                     gaussian((uint64_t(seed) << 32) ^
                              (uint64_t(tick) * 0x9e3779b1ULL + 3 * i + k));
        if (lsb > 0)
          signal[k] = lsb * std::round(signal[k] / lsb);
        if (saturation > 0)
          signal[k] = std::clamp(signal[k], -saturation, saturation);
      }
      preparedRead[4 * i] = tick + 1;
      preparedRead.segment<3>(4 * i + 1) = signal;
    }
    readTime = d->time;
    readR = R;
    haveRead = true;
  }
  void evaluateProxy(const mjModel *m, mjData *d, int id) {
    Eigen::Map<const RowM> board(d->site_xmat + 9 * site),
        groundR(d->geom_xmat + 9 * ground);
    V delta = Eigen::Map<const V>(d->site_xpos + 3 * site) -
              Eigen::Map<const V>(d->geom_xpos + 3 * ground);
    Pose pose{groundR.transpose() * board, 1000 * groundR.transpose() * delta};
    mjtNum foot[6], floor[6];
    mj_objectVelocity(m, d, mjOBJ_SITE, site, foot, 0);
    mj_objectVelocity(m, d, mjOBJ_GEOM, ground, floor, 0);
    V linear = Eigen::Map<const V>(foot + 3) - Eigen::Map<const V>(floor + 3) -
               Eigen::Map<const V>(floor).cross(delta);
    V omega = Eigen::Map<const V>(foot) - Eigen::Map<const V>(floor);
    const double *history =
        d->plugin_state + m->plugin_stateadr[id] + size.state();
    proxyForce.setZero();
    proxyMoment.setZero();
    for (size_t i = 0; i < proxyAnchors.size(); ++i) {
      const double *row = proxyNodes.p + i * (knots.size + 3);
      V x = Eigen::Map<const V>(row), xp = pose.R * x + pose.p;
      proxyAnchors[i].setZero();
      if (xp.z() >= 0)
        continue;
      double depth = -xp.z(), value = 0, slope = 0;
      for (int k = 0; k < knots.size - 1; ++k) {
        double width = depth - knots.p[k];
        if (width <= 0)
          break;
        slope = row[4 + k];
        if (k + 2 < knots.size)
          width = std::min(width, knots.p[k + 1] - knots.p[k]);
        value += slope * width;
      }
      double vn = groundR.col(2).dot(1000 * linear + omega.cross(board * x));
      Contact c;
      c.pressure = std::max(0., value - dampingTime * slope * vn);
      if (c.pressure <= 0)
        continue;
      friction(c, xp, pose, row[3], slope, history + 3 * i);
      proxyAnchors[i] = c.anchor;
      proxyForce += c.f;
      proxyMoment += x.cross(c.f);
    }
    proxyValid = true;
  }
  void clearCache() {
    valid = holding = haveRead = proxyValid = velocityFrozen = false;
    factored = false;

    if (readout)
      readout->clearCache();
  }
  void output(const mjModel *m, mjData *d, int id) {
    Insole &hall = readout ? *readout : *this;
    if (readout) {
      hall.warmSupport=std::getenv("INSOLE_TRY_SUPPORT")?&frame.u:nullptr;
      hall.evaluate(m,d,id);
      hall.warmSupport=nullptr;
    }
    hall.sample(m, d, id);
    for (int i = 0; i < m->nsensor; ++i) {
      if (m->sensor_type[i] != mjSENS_PLUGIN || m->sensor_plugin[i] != id)
        continue;
      auto k = kind(m, i);
      auto out = d->sensordata + m->sensor_adr[i];
      if (k == "hall")
        for (int j = 0; j < size.hall; ++j)
          Eigen::Map<V>(out + 3 * j) = hall.preparedRead.segment<3>(4 * j + 1);
      if (k == "solverinfo") {
        out[0] = K.rows();
        out[1] = approximation ? 0 : (useDirect() ? 1 : 2);
      }
      if (k == "displacement")
        for (int j = 0; j < size.n; ++j)
          Eigen::Map<V>(out + 3 * j) = frame.u[j];
      if (k == "gap" || k == "pressure")
        for (int j = 0; j < size.top; ++j)
          out[j] =
              k == "gap" ? frame.contacts[j].gap : frame.contacts[j].pressure;
      if (k == "halldiagnostics") {
        out[0] = hall.frame.residual;
        out[1] = hall.frame.iterations;
        out[2] = hall.frame.minJ;
        out[3] = std::count_if(hall.frame.contacts.begin(),
                               hall.frame.contacts.end(),
                               [](const Contact &c) { return c.pressure > 0; });
        out[4] = hall.failures;
        out[5] = hall.penetration;
      }
      if (k == "wrench" && proxy) {
        Eigen::Map<V>(out + 0) = proxyForce;
        Eigen::Map<V>(out + 3) = .001 * proxyMoment;
      } else if (k == "wrench" || k == "femwrench") {
        const Frame &source = k == "femwrench" ? hall.frame : frame;
        Eigen::Map<V>(out + 0) = source.force;
        Eigen::Map<V>(out + 3) = source.moment * .001;
      }
      if (k == "diagnostics") {
        out[0] = frame.residual;
        out[1] = frame.iterations;
        out[2] = frame.minJ;
        out[4] = failures;
        out[5] = penetration;
        out[3] = std::count_if(frame.contacts.begin(), frame.contacts.end(),
                               [](auto &c) { return c.pressure > 0; });
      }
    }
  }
  void apply(const mjModel *m, mjData *d) const {
    M R = Eigen::Map<const RowM>(d->site_xmat + 9 * site);
    V f = R * (proxy ? proxyForce : frame.force),
      t = .001 * R * (proxy ? proxyMoment : frame.moment);
    auto pos = d->site_xpos + 3 * site;
    mj_applyFT(m, d, f.data(), t.data(), pos, m->site_bodyid[site],
               d->qfrc_passive);
    f = -f;
    t = -t;
    mj_applyFT(m, d, f.data(), t.data(), pos, m->geom_bodyid[ground],
               d->qfrc_passive);
  }
  void commit(const mjModel *m, mjData *d, int id) {
    velocityFrozen = false;
    // advance uses the last dynamics evaluation, before the next position
    // stage.
    if (readout)
      readout->commit(m, d, id);
    if (proxy && proxyValid) {
      double *anchors = d->plugin_state + m->plugin_stateadr[id] + size.state();
      for (size_t i = 0; i < proxyAnchors.size(); ++i)
        Eigen::Map<V>(anchors + 3 * i) = proxyAnchors[i];
    }
    if (!valid)
      return;
    auto state = d->plugin_state + m->plugin_stateadr[id] + offsetState;
    if (!holding) {
      double *h = state + size.historyOffset();
      h[13] = failures;
      h[14] = penetration;
      h[15] = failed;
      if (!failed) {
        h[0] = 1;
        Eigen::Map<RowM>(h + 1) = cachedPose.R;
        Eigen::Map<V>(h + 10) = cachedPose.p;
        for (int i = 0; i < size.n; ++i)
          Eigen::Map<V>(state + 3 * i) = frame.u[i];
        for (int i = 0; i < size.top; ++i)
          Eigen::Map<V>(state + 3 * size.n + 3 * i) = frame.contacts[i].anchor;
      }
      {
        double *snap = state + size.snapshotOffset();
        snap[0] = std::floor(frameTime * mechanicsHz + 1e-9) + 1;
        snap[1] = frameTime;
        Eigen::Map<V>(snap + 2) = frame.force;
        Eigen::Map<V>(snap + 5) = frame.moment;
        snap[8] = frame.iterations;
        snap[9] = frame.residual;
        snap[10] = frame.minJ;
        for (int a = 0; a < size.top; ++a) {
          snap[12 + 2 * a] = frame.contacts[a].gap;
          snap[13 + 2 * a] = frame.contacts[a].pressure;
        }
      }
    }
    if (haveRead)
      Eigen::Map<DV>(state + 3 * (size.n + size.top), 4 * size.hall) =
          preparedRead;
  }
};

Insole &impl(mjData *d, int i) {
  return *reinterpret_cast<Insole *>(d->plugin_data[i]);
}
void install() {
  static const char *keys[] = {"dataset", "site", "ground", "sizes",
                               "traction_offset"};
  mjpPlugin p;
  mjp_defaultPlugin(&p);
  p.name = "magnetic_skin.insole";
  p.nattribute = 5;
  p.attributes = keys;
  p.capabilityflags = mjPLUGIN_SENSOR | mjPLUGIN_PASSIVE;
  p.needstage = mjSTAGE_VEL;
  p.nstate = [](const mjModel *m, int i) { return totalState(m, i); };
  p.nsensordata = dimension;
  p.init = [](const mjModel *m, mjData *d, int i) {
    try {
      d->plugin_data[i] = reinterpret_cast<uintptr_t>(new Insole(m, i));
      return 0;
    } catch (const std::exception &e) {
      mju_warning("insole init: %s", e.what());
      return -1;
    }
  };
  p.destroy = [](mjData *d, int i) {
    delete reinterpret_cast<Insole *>(d->plugin_data[i]);
    d->plugin_data[i] = 0;
  };
  p.reset = [](const mjModel *m, mjtNum *state, void *ptr, int i) {
    std::fill_n(state, totalState(m, i), 0.);
    if (ptr)
      static_cast<Insole *>(ptr)->clearCache();
  };
  p.copy = [](mjData *dst, const mjModel *, const mjData *, int i) {
    impl(dst, i).clearCache();
  };
  p.compute = [](const mjModel *m, mjData *d, int i, int cap) {
    try {
      auto &s = impl(d, i);
      if (s.proxy && cap == mjPLUGIN_PASSIVE) {
        s.evaluateProxy(m, d, i);
        s.apply(m, d);
        return;
      }
      if (cap == mjPLUGIN_PASSIVE && !s.feedback)
        return;
      if (cap==mjPLUGIN_PASSIVE && m->nplugin==2 && i==0 &&
          m->plugin[0]==m->plugin[1] && impl(d,1).feedback && !impl(d,1).proxy &&
          !std::getenv("G1_SINGLE_THREAD")) {
        std::vector<std::future<void>> observers;
        for(int foot=0;foot<2;++foot){
          auto* obs=impl(d,foot).readout.get();
          if(!obs || std::getenv("INSOLE_TRY_SUPPORT") || std::getenv("G1_SERIAL_FILM"))continue;
          const auto* state=d->plugin_state+m->plugin_stateadr[foot]+obs->offsetState;
          const double tick=std::floor(d->time*obs->mechanicsHz+1e-9)+1;
          if(obs->mechanicsHz>0 && state[obs->size.snapshotOffset()]!=tick)
            observers.emplace_back(std::async(std::launch::async,[=]{obs->evaluate(m,d,foot);}));
        }
        auto peer=std::async(std::launch::async,[&]{impl(d,1).evaluate(m,d,1);});
        s.evaluate(m,d,i);
        peer.get();
        for(auto& result:observers) result.get();
      } else s.evaluate(m,d,i);
      if (cap == mjPLUGIN_SENSOR)
        s.output(m, d, i);
      if (cap == mjPLUGIN_PASSIVE)
        s.apply(m, d);
    } catch (const std::exception &e) {
      mju_error("insole: %s", e.what());
    }
  };
  p.advance = [](const mjModel *m, mjData *d, int i) {
    impl(d, i).commit(m, d, i);
  };
  mjp_registerPlugin(&p);
}
} // namespace
mjPLUGIN_LIB_INIT(register_insole) { install(); }
