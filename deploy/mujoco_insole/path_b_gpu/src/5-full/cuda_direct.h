#pragma once
#include <Eigen/Sparse>
#include <cuda_runtime_api.h>
#include <cudss.h>
#include <stdexcept>
#include <string>
#include <vector>
class InsoleCudaFactor {
  cudssHandle_t handle = nullptr;
  cudssConfig_t config = nullptr;
  cudssData_t data = nullptr;
  cudssMatrix_t A = nullptr, X = nullptr, B = nullptr;
  int *rows = nullptr, *cols = nullptr, n = 0;
  double *vals = nullptr, *rhs = nullptr, *sol = nullptr;
  std::vector<int> slots;
  std::vector<double> values;
  Eigen::ComputationInfo status = Eigen::Success;
  static void ok(cudaError_t e) {
    if (e != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(e));
  }
  static void ok(cudssStatus_t e) {
    if (e != CUDSS_STATUS_SUCCESS)
      throw std::runtime_error("cuDSS error " + std::to_string(int(e)));
  }
  void phase(cudssPhase_t phase) {
    ok(cudssExecute(handle, phase, config, data, A, X, B));
    ok(cudaDeviceSynchronize());
  }

public:
  ~InsoleCudaFactor() {
    if (A)
      cudssMatrixDestroy(A);
    if (X)
      cudssMatrixDestroy(X);
    if (B)
      cudssMatrixDestroy(B);
    if (data)
      cudssDataDestroy(handle, data);
    if (config)
      cudssConfigDestroy(config);
    if (handle)
      cudssDestroy(handle);
    cudaFree(rows);
    cudaFree(cols);
    cudaFree(vals);
    cudaFree(rhs);
    cudaFree(sol);
  }
  void analyzePattern(const Eigen::SparseMatrix<double> &h) {
    n = h.rows();
    std::vector<int> ia(n + 1), ja;
    for (int col = 0; col < n; ++col) {
      ia[col] = int(ja.size());
      for (int i = h.outerIndexPtr()[col];
           i < h.outerIndexPtr()[col + 1] && h.innerIndexPtr()[i] <= col; ++i) {
        slots.push_back(i);
        ja.push_back(h.innerIndexPtr()[i]);
      }
    }
    ia[n] = int(ja.size());
    values.resize(ja.size());
    for (size_t i = 0; i < slots.size(); ++i)
      values[i] = h.valuePtr()[slots[i]];
    ok(cudaMalloc((void **)&rows, ia.size() * sizeof(int)));
    ok(cudaMalloc((void **)&cols, ja.size() * sizeof(int)));
    ok(cudaMalloc((void **)&vals, values.size() * sizeof(double)));
    ok(cudaMalloc((void **)&rhs, n * sizeof(double)));
    ok(cudaMalloc((void **)&sol, n * sizeof(double)));
    ok(cudaMemcpy(rows, ia.data(), ia.size() * sizeof(int),
                  cudaMemcpyHostToDevice));
    ok(cudaMemcpy(cols, ja.data(), ja.size() * sizeof(int),
                  cudaMemcpyHostToDevice));
    ok(cudaMemcpy(vals, values.data(), values.size() * sizeof(double),
                  cudaMemcpyHostToDevice));
    ok(cudssCreate(&handle));
    ok(cudssConfigCreate(&config));
    ok(cudssDataCreate(handle, &data));
    ok(cudssMatrixCreateCsr(
        &A, n, n, ja.size(), rows, nullptr, cols, vals, CUDSS_R_32I, CUDSS_R_32I,
        CUDSS_R_64F, CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_LOWER, CUDSS_BASE_ZERO));
    ok(cudssMatrixCreateDn(&X, n, 1, n, sol, CUDSS_R_64F,
                           CUDSS_LAYOUT_COL_MAJOR));
    ok(cudssMatrixCreateDn(&B, n, 1, n, rhs, CUDSS_R_64F,
                           CUDSS_LAYOUT_COL_MAJOR));
    phase(CUDSS_PHASE_ANALYSIS);
  }
  void factorize(const Eigen::SparseMatrix<double> &h) {
    for (size_t i = 0; i < slots.size(); ++i)
      values[i] = h.valuePtr()[slots[i]];
    ok(cudaMemcpy(vals, values.data(), values.size() * sizeof(double),
                  cudaMemcpyHostToDevice));
    phase(CUDSS_PHASE_FACTORIZATION);
    int facts = 0;
    size_t written = 0;
    ok(cudssDataGet(handle, data, CUDSS_DATA_INFO, &facts, sizeof(facts),
                    &written));
    status = facts == 0 ? Eigen::Success : Eigen::NumericalIssue;
  }
  Eigen::ComputationInfo info() const { return status; }
  Eigen::VectorXd solve(const Eigen::VectorXd &b) {
    ok(cudaMemcpy(rhs, b.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    phase(CUDSS_PHASE_SOLVE);
    Eigen::VectorXd x(n);
    ok(cudaMemcpy(x.data(), sol, n * sizeof(double), cudaMemcpyDeviceToHost));
    return x;
  }
};
