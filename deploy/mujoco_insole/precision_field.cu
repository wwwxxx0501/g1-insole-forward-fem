// Stream bounded source batches; all dot products and reductions use doubles.
// Build: nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC precision_field.cu -o
// field_cuda.so
#include <algorithm>
#include <cuda_runtime.h>
#include <vector>
constexpr int threads = 128;
__global__ void field_blocks(const double *pos, const double *moment,
                             const double *obs, int n, double *out) {
  __shared__ double sum[3][threads];
  int k = blockIdx.x * threads + threadIdx.x, j = blockIdx.y;
  double v[3] = {};
  if (k < n) {
    double r[3], rr = 0, mr = 0;
    for (int a = 0; a < 3; ++a) {
      r[a] = obs[3 * j + a] - pos[3 * k + a];
      rr += r[a] * r[a];
      mr += r[a] * moment[3 * k + a];
    }
    double inv = 1. / (rr * sqrt(rr));
    for (int a = 0; a < 3; ++a)
      v[a] = (3. * mr * r[a] / rr - moment[3 * k + a]) * inv;
  }
  for (int a = 0; a < 3; ++a)
    sum[a][threadIdx.x] = v[a];
  __syncthreads();
  for (int offset = threads / 2; offset; offset /= 2) {
    if (threadIdx.x < offset)
      for (int a = 0; a < 3; ++a)
        sum[a][threadIdx.x] += sum[a][threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int a = 0; a < 3; ++a)
      out[(j * gridDim.x + blockIdx.x) * 3 + a] = sum[a][0];
}
struct Device {
  double *p = nullptr;
  ~Device() { cudaFree(p); }
  cudaError_t alloc(size_t n) { return cudaMalloc(&p, n * sizeof(double)); }
};
#define CHECK(x)                                                               \
  do {                                                                         \
    cudaError_t err = (x);                                                     \
    if (err != cudaSuccess)                                                    \
      return err;                                                              \
  } while (0)
extern "C" int dipole_field(const double *pos, const double *moment, int n,
                            const double *obs, int chips, double *result) {
  Device p, m, o, w;
  int blocks = (n + threads - 1) / threads;
  size_t totals = size_t(blocks) * chips * 3;
  CHECK(p.alloc(3 * n));
  CHECK(m.alloc(3 * n));
  CHECK(o.alloc(3 * chips));
  CHECK(w.alloc(totals));
  CHECK(cudaMemcpy(p.p, pos, n * 3 * sizeof(double), cudaMemcpyHostToDevice));
  CHECK(
      cudaMemcpy(m.p, moment, n * 3 * sizeof(double), cudaMemcpyHostToDevice));
  CHECK(
      cudaMemcpy(o.p, obs, chips * 3 * sizeof(double), cudaMemcpyHostToDevice));
  field_blocks<<<dim3(blocks, chips), threads>>>(p.p, m.p, o.p, n, w.p);
  CHECK(cudaGetLastError());
  std::vector<double> partial(totals);
  CHECK(cudaMemcpy(partial.data(), w.p, totals * sizeof(double),
                   cudaMemcpyDeviceToHost));
  std::fill(result, result + 3 * chips, 0.);
  for (int j = 0; j < chips; ++j)
    for (int b = 0; b < blocks; ++b)
      for (int a = 0; a < 3; ++a)
        result[3 * j + a] += partial[(j * blocks + b) * 3 + a];
  return 0;
}
