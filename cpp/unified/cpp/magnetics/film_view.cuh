#pragma once
#include <cuda_runtime.h>
namespace tactile {
struct FilmSource {
  float period_mm, direction_x, direction_y, phase_rad;
  float amplitudes_T[6]; // sin/cos pairs along wave, sheet normal, transverse
  int polar_rotation;
};
struct FilmDipoleView {
  const float3* centers_mm;
  const float3* moments_uT_mm3;
  int count;
  cudaEvent_t ready;
};
// Source to receiving pad frame. Row major orthonormal rotation.
struct RelativePose {float r[9]; float t_mm[3];};
enum class MomentLaw : int { Deformation=0, PolarRotation=1 };
}

namespace tactile {
// Reference-space buckets. Tiles store a permutation of source indices.
// The far field of the undeformed film is retained in baseline_T.
struct LocalHall {
 int tiles{};const int *order{},*start{},*size{},*ptr{},*chips{};
 float3 *rest{},*rest_moment{},*baseline_T{},*partials{};
 const int *chip_offsets{},*chip_entries{};
};
}
