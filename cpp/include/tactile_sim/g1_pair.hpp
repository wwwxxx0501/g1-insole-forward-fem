#pragma once
#include <cuda_runtime_api.h>

namespace tactile {

// One G1 pair. The caller owns the streams, graph executables, and device buffers.
// Support updates both feet at each step. The Hall graph reads the committed state.
struct PairedGraphSession {
    cudaStream_t main;
    cudaStream_t feet[2];
    cudaGraphExec_t support[2];
    cudaGraphExec_t hall[2];
    void* pose_device;    // Two poses, each 12 floats.
    void* result_device;  // 38 doubles plus 224 three-axis fields on magnetic steps.
};

}  // namespace tactile

// Pinned host buffers and events must remain valid until the call returns.
// The four timeline events bracket upload, work, and download. Each foot signals done.
extern "C" cudaError_t pair_step(const tactile::PairedGraphSession* session,
                                 const void* pose, void* result, int read_hall,
                                 cudaEvent_t stages[4], cudaEvent_t done[2]);
