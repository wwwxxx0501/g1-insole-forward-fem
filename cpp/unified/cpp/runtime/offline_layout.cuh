#pragma once
#include <cuda_runtime.h>
#include <cudss.h>
#include "assembly_layout.cuh"
struct LinearMemory {
 int nfull,nnz;
 const int *order,*ip,*col,*face_free;
 float *blocks,*values,*b,*direct_x;
 double *comm,*trial,*gaps,*stats;
 cudssHandle_t handle; cudssConfig_t config; cudssData_t data;
 cudssMatrix_t matrix,xmat,bmat;
 int analyzed;
};
struct NewtonRow {double residual,l2,J,d,defect,du,scale;int backtracks;};
struct NewtonLog {int status,nit,direct_solves,syncs;NewtonRow rows[96];};
struct TangentBuffers {
 const int *patch_slots,*tet_slots,*face_slots;
 const float *grad,*vol,*mu,*lam;
 float *u_free,*patch,*energy,*jac,*blocks;
 int nblocks;
};
extern "C" int native_nonlinear(const Layout*,const void*,LinearMemory*,NewtonLog*,cudaStream_t);

extern "C" int native_nonlinear_budget(const Layout*,const void*,LinearMemory*,NewtonLog*,cudaStream_t,int);
