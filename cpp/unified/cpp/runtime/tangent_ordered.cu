#include <cuda_runtime.h>
#include "assembly_layout.cuh"
#include "../contact/mesh_context.cuh"
#include "../contact/moving_tangent.cuh"
#include "../contact/search_projection.cuh"
extern "C" __global__ void mesh_exact_primitives_eval(Layout);
extern "C" __global__ void mesh_pure_fast_eval(Layout);
extern "C" __global__ void mesh_pure_curved_eval(Layout);
extern "C" __global__ void yeoh_tangent(int,const int*,const int*,const float*,const float*,const double*,float,float*);
extern "C" __global__ void elastic_pairs(int,const int*,const int*,const int*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int);
extern "C" __global__ void prism_elastic_pairs(int,const int*,const int*,const int*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int);
extern "C" __global__ void damped_patch_pairs(int,const int*,const int*,const int*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,const double*,const int*,const int*,float);
extern "C" __global__ void prism_damped_patch_pairs(int,const int*,const int*,const int*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,const double*,const int*,const int*,float);
extern "C" __global__ void damped_patch_with_diagonal(int,const int*,const int*,const int*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,const double*,const int*,const int*,float,float*);
extern "C" __global__ void prism_damped_patch_with_diagonal(int,const int*,const int*,const int*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,const double*,const int*,const int*,float,float*);
struct TangentBuffers {
 const int *patch_slots,*tet_slots,*face_slots;
 const float *grad,*vol,*mu,*lam;
 float *u_free,*patch,*energy,*jac,*blocks;
 int nblocks;
};
#include "ordered_tangent.cuh"
#include "fbar_stab.cuh"
__global__ void gather32(int n,const int* ids,const double* u,float* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=float(u[3*ids[i/3]+i%3]);
}
__global__ void add_patch_blocks(int n,const int* slots,const float* local,float* values){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int blk=slots[i/9];if(blk>=0)atomicAdd(values+9*blk+i%9,local[i]);
}
// Nonlinear objective viscosity. Shared kinematic factors are calculated once
// per tetrahedron; its four-by-four nodal derivative blocks are independent.
__global__ void kv_blocks(int nt,const int* tet,const int* mat,const float* G,const float* vol,
 const double* q,const double* prev,float eta,const int* slots,float* K){
 int e=blockIdx.x,l=threadIdx.x;if(e>=nt || mat[e]!=0 || eta==0.f)return;
 __shared__ float F[9],prior[9],C[9],FF[9];
 if(l<9){
  int a=l/3,b=l%3;float x=(a==b),y=x;
  for(int k=0;k<4;k++){int id=tet[4*e+k];float g=G[12*e+3*k+b];x=fmaf(float(q[3*id+a]),g,x);y=fmaf(float(prev[3*id+a]),g,y);}
  F[l]=x;prior[l]=y;
 }
 __syncthreads();
 if(l<9){int a=l/3,b=l%3;float cd=0,ff=0;
  for(int k=0;k<3;k++){cd+=F[3*k+a]*F[3*k+b]-prior[3*k+a]*prior[3*k+b];ff=fmaf(F[3*a+k],F[3*b+k],ff);}
  C[l]=cd;FF[l]=ff;
 }
 __syncthreads();
 for(int i=l;i<144;i+=blockDim.x){
  int entry=i/9,comp=i%9,slot=slots[16*e+entry];if(slot<0)continue;
  int a=entry/4,b=entry%4,h=comp/3,j=comp%3;float val=0;
  for(int m=0;m<3;m++)for(int n=0;n<3;n++)
   val+=G[12*e+3*a+m]*G[12*e+3*b+n]*((h==j?C[3*n+m]:0)+F[3*h+n]*F[3*j+m]+(m==n?FF[3*h+j]:0));
  K[144*e+i]=val*eta*vol[e];
 }
}
template<class Sample>
__global__ void contact_blocks(int faces,int order,const int* slots,const double* weights,const Sample* local,float* K,const int* inactive,const unsigned long long* mask,const double* mesh_shape){
 int face=blockIdx.x;int l=threadIdx.x;if(face>=faces||l>=81)return;
 if(mesh_shape){auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(mesh_shape[1]));if(c->pure_ipc){K[81*face+l]=c->prim_hess[81*face+l];return;}}
 if(inactive && inactive[face]){K[81*face+l]=0.f;return;}
 if(tactile::mesh::no_current_pairs(mesh_shape,face)){K[81*face+l]=0.f;return;}
 int ab=l/9,comp=l%9,s=slots[9*face+ab];if(s<0)return;float val=0;
 auto add=[&](int j){int k=face*order+j;val=fmaf(float(weights[4*k+ab/3])*float(weights[4*k+ab%3]),float(local[9*k+comp]),val);};
 if(!mask){for(int j=0;j<order;++j)add(j);}
 else{
  const int base=order-91;
  for(int j=0;j<base;++j)add(j);
  for(int role=0;role<2;++role){
   auto active=mask[face];while(active){int j=__ffsll(active)-1;add(base+role*44+j);active&=active-1;}
  }
  for(int j=order-3;j<order;++j)add(j);
 }
 if(mesh_shape){auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(mesh_shape[1]));if(c->exact_ipc)val+=c->prim_hess[81*face+l];}
 K[81*face+l]=val;
}
// The analytic contact derivative cache is produced by equilibrium_witness at
// precisely the same state. This path reuses it rather than resampling the surface.
__global__ void reduce_blocks(int n,int patch_end,int tet_end,const int* offsets,const int* entries,
 const float* patch,const float* viscous,const float* contact,float* output,const double* plane_H,bool include_tet,const int* surf_of_block,const float* areas,const float* samples){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=9*n)return;
 int block=i/9,c=i%9;float total=0;
 for(int j=offsets[block];j<offsets[block+1];++j){int e=entries[j];
  if(e<patch_end)total+=patch[9*e+c];else if(e<tet_end){if(include_tet)total+=viscous[9*(e-patch_end)+c];}
  else if(surf_of_block)break;
  else if(plane_H){int entry=e-tet_end,face=entry/9,pair=entry%9;if(pair/3==pair%3)total+=float(plane_H[9*(3*face+pair/3)+c]);}
  else total+=contact[9*(e-tet_end)+c];
 }
 if(surf_of_block){int v=surf_of_block[block];if(v>=0)total=fmaf(areas[v],samples[28*v+3+c],total);}
 output[i]=total;
}
extern "C" cudaError_t assemble_tangent(const Layout* input,const OrderedTangent* buffers,cudaStream_t stream){
 const auto& a=*input;const auto& b=buffers->base;
 if(b.nblocks<=0||a.nt!=6*a.np)return cudaErrorInvalidValue;
 gather32<<<(3*a.nf+127)/128,128,0,stream>>>(3*a.nf,a.free_id,a.u,b.u_free);
 const bool fuse=a.patch_damping && a.eta!=0. && a.yeoh_bulk_MPa==0.;
 if(a.prism_fbar){
 if(fuse && a.plane_direct)prism_damped_patch_with_diagonal<<<a.np,128,0,stream>>>(a.np,a.id,a.local,b.patch_slots,b.grad,b.vol,b.mu,b.lam,b.u_free,b.patch,b.energy,b.jac,1,a.previous,a.tet,a.mat,float(a.eta),buffers->viscous);
 else if(fuse)prism_damped_patch_pairs<<<a.np,128,0,stream>>>(a.np,a.id,a.local,b.patch_slots,b.grad,b.vol,b.mu,b.lam,b.u_free,b.patch,b.energy,b.jac,1,a.previous,a.tet,a.mat,float(a.eta));
 else prism_elastic_pairs<<<a.np,128,0,stream>>>(a.np,a.id,a.local,b.patch_slots,b.grad,b.vol,b.mu,b.lam,b.u_free,b.patch,b.energy,b.jac,1);
 }else if(fuse && a.plane_direct)damped_patch_with_diagonal<<<a.np,128,0,stream>>>(a.np,a.id,a.local,b.patch_slots,b.grad,b.vol,b.mu,b.lam,b.u_free,b.patch,b.energy,b.jac,1,a.previous,a.tet,a.mat,float(a.eta),buffers->viscous);
 else if(fuse)damped_patch_pairs<<<a.np,128,0,stream>>>(a.np,a.id,a.local,b.patch_slots,b.grad,b.vol,b.mu,b.lam,b.u_free,b.patch,b.energy,b.jac,1,a.previous,a.tet,a.mat,float(a.eta));
 else elastic_pairs<<<a.np,128,0,stream>>>(a.np,a.id,a.local,b.patch_slots,b.grad,b.vol,b.mu,b.lam,b.u_free,b.patch,b.energy,b.jac,1);

 if(a.experimental_fbar_stab_alpha>0.)
  volume_variance::add<true,float><<<a.np,128,0,stream>>>(
    a.id,a.local,a.G,a.V,a.lambda,a.u_free,a.experimental_fbar_stab_alpha,
    nullptr,nullptr,b.patch,fuse && a.plane_direct?buffers->viscous:nullptr);
 if(!fuse)kv_blocks<<<a.nt,64,0,stream>>>(a.nt,a.tet,a.mat,b.grad,b.vol,a.u,a.previous,float(a.eta),b.tet_slots,buffers->viscous);
 if(a.yeoh_bulk_MPa>0. && a.eta==0.){
  auto rc=cudaMemsetAsync(buffers->viscous,0,size_t(144)*a.nt*sizeof(float),stream);if(rc!=cudaSuccess)return rc;
 }
 if(a.yeoh_bulk_MPa>0.)yeoh_tangent<<<a.nt,64,0,stream>>>(a.nt,a.mat,a.tet,b.grad,b.vol,a.u,float(a.yeoh_bulk_MPa),buffers->viscous);
 if(a.mesh_pure_ipc){if(a.mesh_pure_vf_curvature)mesh_pure_curved_eval<<<a.nface,32,0,stream>>>(a);else mesh_pure_fast_eval<<<a.nface,32,0,stream>>>(a);}
 else if(a.mesh_exact_ipc)mesh_exact_primitives_eval<<<a.nface,32,0,stream>>>(a);
 bool plane=a.kind==1 && a.order==3 && a.surface_count;
 if(!plane && a.fast_witness && a.hessian32 && (!a.lagged || a.graph_lag32))contact_blocks<<<a.nface,96,0,stream>>>(a.nface,a.order,b.face_slots,a.weights,a.hessian32,buffers->contact,a.inactive_faces,a.lagged?nullptr:a.feature_bits,a.kind==6?a.shape:nullptr);
 else if(!plane)contact_blocks<<<a.nface,96,0,stream>>>(a.nface,a.order,b.face_slots,a.weights,a.hessian,buffers->contact,a.inactive_faces,a.lagged?nullptr:a.feature_bits,a.kind==6?a.shape:nullptr);
 if(a.moving_box_tangent && !a.lagged && a.kind==2)
  moving_box_blocks<<<dim3(a.nface,9),64,0,stream>>>(a,buffers->contact);
 if(a.project_search && a.kind==2)project_face_blocks<<<(a.nface+31)/32,32,0,stream>>>(a.nface,b.face_slots,buffers->contact);
 reduce_blocks<<<(9*b.nblocks+127)/128,128,0,stream>>>(b.nblocks,64*a.np,64*a.np+16*a.nt,buffers->offsets,buffers->entries,b.patch,buffers->viscous,buffers->contact,b.blocks,plane?a.hessian:nullptr,(!fuse && a.eta!=0.) || a.yeoh_bulk_MPa>0.,a.plane_direct?a.surface_of_block:nullptr,a.surface_area,a.plane_samples);
 return cudaGetLastError();
}

// Preserve both the unmodified contact blocks and the exact Newton CSR.
extern "C" __global__ void physical_contact_sites(Layout,float*);
extern "C" void face_psd_preconditioner(Layout a,const void* tangent,float* faces,
                                         float* blocks,float* physical,cudaStream_t stream){
 const auto& source=*static_cast<const OrderedTangent*>(tangent);
 const auto& b=source.base;
 if(physical){
  physical_contact_sites<<<a.nface,128,0,stream>>>(a,physical);
  contact_blocks<<<a.nface,96,0,stream>>>(a.nface,a.order,b.face_slots,a.weights,physical,faces,a.inactive_faces,a.feature_bits,a.kind==6?a.shape:nullptr);
 }else{
  cudaMemcpyAsync(faces,source.contact,81ull*a.nface*sizeof(float),cudaMemcpyDeviceToDevice,stream);
  project_face_blocks<<<(a.nface+31)/32,32,0,stream>>>(a.nface,b.face_slots,faces);
 }
 const bool fused=a.patch_damping && a.eta!=0. && a.yeoh_bulk_MPa==0.;
 const bool viscosity=(!fused && a.eta!=0.) || a.yeoh_bulk_MPa>0.;
 reduce_blocks<<<(9*b.nblocks+127)/128,128,0,stream>>>(b.nblocks,64*a.np,
     64*a.np+16*a.nt,source.offsets,source.entries,b.patch,source.viscous,faces,
     blocks,nullptr,viscosity,nullptr,nullptr,nullptr);
}
// Project just the material patch Hessians, before viscosity or barrier terms.
// Convert nodal N/mm to pressure stiffness N/mm^3 by tributary area.
__global__ void elastic_normal_k(Layout a,OrderedTangent tang,const int* row,const int* col,float* k){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=a.nf)return;
 int surf=a.surface_of_free[i];
 if(surf<0)return;
 float normal[3]={float(a.pose[6]),float(a.pose[7]),float(a.pose[8])};
 float sum=0.f;
 for(int slot=row[i];slot<row[i+1];++slot)if(col[slot]==i){
  for(int j=tang.offsets[slot];j<tang.offsets[slot+1];++j){
   int entry=tang.entries[j];
   if(entry>=64*a.np)break;
   for(int u=0;u<3;++u)for(int v=0;v<3;++v)
    sum=fmaf(normal[u]*normal[v],(a.patch_damping && a.eta!=0. && a.yeoh_bulk_MPa==0.)?
          tang.viscous[9*(8*(entry/64)+(entry%64)/8)+3*u+v]:tang.base.patch[9*entry+3*u+v],sum);
  }
  break;
 }
 k[i]=sum/a.surface_area[surf];
}
extern "C" void project_normal_elastic(Layout a,const void* buffers,const int* row,const int* col,float* k,cudaStream_t s){
 auto tang=static_cast<const OrderedTangent*>(buffers);
 elastic_normal_k<<<(a.nf+127)/128,128,0,s>>>(a,*tang,row,col,k);
}
