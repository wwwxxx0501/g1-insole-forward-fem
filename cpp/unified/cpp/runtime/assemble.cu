// Device-only launch sequence for the FP64 offline equilibrium witness. The
// caller owns buffers and stream; no allocation, host copy or synchronization.
#include <cuda_runtime.h>
extern "C" __global__ void yeoh_witness(int,const int*,const int*,const double*,const double*,const double*,double,double*,double*);
extern "C" __global__ void witness_el(int,const int*,const int*,const double*,const double*,const double*,const double*,const double*,double*,double*,double*,int);
extern "C" __global__ void prism_witness_el(int,const int*,const int*,const double*,const double*,const double*,const double*,const double*,double*,double*,double*,int);
extern "C" __global__ void viscous_residual(int,const int*,const double*,const double*,const double*,const double*,const int*,double,double*,double*,double*);
extern "C" __global__ void samples(int,int,const int*,const double*,const double*,const double*,const double*,const double*,const double*,const double*,int,const double*,double*,double*,double*,double*,double*,double*,const double*,int,double,double,const double*);
extern "C" __global__ void edge_orientation_forces(int,int,const int*,const double*,const double*,const double*,const double*,const double*,const double*,double*);
#include "assembly_layout.cuh"
extern "C" __global__ void mesh_pure_primitives_residual_overflow(Layout);
#include "../contact/mesh_context.cuh"
#include "fast_residual.cuh"
#include "fbar_stab.cuh"
static void add_variance(const Layout& a,cudaStream_t stream){
 if(a.experimental_fbar_stab_alpha>0.)
  volume_variance::add<false,float><<<a.np,96,0,stream>>>(
    a.id,a.local,a.G,a.V,a.lambda,a.u_free,a.experimental_fbar_stab_alpha,
    a.r_el,a.e,nullptr,nullptr);
}
extern "C" __global__ void compact_samples32(Layout,const double*);
extern "C" __global__ void mesh_samples_certified(Layout,const double*);
extern "C" __global__ void mesh_build_caches(Layout);
extern "C" __global__ void mesh_exact_primitives_residual(Layout);
extern "C" __global__ void mesh_pure_primitives_residual(Layout);
extern "C" __global__ void box_samples_certified(Layout,const double*);
extern "C" __global__ void active_orientation(Layout);
extern "C" __global__ void active_orientation32(Layout);
extern "C" __global__ void plane_vertex_sample(Layout);
extern "C" __global__ void plane_lagged_sample(Layout,const double*);
extern "C" __global__ void plane_face_outputs(Layout);
__global__ void gather(int n,const int* ids,const double* full,double* compact){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)compact[i]=full[3*ids[i/3]+i%3];
}
__global__ void scatter_elastic(int n,const int* id,const int* local,const double* a,const double* b,double* nodal){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int e=i/12,j=(i/3)%4,c=i%3,v=id[8*(e/6)+local[4*e+j]];
 if(v>=0)atomicAdd(nodal+3*v+c,a[i]+b[i]);
}
// Each thread owns one component of one material-face corner. Reduce its
// quadrature locally and scatter once, independent of how many sites are used.
__global__ void scatter_faces(int n,int order,const int* map,const double* w,const double* f,double* nodal,const double* mesh_shape,const double* frozen){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int face=i/9,corner=i/3%3,c=i%3,v=map[3*face+corner];if(v<0)return;
 if(tactile::mesh::no_current_pairs(mesh_shape,face)){
  bool loaded=false;if(frozen)for(int k=face*order;k<(face+1)*order;++k)loaded|=frozen[4*k+3]!=0.;
  if(!loaded)return;
 }

 double r=0;for(int j=face*order;j<(face+1)*order;j++)r=fma(w[4*j+corner],f[3*j+c],r);
 atomicAdd(nodal+3*v+c,-r);
}
template<class T> __global__ void scatter_exact_primitives(Layout a,const int*free,T*out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=9*a.nface)return;
 auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));if(!c->exact_ipc)return;int node=free[i/3];if(node>=0)atomicAdd(out+3*node+i%3,T(-c->prim_nodal[i]));
}
__global__ void add_exact_face32(Layout a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=9*a.nface)return;
 auto*c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));if(c->exact_ipc){if(a.mesh_pure_ipc)a.face_nodal32[i]=float(c->prim_nodal[i]);else a.face_nodal32[i]+=float(c->prim_nodal[i]);}
}
// Each free node owns its residual. The bind-time incidence lists enumerate
// tetrahedron and material-face corners in input order, including viscosity.
__global__ void gather_plane_exact(Layout a){
 int component=blockIdx.x*blockDim.x+threadIdx.x;
 if(component>=3*a.nf)return;
 int node=component/3,axis=component%3;
 double residual=0.;
 for(int j=a.element_offsets[node];j<a.element_offsets[node+1];++j){
  int k=3*a.element_corners[j]+axis;
  residual+=a.r_el[k]+a.rv[k];
 }
 for(int j=a.face_offsets[node];j<a.face_offsets[node+1];++j){
  int corner=a.face_corners[j],face=corner/3;
  double force=0.;
  for(int q=face*a.order;q<(face+1)*a.order;++q)
   force=fma(a.weights[4*q+corner%3],a.force[3*q+axis],force);
  residual-=force;
 }
 a.nodal[component]=residual;
}
// Pure IPC has one already-integrated nodal force per face corner.
// Keep the two sums in stable incidence order, including unloaded faces.
__global__ void gather_pure_exact(Layout a){
 int component=blockIdx.x*blockDim.x+threadIdx.x;
 if(component>=3*a.nf)return;
 int node=component/3,axis=component%3;
 double residual=0.;
 for(int j=a.element_offsets[node];j<a.element_offsets[node+1];++j){
  int k=3*a.element_corners[j]+axis;
  residual+=a.r_el[k]+a.rv[k];
 }
 const auto* c=reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
 for(int j=a.face_offsets[node];j<a.face_offsets[node+1];++j)
  residual-=c->prim_nodal[3*a.face_corners[j]+axis];
 a.nodal[component]=residual;
}
extern "C" cudaError_t equilibrium_mode(const Layout* input,const int* face_free,cudaStream_t stream,const double* frozen){
 const Layout& a=*input;
 if(a.np<=0||a.nt!=6*a.np||a.nf<=0||a.nface<=0||a.order<=0)return cudaErrorInvalidValue;
 auto err=a.fast_witness?cudaSuccess:cudaMemsetAsync(a.nodal,0,3*a.nf*sizeof(double),stream);
 if(err!=cudaSuccess)return err;
 const int nq=a.nface*a.order;
 gather<<<(3*a.nf+127)/128,128,0,stream>>>(3*a.nf,a.free_id,a.u,a.u_free);
 if(a.prism_fbar){
 if(a.fast_witness)online_float::prism_patch<<<(8*a.np+127)/128,128,0,stream>>>(a);
 else prism_witness_el<<<(8*a.np+127)/128,128,0,stream>>>(a.np,a.id,a.local,a.G,a.V,a.mu_el,a.lambda,a.u_free,a.r_el,a.e,a.J,1);
 }else if(a.fast_witness)online_float::patch<<<(8*a.np+127)/128,128,0,stream>>>(a);
 else witness_el<<<(8*a.np+127)/128,128,0,stream>>>(a.np,a.id,a.local,a.G,a.V,a.mu_el,a.lambda,a.u_free,a.r_el,a.e,a.J,1);
 add_variance(a,stream);
 if(a.yeoh_bulk_MPa>0.)yeoh_witness<<<(a.nt+127)/128,128,0,stream>>>(a.nt,a.mat,a.tet,a.G,a.V,a.u,a.yeoh_bulk_MPa,a.r_el,a.e);
 if(a.fast_witness)online_float::viscous<<<(a.nt+127)/128,128,0,stream>>>(a);
 else viscous_residual<<<(a.nt+127)/128,128,0,stream>>>(a.nt,a.tet,a.G,a.V,a.u,a.previous,a.mat,a.eta,a.rv,nullptr,a.v_energy);
 if(a.kind==6){mesh_build_caches<<<(a.nface+31)/32,32,0,stream>>>(a);if(!a.mesh_pure_ipc)mesh_samples_certified<<<a.nface,128,0,stream>>>(a,frozen);if(a.mesh_pure_ipc){mesh_pure_primitives_residual<<<a.nface,32,0,stream>>>(a);mesh_pure_primitives_residual_overflow<<<a.nface<32?a.nface:32,32,0,stream>>>(a);}else if(a.mesh_exact_ipc)mesh_exact_primitives_residual<<<(a.nface+31)/32,32,0,stream>>>(a);}
 else if(a.fast_witness && a.kind==1 && a.order==3 && a.surface_count && (!frozen || a.graph_lag32)){
  if(frozen)plane_lagged_sample<<<(a.surface_count+127)/128,128,0,stream>>>(a,frozen);
  else plane_vertex_sample<<<(a.surface_count+127)/128,128,0,stream>>>(a);
  if(!a.plane_direct || frozen)plane_face_outputs<<<(nq+127)/128,128,0,stream>>>(a);
 }else if(a.fast_witness && a.force32 && (a.skip_air_writes || a.graph_lag32))compact_samples32<<<a.nface,128,0,stream>>>(a,frozen);
 else if(a.feature_bits || a.fast_witness || a.dh_mm!=.005 || a.link_masks || (a.kind==2 && (a.inactive_faces || a.edge_threshold!=.001 || a.dh_mm!=.005)))box_samples_certified<<<a.nface,128,0,stream>>>(a,frozen);
 else samples<<<(nq+127)/128,128,0,stream>>>(nq,a.order,a.tri,a.X,a.weights,a.area,a.u,a.previous,a.pose,a.previous_pose,a.kind,a.shape,a.force,a.hessian,a.scalars,a.point,a.friction,a.normals,frozen,frozen!=nullptr,a.mu,a.friction_eps_mm,a.kind==1?nullptr:a.anchor_offset);
 if(a.kind==2 && (a.inactive_faces || a.edge_threshold!=.001 || a.dh_mm!=.005 || a.force32)){
  if(a.fast_witness && a.force32 && (!a.lagged || a.graph_lag32))active_orientation32<<<(3*a.nface+63)/64,64,0,stream>>>(a);
  else active_orientation<<<(3*a.nface+63)/64,64,0,stream>>>(a);
 }
 else if(a.kind==2)edge_orientation_forces<<<(3*a.nface+63)/64,64,0,stream>>>(a.nface,a.order,a.tri,a.X,a.u,a.pose,a.weights,a.area,a.scalars,a.force);
 if(a.fast_witness && a.element_offsets){
  if(!a.mesh_pure_ipc && a.face_nodal32 && a.force32 && (!a.lagged || a.graph_lag32))online_float::reduce_face_nodes<<<a.nface,96,0,stream>>>(a);
  if(a.mesh_exact_ipc && a.face_nodal32 && (a.mesh_pure_ipc || (a.force32 && (!a.lagged || a.graph_lag32))))add_exact_face32<<<(9*a.nface+127)/128,128,0,stream>>>(a);
  online_float::gather_node_residual<<<(a.nf+127)/128,128,0,stream>>>(a);
  if(a.mesh_exact_ipc && !(a.face_nodal32 && (a.mesh_pure_ipc || (a.force32 && (!a.lagged || a.graph_lag32)))))scatter_exact_primitives<<<(9*a.nface+127)/128,128,0,stream>>>(a,face_free,a.nodal);
  return cudaGetLastError();
 }
 if(a.fast_witness){
  if(!a.float_residual)return cudaErrorInvalidDevicePointer;
  auto rc=cudaMemsetAsync(a.float_residual,0,3*a.nf*sizeof(float),stream);if(rc)return rc;
  online_float::collect_elements<<<(12*a.nt+127)/128,128,0,stream>>>(a,a.float_residual);
  if(!a.mesh_pure_ipc)online_float::collect_faces<<<(9*a.nface+127)/128,128,0,stream>>>(a,face_free,a.float_residual);
  if(a.mesh_exact_ipc)scatter_exact_primitives<<<(9*a.nface+127)/128,128,0,stream>>>(a,face_free,a.float_residual);
  online_float::publish<<<(3*a.nf+127)/128,128,0,stream>>>(3*a.nf,a.float_residual,a.nodal);
  return cudaGetLastError();
 }
 // Chain polishing uses the same face quadrature as Plane. Avoid
 // order-dependent FP64 scatter when switching out of the FP32 graph.
 if((a.kind==1 || a.kind==5) && a.element_offsets){gather_plane_exact<<<(3*a.nf+127)/128,128,0,stream>>>(a);return cudaGetLastError();}
 if(a.kind==6 && a.mesh_pure_ipc && a.element_offsets && a.face_offsets){
  gather_pure_exact<<<(3*a.nf+127)/128,128,0,stream>>>(a);
  return cudaGetLastError();
 }
 scatter_elastic<<<(12*a.nt+127)/128,128,0,stream>>>(12*a.nt,a.id,a.local,a.r_el,a.rv,a.nodal);
 if(!a.mesh_pure_ipc)scatter_faces<<<(9*a.nface+127)/128,128,0,stream>>>(9*a.nface,a.order,face_free,a.weights,a.force,a.nodal,a.kind==6?a.shape:nullptr,frozen);
 if(a.mesh_exact_ipc)scatter_exact_primitives<<<(9*a.nface+127)/128,128,0,stream>>>(a,face_free,a.nodal);
 return cudaGetLastError();
}


extern "C" cudaError_t equilibrium_witness(const Layout* a,const int* faces,cudaStream_t s){
 return equilibrium_mode(a,faces,s,nullptr);
}

extern "C" cudaError_t elastic_pair_trial(const Layout* left,const Layout* right,int mode,cudaStream_t ls,cudaStream_t rs){
 if(!left || !right || left->np!=right->np || mode<0 || mode>2)return cudaErrorInvalidValue;
 int blocks=(8*left->np+127)/128;
 if(left->prism_fbar || right->prism_fbar){
  if(left->prism_fbar)online_float::prism_patch<<<blocks,128,0,ls>>>(*left);
  else online_float::patch<<<blocks,128,0,ls>>>(*left);
  auto stream=mode==1?rs:ls;
  if(right->prism_fbar)online_float::prism_patch<<<blocks,128,0,stream>>>(*right);
  else online_float::patch<<<blocks,128,0,stream>>>(*right);
 }else if(mode==2)online_float::patch_pair<<<dim3(blocks,2),128,0,ls>>>(*left,*right);
 else{
  online_float::patch<<<blocks,128,0,ls>>>(*left);
  online_float::patch<<<blocks,128,0,mode==1?rs:ls>>>(*right);
 }
 add_variance(*left,ls);
 add_variance(*right,mode==1?rs:ls);
 return cudaGetLastError();
}
