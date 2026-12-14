#pragma once
// The independent FP64 witness has separate arithmetic and data reduction.
namespace online_float {
__device__ __forceinline__ void patch_at(const Layout& a){
 const int lane=threadIdx.x&7,p=(blockIdx.x*blockDim.x+threadIdx.x)/8;
 if(p>=a.np)return;
 unsigned mask=0xffu<<(threadIdx.x&24);int e=p*6+lane;
 float F[9]{},C[9]{},J=1.f,I=0.f,V=0.f,mu=0.f,lambda=0.f;
 if(lane<6){
  for(int i=0;i<9;++i){
   float x=(i/3==i%3);
   for(int k=0;k<4;++k){int v=a.id[8*p+a.local[4*e+k]];if(v>=0)x=fmaf(float(a.u_free[3*v+i/3]),float(a.G[12*e+3*k+i%3]),x);}
   F[i]=x;I=fmaf(x,x,I);
  }
  for(int k=0;k<9;++k){
   int i=k/3,j=k%3,i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;
   C[k]=fmaf(F[3*i1+j1],F[3*i2+j2],-F[3*i1+j2]*F[3*i2+j1]);
  }
  J=fmaf(F[0],C[0],fmaf(F[1],C[1],F[2]*C[2]));a.J[e]=J;
  V=float(a.V[e]);mu=float(a.mu_el[e]);lambda=float(a.lambda[e]);
 }
 float vj=V*J,vs=V;
 for(int k=4;k;k/=2){vj+=__shfl_xor_sync(mask,vj,k,8);vs+=__shfl_xor_sync(mask,vs,k,8);}
 float jb=vj/vs;
 if(__any_sync(mask,!(J>0.f)) || !(jb>0.f)){if(!lane)a.e[p]=INFINITY;return;}
 float s=cbrtf(jb/J);s*=s;float logj=logf(jb);
 float mean=V*(mu*(s*I/3.f-1.f)+lambda*logj);
 for(int k=4;k;k/=2)mean+=__shfl_xor_sync(mask,mean,k,8);mean/=vj;
 float energy=V*(.5f*mu*(s*I-3.f)-mu*logj+.5f*lambda*logj*logj),inv=0.f;
 if(J<.5f){float x=2.f*J,y=x-1.f;energy-=V*2.5f*mu*y*y*logf(x);inv=-5.f*mu*(2.f*y*logf(x)+y*y/x);}
 for(int k=4;k;k/=2)energy+=__shfl_xor_sync(mask,energy,k,8);
 if(!lane)a.e[p]=energy;if(lane>=6)return;
 for(int i=0;i<3;++i){
  float P[3];for(int j=0;j<3;++j)P[j]=V*fmaf(mu*s,F[3*i+j],(mean+inv-mu*s*I/(3.f*J))*C[3*i+j]);
  for(int k=0;k<4;++k){float val=0.f;for(int j=0;j<3;++j)val=fmaf(P[j],float(a.G[12*e+3*k+j]),val);a.r_el[12*e+3*k+i]=val;}
 }
}
__global__ void patch(Layout a){patch_at(a);}
__global__ void patch_pair(Layout left,Layout right){patch_at(blockIdx.y?right:left);}
__device__ __forceinline__ float prism_sum(float x,unsigned mask,int lane){
 float sum=0.f;
 for(int k=0;k<6;k++){float value=__shfl_sync(mask,x,k,8);if(k/3==(lane%6)/3)sum+=value;}
 return sum;
}
__device__ __forceinline__ void prism_at(const Layout& a){
 const int lane=threadIdx.x&7,p=(blockIdx.x*blockDim.x+threadIdx.x)/8;
 if(p>=a.np)return;
 unsigned mask=0xffu<<(threadIdx.x&24);int e=p*6+lane;
 float F[9]{},C[9]{},J=1.f,I=0.f,V=0.f,mu=0.f,lambda=0.f;
 if(lane<6){
  for(int i=0;i<9;++i){
   float x=(i/3==i%3);
   for(int k=0;k<4;++k){int v=a.id[8*p+a.local[4*e+k]];if(v>=0)x=fmaf(float(a.u_free[3*v+i/3]),float(a.G[12*e+3*k+i%3]),x);}
   F[i]=x;I=fmaf(x,x,I);
  }
  for(int k=0;k<9;++k){
   int i=k/3,j=k%3,i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;
   C[k]=fmaf(F[3*i1+j1],F[3*i2+j2],-F[3*i1+j2]*F[3*i2+j1]);
  }
  J=fmaf(F[0],C[0],fmaf(F[1],C[1],F[2]*C[2]));a.J[e]=J;
  V=float(a.V[e]);mu=float(a.mu_el[e]);lambda=float(a.lambda[e]);
 }
 float vj=V*J,vs=V;
 {vj=prism_sum(vj,mask,lane);vs=prism_sum(vs,mask,lane);}
 float jb=vj/vs;
 if(__any_sync(mask,!(J>0.f)) || !(jb>0.f)){if(!lane)a.e[p]=INFINITY;return;}
 float s=cbrtf(jb/J);s*=s;float logj=logf(jb);
 float mean=V*(mu*(s*I/3.f-1.f)+lambda*logj);
 mean=prism_sum(mean,mask,lane);
 mean/=vj;
 float energy=V*(.5f*mu*(s*I-3.f)-mu*logj+.5f*lambda*logj*logj),inv=0.f;
 if(J<.5f){float x=2.f*J,y=x-1.f;energy-=V*2.5f*mu*y*y*logf(x);inv=-5.f*mu*(2.f*y*logf(x)+y*y/x);}
 for(int k=4;k;k/=2)energy+=__shfl_xor_sync(mask,energy,k,8);
 if(!lane)a.e[p]=energy;if(lane>=6)return;
 for(int i=0;i<3;++i){
  float P[3];for(int j=0;j<3;++j)P[j]=V*fmaf(mu*s,F[3*i+j],(mean+inv-mu*s*I/(3.f*J))*C[3*i+j]);
  for(int k=0;k<4;++k){float val=0.f;for(int j=0;j<3;++j)val=fmaf(P[j],float(a.G[12*e+3*k+j]),val);a.r_el[12*e+3*k+i]=val;}
 }
}
__global__ void prism_patch(Layout a){prism_at(a);}
__global__ void viscous(Layout a){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=a.nt)return;
 if(a.mat[e] || a.eta==0.){for(int i=0;i<12;++i)a.rv[12*e+i]=0.;a.v_energy[e]=0.;return;}
 float F[9],B[9],C[9],P[9];
 for(int i=0;i<9;++i){
  float x=i/3==i%3,y=x;for(int b=0;b<4;++b){
   int v=a.tet[4*e+b];float g=float(a.G[12*e+3*b+i%3]);
   x=fmaf(float(a.u[3*v+i/3]),g,x);y=fmaf(float(a.previous[3*v+i/3]),g,y);
  }F[i]=x;B[i]=y;
 }
 float strain2=0.f;
 for(int i=0;i<9;++i){float x=0.f;for(int k=0;k<3;++k)x+=F[3*k+i/3]*F[3*k+i%3]-B[3*k+i/3]*B[3*k+i%3];C[i]=x;strain2=fmaf(x,x,strain2);}
 float scale=float(a.eta)*float(a.V[e]);a.v_energy[e]=.25f*scale*strain2;
 for(int i=0;i<9;++i){float x=0.f;for(int k=0;k<3;++k)x=fmaf(F[3*(i/3)+k],C[3*k+i%3],x);P[i]=x;}
 for(int b=0;b<4;++b)for(int i=0;i<3;++i){float x=0.f;for(int k=0;k<3;++k)x=fmaf(P[3*i+k],float(a.G[12*e+3*b+k]),x);a.rv[12*e+3*b+i]=scale*x;}
}
// One thread owns the complete residual of one free node. The ordered corner
// maps are immutable across all Newton iterations and commits.
__global__ void reduce_face_nodes(Layout a){
 int face=blockIdx.x,side=threadIdx.x/32,lane=threadIdx.x%32;
 if(a.inactive_faces && a.inactive_faces[face])return;
 float sum[3]={};
 for(int slot=lane;slot<a.order;slot+=32){
  int feature=slot-(a.order-91);
  if(a.feature_bits && !a.lagged && feature>=0 && feature<88 && !(a.feature_bits[face]&(1ull<<(feature%44))))continue;
  int k=face*a.order+slot;float w=float(a.weights[4*k+side]);
  for(int c=0;c<3;++c)sum[c]=fmaf(w,a.force32[3*k+c],sum[c]);
 }
 for(int step=16;step;step/=2)for(int c=0;c<3;++c)sum[c]+=__shfl_down_sync(0xffffffff,sum[c],step);
 if(!lane)for(int c=0;c<3;++c)a.face_nodal32[9*face+3*side+c]=sum[c];
}
__global__ void gather_node_residual(Layout a){
 const int v=blockIdx.x*blockDim.x+threadIdx.x;if(v>=a.nf)return;
 float r[3]={};
 for(int j=a.element_offsets[v];j<a.element_offsets[v+1];++j){
  const int k=3*a.element_corners[j];
  for(int c=0;c<3;++c)r[c]+=float(a.r_el[k+c])+float(a.rv[k+c]);
 }
 if(a.plane_direct){
  int surf=a.surface_of_free[v];
  if(surf>=0){
   float area=a.surface_area[surf];
   for(int c=0;c<3;++c)r[c]=fmaf(-area,a.plane_samples[28*surf+c],r[c]);
  }
 }else for(int j=a.face_offsets[v];j<a.face_offsets[v+1];++j){
  int corner=a.face_corners[j],f=corner/3,side=corner%3;
  if(a.inactive_faces && a.inactive_faces[f])continue;
  if(a.face_nodal32 && (a.mesh_pure_ipc || (a.force32 && (!a.lagged || a.graph_lag32)))){
   for(int c=0;c<3;++c)r[c]-=a.face_nodal32[9*f+3*side+c];
   continue;
  }
  int begin=f*a.order,end=begin+a.order;
  if(a.kind==1 && a.order==3){begin+=side;end=begin+1;}
  for(int k=begin;k<end;++k){
   int slot=(k-f*a.order)-(a.order-91);
   if(a.feature_bits && !a.lagged && slot>=0 && slot<88 && !(a.feature_bits[f]&(1ull<<(slot%44))))continue;
   float w=float(a.weights[4*k+side]);
   for(int c=0;c<3;++c)r[c]=fmaf(-w,(a.force32 && (!a.lagged || a.graph_lag32)?a.force32[3*k+c]:float(a.force[3*k+c])),r[c]);
  }
 }
 for(int c=0;c<3;++c)a.nodal[3*v+c]=r[c];
}
__global__ void collect_elements(Layout a,float* r){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=12*a.nt)return;
 int e=i/12,k=i/3%4,free=a.id[8*(e/6)+a.local[4*e+k]];
 if(free>=0)atomicAdd(r+3*free+i%3,float(a.r_el[i])+float(a.rv[i]));
}
__global__ void collect_faces(Layout a,const int* free,float* r){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=9*a.nface)return;
 int face=i/9,corner=i/3%3,k=i%3,v=free[3*face+corner];if(v<0)return;
 float x=0.f;for(int j=face*a.order;j<(face+1)*a.order;++j)x=fmaf(float(a.weights[4*j+corner]),float(a.force[3*j+k]),x);
 atomicAdd(r+3*v+k,-x);
}
__global__ void publish(int n,const float* r,double* witness){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)witness[i]=r[i];
}
}
