#pragma once
// Differentiate the closest material coordinates on the current active simplex.
// All directions and local blocks use float. The equilibrium witness supplies
// the signed distance, normal, traction and point Hessian at that same trial.
namespace moving_contact {
struct Vec {
 float x[3]{};
 __device__ float& operator[](int i){return x[i];}
 __device__ float operator[](int i) const{return x[i];}
};
__device__ Vec add(Vec a,Vec b,float s=1.f){for(int i=0;i<3;++i)a[i]=fmaf(s,b[i],a[i]);return a;}
__device__ float dot(Vec a,Vec b){return fmaf(a[0],b[0],fmaf(a[1],b[1],a[2]*b[2]));}
__device__ Vec apply(const double* R,Vec a,bool transpose=false){
 Vec b{};for(int i=0;i<3;++i)for(int j=0;j<3;++j)b[i]=fmaf(float(R[transpose?3*j+i:3*i+j]),a[j],b[i]);return b;
}
__device__ Vec support_gradient(const Vec* vertex,Vec closest_delta,const double* weights,
                                int omitted_axis,Vec motion,int moving_vertex){
 int active[3],n=0;for(int i=0;i<3;++i)if(float(weights[i])>0.f)active[n++]=i;
 Vec db{};if(n<2)return db;
 Vec basis[2]{};float right[2]{},gram[2][2]{};
 for(int j=0;j<n-1;++j){
  basis[j]=add(vertex[active[j+1]],vertex[active[0]],-1);
  if(omitted_axis>=0)basis[j][omitted_axis]=0.f;
  const int sign=int(active[j+1]==moving_vertex)-int(active[0]==moving_vertex);
  right[j]=-sign*dot(motion,closest_delta)-float(weights[moving_vertex])*dot(basis[j],motion);
 }
 for(int i=0;i<n-1;++i)for(int j=0;j<n-1;++j)gram[i][j]=dot(basis[i],basis[j]);
 if(n==2 && gram[0][0]>0.f)db[active[1]]=right[0]/gram[0][0];
 if(n==3){
  float det=fmaf(gram[0][0],gram[1][1],-gram[0][1]*gram[1][0]);
  if(det>0.f){
   db[active[1]]=(right[0]*gram[1][1]-right[1]*gram[0][1])/det;
   db[active[2]]=(right[1]*gram[0][0]-right[0]*gram[1][0])/det;
  }
 }
 db[active[0]]=-db[active[1]]-(n==3?db[active[2]]:0.f);
 return db;
}
}
extern "C" __global__ void moving_box_blocks(Layout a,float* blocks){
 using namespace moving_contact;
 // Nine blocks per face, one column of the local 9 by 9 matrix per block.
 const int face=blockIdx.x, c=blockIdx.y, b=c/3, h=c%3, id=threadIdx.x;
 if(a.inactive_faces && a.inactive_faces[face])return;
 const int base=(face+1)*a.order-91;
 __shared__ float partial[64][9];
 for(int j=0;j<9;++j)partial[id][j]=0.f;
 if(id<44 && (!a.feature_bits || (a.feature_bits[face]&(1ull<<id))) && float(a.scalars[3*(base+id)])>0.f && float(a.scalars[3*(base+id)])<float(a.dh_mm)){
  const int k=base+id;
  const double* w=a.weights+4*k;
  Vec x[3]{},world[3]{},past[3]{},rest[3]{},axis{};
  for(int j=0;j<3;++j)axis[j]=float(a.pose[3*j+h]);
  for(int i=0;i<3;++i){
   const int p=a.tri[3*face+i];
   Vec target{},old{};
   for(int j=0;j<3;++j){
    rest[i][j]=float(a.X[3*p+j]);
    world[i][j]=(float(a.X[3*p+j])+float(a.u[3*p+j]));
    target[j]=(float(a.X[3*p+j])+float(a.u[3*p+j])-float(a.pose[9+j]));
    old[j]=(float(a.X[3*p+j])+float(a.previous[3*p+j])-float(a.previous_pose[9+j]));
   }
   x[i]=apply(a.pose,target);
   past[i]=apply(a.previous_pose,old);
   if(a.anchor_offset)for(int j=0;j<3;++j)past[i][j]-=float(a.anchor_offset[3*p+j]);
  }
  Vec material{},old{},delta{};for(int i=0;i<3;++i){material=add(material,x[i],w[i]);old=add(old,past[i],w[i]);}
  const int edge=id<36?(id%12)/4:-1, first=id/12,last=(first+1)%3;
  int omitted=-1;
  for(int j=0;j<3;++j){
   const float half=(float(a.shape[3+j])-float(a.shape[2]));
   if(j==edge){delta[j]=material[j]-fminf(half,fmaxf(-half,material[j]));if(fabsf(material[j])<half)omitted=j;}
   else{
    const int bit=id>=36?j:(j+2-edge)%3;
    const int mask=id>=36?id-36:id%4;
    delta[j]=material[j]-((mask>>bit)&1?half:-half);
   }
  }
  Vec db=support_gradient(x,delta,w,omitted,axis,b);
  Vec dpos{},dold{},normal{},force{},past_change{};
  for(int i=0;i<3;++i){
   dpos=add(dpos,add(world[i],world[0],-1),db[i]);
   dold=add(dold,add(past[i],past[0],-1),db[i]);
   normal[i]=float(a.normals[4*k+i]);
   force[i]=a.fast_witness && a.force32 && !a.lagged?a.force32[3*k+i]+a.force32[3*(k+44)+i]:(float(a.force[3*k+i])+float(a.force[3*(k+44)+i]));
  }
  past_change=apply(a.pose,dold,true);
  Vec slip=apply(a.pose,add(material,old,-1),true);
  Vec t=add(slip,normal,-dot(slip,normal));float norm=sqrtf(dot(t,t)),eps=float(a.friction_eps_mm);
  float phi,psi;
  if(norm<eps){phi=(2.f-norm/eps)/eps;psi=norm>1.e-30f?1.f/(eps*eps*norm):0.f;}
  else{phi=1.f/norm;psi=phi*phi*phi;}
  float load=float(a.normals[4*k+3]);
  Vec prev_proj=add(past_change,normal,-dot(normal,past_change));
  Vec dR{};
  for(int i=0;i<3;++i){
   for(int j=0;j<3;++j)dR[i]=fmaf((a.fast_witness && a.hessian32 && !a.lagged?a.hessian32[9*k+3*i+j]+a.hessian32[9*(k+44)+3*i+j]:(float(a.hessian[9*k+3*i+j])+float(a.hessian[9*(k+44)+3*i+j]))),dpos[j],dR[i]);
   dR[i]-=float(a.mu)*load*(phi*prev_proj[i]-psi*t[i]*dot(t,prev_proj));
  }
  float dmotion=0;
  Vec orient{};
  if(edge>=0){
   Vec e=add(x[last],x[first],-1),e0=add(rest[last],rest[first],-1);
   e[edge]=0;
   float threshold=float(a.edge_threshold)*dot(e0,e0),e2=dot(e,e);
   if(e2<threshold && threshold>0.f){
    Vec de{};de=add(de,axis,int(b==last)-int(b==first));de[edge]=0;
    float dc=2.f*dot(e,de),u=e2/threshold,dm=2.f*(1.f-u)/threshold,dm2=-2.f/(threshold*threshold);
    float dg=dot(normal,dpos)+float(w[b])*normal[h];
    float gap=float(a.scalars[3*k]),ratio=gap/float(a.dh_mm),y=ratio-1.f;
    float scale=(float(a.area[face])*float(w[3]))*1000.f;
    float energy=-scale*(float(a.dh_mm)*float(a.dh_mm))*y*y*logf(ratio);
    float pressure=scale*float(a.dh_mm)*(2.f*y*logf(ratio)+y*y/ratio);
    // Differentiate both M(g) tractions and the endpoint force from grad M.
    dmotion=pressure*dm*dc;
    Vec do_local=add(Vec{},e,2.f*(-pressure*dg*dm+energy*dm2*dc));
    do_local=add(do_local,de,2.f*energy*dm);
    orient=apply(a.pose,do_local,true);
   }
  }
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
   float correction=float(w[i])*(dR[j]-dmotion*(normal[j]-float(a.mu)*phi*t[j]))-db[i]*force[j];
   if(edge>=0)correction-=(int(i==first)-int(i==last))*orient[j];
   partial[id][3*i+j]=correction;
  }
 }
 __syncthreads();
 if(id<9){
  float sum=0;for(int j=0;j<44;++j)sum+=partial[j][id];
  const int r=id/3,j=id%3;
  blocks[81*face+9*(3*r+b)+3*j+h]+=sum;
 }
}
