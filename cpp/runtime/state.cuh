#pragma once
struct Frame {
 double center[3],oldcenter[3],radius,travel,prevtravel,ratio;
 double cost,energy,shift,alpha,slope,maxdu,l2,eta,minj,gap,tri;
 double force[3],hall[3],torque[3];
 int contacts,nit,kit,bt,lastbt,bad,live,again,accept,changed,good,readout;
};
struct Linear {float rho,norm,step,beta,tol,rel;int live,it,bad;};
struct Wire {double xyz[3],radius;int hall;};
struct Summary {double a,b,c,d,e,f,g,h,i,j,k,l,m,n,o;};
__device__ Summary merge(Summary a,Summary b){
 return {a.a+b.a,a.b+b.b,a.c+b.c,a.d+b.d,fmax(a.e,b.e),fmin(a.f,b.f),fmin(a.g,b.g),fmin(a.h,b.h),a.i+b.i,a.j+b.j,a.k+b.k,a.l+b.l,a.m+b.m,a.n+b.n,a.o+b.o};
}
__device__ Summary neutral(){return {0,0,0,0,0,INFINITY,INFINITY,INFINITY,0,0,0,0};}
template<bool Final>
__global__ void summarize(Frame* f,Summary* parts,int n,int np,int nt,int tri,int dof,const double* e,const double* ce,const double* J,const double* gap,const double* tg,const double* r,const double* F,const double* cx,const int* ci,const double* bary,const double* q,int full){
 __shared__ Summary tmp[128];int t=threadIdx.x,i=blockIdx.x*128+t;Summary a=neutral();
 if constexpr(Final){for(int k=t;k<n;k+=128)a=merge(a,parts[k]);}
 else {
  if(i<np)a.a=e[i];if(i<nt){a.b=ce[i];a.g=gap[i]>0?gap[i]:-INFINITY;
   if(full){a.i=F[3*i];a.j=F[3*i+1];a.k=F[3*i+2];a.o=(a.i!=0||a.j!=0||a.k!=0);
   if(a.o){double pos[3];for(int j=0;j<3;j++){double v=cx[3*i+j];for(int t=0;t<3;t++)v+=bary[3*i+t]*q[3*ci[3*i+t]+j];pos[j]=v;}
    a.l=pos[1]*a.k-pos[2]*a.j;a.m=pos[2]*a.i-pos[0]*a.k;a.n=pos[0]*a.j-pos[1]*a.i;}}}
  if(i<np*6)a.f=J[i]>0?J[i]:-INFINITY;
  if(i<tri)a.h=tg[i]>0?tg[i]:-INFINITY;
  if(full && i<dof/3){double v=0;for(int k=0;k<3;k++)v+=r[3*i+k]*r[3*i+k];a.c=v;a.e=isfinite(v)?v:INFINITY;}
 }
 tmp[t]=a;__syncthreads();for(int k=64;k;k/=2){if(t<k)tmp[t]=merge(tmp[t],tmp[t+k]);__syncthreads();}
 if(!t){if constexpr(!Final)parts[blockIdx.x]=tmp[0];else{a=tmp[0];f->energy=a.a+a.b;f->minj=a.f;f->gap=a.g;f->tri=a.h;if(full){f->eta=sqrt(a.e);f->l2=sqrt(a.c);f->force[0]=a.i;f->force[1]=a.j;f->force[2]=a.k;f->torque[0]=a.l;f->torque[1]=a.m;f->torque[2]=a.n;f->contacts=int(a.o);}}}
}
__device__ bool feasible(Frame* f){return f->minj>0&&f->gap>0&&f->tri>0&&isfinite(f->energy);}
__global__ void begin_frame(Frame* f,const Wire* w,UnitConstants u){
 if(threadIdx.x)return;for(int k=0;k<3;k++){f->oldcenter[k]=f->center[k];f->center[k]=w->xyz[k]*u.length;}
 f->radius=w->radius*u.length;f->travel=f->oldcenter[2]-f->center[2];f->ratio=f->travel*f->prevtravel>0?fmin(4.,fmax(0.,f->travel/(fabs(f->prevtravel)>u.prevtravel_eps?f->prevtravel:1.))):0.;
 f->prevtravel=f->travel;f->nit=f->kit=f->lastbt=f->bad=f->changed=0;f->shift=0;f->accept=1;f->alpha=1;f->readout=w->hall;
}
__global__ void seed(int n,Frame* f,const double* orig,const double* delta,const double* foot,const double* z,double* q,bool safe){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n)q[i]=orig[i]+(safe?(i%3==2?-f->travel*z[i/3]*foot[i/3]:0.):f->ratio*delta[i]);
}
__global__ void predictor(int n,const int* ci,const int* col,const double* X,const double* b,const double* weights,const double* q,Frame* f,UnitConstants u,double* tar,unsigned char* near,double* ds,double* ws,int setup,const double* oldgap){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double p[3];for(int j=0;j<3;j++){double v=0;for(int a=0;a<3;a++)v+=b[3*i+a]*q[3*ci[3*i+a]+j];p[j]=X[3*i+j]+v-f->center[j];}
 double rr=sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]),d=rr-f->radius;
 if(setup){near[i]=(oldgap[i]<u.dhat && d<u.near_g0)||d<u.near_g0_tight;tar[i]=fmin(u.tar_hi,fmax(u.tar_lo,oldgap[i]));}
 if(!near[i]){for(int a=0;a<3;a++)ds[3*i+a]=0;return;}
 double corr=fmin(u.pred_clip,fmax(-u.pred_clip,(d-tar[i])/fmax(.1,-p[2]/rr)));
 for(int a=0;a<3;a++){double w=b[3*i+a]*weights[i];int j=col[ci[3*i+a]];ds[3*i+a]=setup?w:w*corr;}
}
__global__ void correct(int n,const int* col,const double* z,const double* ds,const double* ws,double* q,UnitConstants u,int repair){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int j=col[i];q[3*i+2]+=(repair?-ds[j]:ds[j]/fmax(ws[j],u.pred_ws_eps))*z[i];}
}
__global__ void repair_columns(int n,const int* tri,const int* col,const double* x,const double* q,const Frame* f,const double* gap,double* corr,UnitConstants u){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n||gap[i]>0)return;double top=-INFINITY,rr=0;for(int a=0;a<3;a++){int j=tri[3*i+a];double v[3];for(int k=0;k<3;k++)v[k]=x[3*j+k]+q[3*j+k]-f->center[k];rr=fmax(rr,sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]));top=fmax(top,v[2]);}
 double d=(u.repair_target_gap-gap[i])/fmax(.05,-top/fmax(rr,u.repair_norm_eps));
 for(int a=0;a<3;a++)atomicMax((unsigned long long*)(corr+col[tri[3*i+a]]),__double_as_longlong(d));
}
__global__ void record_cost(Frame* f){f->cost=feasible(f)?f->energy:INFINITY;}
__global__ void choose(int n,Frame* f,const double* pred,double* q){int i=blockIdx.x*128+threadIdx.x;bool safe=feasible(f)&&f->energy<f->cost;if(i<n&&!safe)q[i]=pred[i];if(!i)f->bad=!safe&&!isfinite(f->cost);}
__global__ void active(int n,Frame* f,const double* gap,unsigned char* old,UnitConstants u,int check){
 int i=blockIdx.x*128+threadIdx.x;if(i<n){bool now=gap[i]<u.dhat;if(check&&now!=old[i])atomicExch(&f->changed,1);old[i]=now;}
}
__global__ void status(Frame* f,UnitConstants u){
 f->good=feasible(f)&&f->eta<=3e-4&&f->accept&&!f->bad;f->live=!f->good&&feasible(f)&&f->nit<80&&!f->bad&&isfinite(f->eta);
 f->shift=(f->changed||f->lastbt)?fmin(u.shift_max,fmax(0.,f->eta-1e-4)*u.shift_gain):(f->alpha==1?0:f->shift*.25);f->changed=0;
}
template<class T> __global__ void cast_q(int n,const double* q,T* x){int i=blockIdx.x*128+threadIdx.x;if(i<n)x[i]=T(q[i]);}
__global__ void shift_diag(int n,float* K,const int* diag,Frame* f){int i=blockIdx.x*128+threadIdx.x;if(i<n)for(int j=0;j<3;j++)K[9*diag[i]+4*j]+=float(f->shift);}
__global__ void flag(cudaGraphConditionalHandle h,const int* f){cudaGraphSetConditional(h,*f!=0);}


__global__ void sum_columns(int n,const int* ptr,const int* id,const double* vals,double* out){
 int c=(blockIdx.x*128+threadIdx.x)/32,lane=threadIdx.x%32;if(c>=n)return;double v=0;for(int i=ptr[c]+lane;i<ptr[c+1];i+=32)v+=vals[id[i]];for(int j=16;j;j/=2)v+=__shfl_down_sync(0xffffffff,v,j);if(!lane)out[c]=v;
}
__global__ void gather_residual(int n,const int* tp,const int* ti,const int* gp,const int* gi,const double* local,const double* force,const double* b,double* r){
 int j=blockIdx.x*128+threadIdx.x;if(j>=n)return;int v=j/3,k=j%3;double sum=0;
 for(int i=tp[v];i<tp[v+1];i++)sum+=local[3*ti[i]+k];for(int i=gp[v];i<gp[v+1];i++){int id=gi[i];sum+=b[id]*force[3*(id/3)+k];}r[j]=sum;
}

__global__ void transfer_state_units(int n,const double* srcq,const double* srcd,double* dstq,double* dstd,double scale){
 int i=blockIdx.x*128+threadIdx.x;if(i<n){dstq[i]=srcq[i]*scale;dstd[i]=srcd[i]*scale;}
}
__global__ void canonical_travel(Frame* f,double length){f->prevtravel=(f->travel/length)*length;}
