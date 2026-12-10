__global__ void contract(int n,const int* ip,const int* src,const float* wt,const float* K,float* val){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n*9)return;int row=i/9,j=i%9;float s=0;for(int k=ip[row];k<ip[row+1];k++)s=fmaf(wt[k],K[9*src[k]+j],s);val[i]=s;
}
__global__ void axpy(int n,float* dest,const float* a,const float* b,float alpha,float beta){
 int i=blockIdx.x*128+threadIdx.x;if(i<n)dest[i]=alpha*a[i]+beta*b[i];
}
__global__ void rhs(int n,const double* g,float* b,float* x){int i=blockIdx.x*128+threadIdx.x;if(i<n){b[i]=-float(g[i]);x[i]=0;}}
__global__ void dots(int n,const float* x,const float* y,const float* z,float2* partial){
 int i=blockIdx.x*128+threadIdx.x,t=threadIdx.x;__shared__ float2 a[128];a[t]=i<n?make_float2(x[i]*y[i],z[i]*z[i]):make_float2(0,0);__syncthreads();
 for(int j=64;j;j/=2){if(t<j){a[t].x+=a[t+j].x;a[t].y+=a[t+j].y;}__syncthreads();}if(!t)partial[blockIdx.x]=a[0];
}
__global__ void dot_end(int n,const float2* partial,Linear* l,Frame* f,int phase){
 float2 v{};for(int i=threadIdx.x;i<n;i+=128){v.x+=partial[i].x;v.y+=partial[i].y;}
 __shared__ float2 a[128];int t=threadIdx.x;a[t]=v;__syncthreads();for(int j=64;j;j/=2){if(t<j){a[t].x+=a[t+j].x;a[t].y+=a[t+j].y;}__syncthreads();}if(t)return;v=a[0];
 if(phase==0){l->rho=v.x;l->norm=sqrtf(v.y);l->it=0;l->tol=f->eta>.003?.05f:.001f;l->live=!l->bad&&v.x>0&&l->norm>0;}
 if(phase==1){l->live=isfinite(v.x)&&v.x>0&&l->rho>0;l->step=l->live?l->rho/v.x:0;}
 if(phase==2){l->beta=l->live?v.x/l->rho:0;l->rho=v.x;l->it++;l->live=l->live&&v.x>0&&isfinite(v.x)&&sqrtf(v.y)>l->tol*l->norm&&l->it<120;}
 if(phase==3){l->rel=sqrtf(v.y)/(l->norm>0?l->norm:1);f->kit+=l->it;f->bad|=l->bad||!isfinite(l->rel)||l->rel>1.5f*l->tol;}
}
__global__ void update_xr(int n,Linear* l,float* x,float* r,const float* p,const float* w){
 int i=blockIdx.x*128+threadIdx.x;if(i<n){x[i]+=l->step*p[i];r[i]-=l->step*w[i];}
}
__global__ void update_p(int n,Linear* l,float* p,const float* z){int i=blockIdx.x*128+threadIdx.x;if(i<n)p[i]=z[i]+l->beta*p[i];}
__global__ void max_search(int n,const float* x,double* parts){int i=blockIdx.x*128+threadIdx.x,t=threadIdx.x;__shared__ double a[128];a[t]=i<n?fabs(double(x[i])):0;__syncthreads();for(int j=64;j;j/=2){if(t<j)a[t]=fmax(a[t],a[t+j]);__syncthreads();}if(!t)parts[blockIdx.x]=a[0];}
__global__ void scale_search(int n,int nb,const float* x,const double* parts,double* dir,UnitConstants u){
 int i=blockIdx.x*128+threadIdx.x;__shared__ double s;if(!threadIdx.x){double m=0;for(int j=0;j<nb;j++)m=fmax(m,parts[j]);s=fmin(1.,u.max_step_disp/fmax(m,u.direct_norm_eps));}__syncthreads();if(i<n)dir[i]=s*x[i];
}
__global__ void slope_sum(int n,const double* g,const double* dir,double* parts){
 int i=blockIdx.x*128+threadIdx.x,t=threadIdx.x;__shared__ double a[128];a[t]=i<n?g[i]*dir[i]:0;__syncthreads();for(int j=64;j;j/=2){if(t<j)a[t]+=a[t+j];__syncthreads();}if(!t)parts[blockIdx.x]=a[0];
}
__global__ void ls_start(int nb,int nc,const double* slope,const double* roots,Frame* f){
 double s=0,r=INFINITY;for(int i=0;i<nb;i++)s+=slope[i];for(int i=0;i<nc;i++)r=fmin(r,roots[i]);f->alpha=fmin(1.,.8*r);f->slope=s;f->cost=f->energy;f->bt=f->accept=0;f->again=s<0&&!f->bad&&f->alpha>0;
}
__global__ void trial(int n,Frame* f,const double* q,const double* dir,double* v){int i=blockIdx.x*128+threadIdx.x;if(i<n)v[i]=q[i]+f->alpha*dir[i];}
__global__ void test_trial(Frame* f,double allowance){
 f->accept=feasible(f)&&f->energy<=f->cost+1e-4*f->alpha*f->slope+allowance;
 f->bt++;if(!f->accept)f->alpha*=.5;f->again=!f->accept&&f->bt<20;
}
__global__ void take(int n,Frame* f,const double* v,double* q){int i=blockIdx.x*128+threadIdx.x;if(i<n&&f->accept)q[i]=v[i];}
__global__ void ls_end(Frame* f){f->nit++;f->lastbt=max(0,f->bt-1);f->bad|=!f->accept;}
__global__ void displacement_change(int n,const double* q,const double* old,double* du){int i=blockIdx.x*128+threadIdx.x;if(i<n)du[i]=q[i]-old[i];}

