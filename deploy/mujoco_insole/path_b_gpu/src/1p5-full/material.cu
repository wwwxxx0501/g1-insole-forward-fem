// One generating tetrahedron per lane. Layout uses contiguous cells in every component.
extern "C" __global__ void material(int nc, const int* verts, const double* grad,
    const double* vol, const double* shear, const double* lambda, const double* u,
    double* local, double* block_min) {
    __shared__ double mins[128];
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    double J=1.0;
    if(c<nc){
        double F[3][3], cof[3][3];
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j){
                double val=double(i==j);
                for(int a=0;a<4;++a)
                    val+=u[3*verts[a*nc+c]+i]*grad[(3*a+j)*nc+c];
                F[i][j]=val;
            }
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j)
                cof[i][j]=F[(i+1)%3][(j+1)%3]*F[(i+2)%3][(j+2)%3] -
                          F[(i+2)%3][(j+1)%3]*F[(i+1)%3][(j+2)%3];
        J=F[0][0]*cof[0][0]+F[1][0]*cof[1][0]+F[2][0]*cof[2][0];
        double coeff=J>1.e-8 ? (lambda[c]*log(J)-shear[c])/J : 0.;
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j)
                F[i][j]=vol[c]*(shear[c]*F[i][j]+coeff*cof[i][j]);
        for(int a=0;a<4;++a)
            for(int i=0;i<3;++i)
                local[(3*a+i)*nc+c]=F[i][0]*grad[(3*a)*nc+c]+F[i][1]*grad[(3*a+1)*nc+c]+F[i][2]*grad[(3*a+2)*nc+c];
    }
    mins[threadIdx.x]=J;
    __syncthreads();
    for(int stride=64;stride;stride>>=1){
        if(threadIdx.x<stride) mins[threadIdx.x]=fmin(mins[threadIdx.x],mins[threadIdx.x+stride]);
        __syncthreads();
    }
    if(threadIdx.x==0) block_min[blockIdx.x]=mins[0];
}
extern "C" __global__ void gather(int nc,int nn,const int* dof,const int* offset,const int* key,const double* local,double* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nn || dof[i]<0) return;
    double v[3]={0.,0.,0.};
    // Each node's adjacent elements are visited in the publisher's original order.
    for(int pos=offset[i];pos<offset[i+1];++pos){
        int k=key[pos];
        for(int j=0;j<3;++j) v[j]+=local[k+j*nc];
    }
    for(int j=0;j<3;++j) out[dof[i]+j]=v[j];
}

extern "C" __global__ void expandBasis(int nodes, const int* offset,
    const int* index, const double* weights, const double* q, double* u) {
  int node = blockIdx.x * blockDim.x + threadIdx.x;
  if (node >= nodes) return;
  double v[3] = {};
  for (int k = offset[node]; k < offset[node+1]; ++k)
    for (int j=0; j<3; ++j) v[j] += weights[k]*q[index[k]+j];
  for (int j=0; j<3; ++j) u[3*node+j] = v[j];
}

extern "C" __global__ void projectBasis(const int* offset, const int* index,
    const double* weights, const double* fine, double* projected) {
  __shared__ double part[128];
  int col = blockIdx.x, lane=threadIdx.x;
  double sum=0;
  for (int k=offset[col/3]+lane; k<offset[col/3+1]; k+=blockDim.x)
    sum += weights[k]*fine[index[k]+col%3];
  part[lane]=sum;
  __syncthreads();
  for (int stride=64;stride;stride/=2) {
    if (lane<stride) part[lane]+=part[lane+stride];
    __syncthreads();
  }
  if (!lane) projected[col]=part[0];
}

// Block stiffness on a fixed tetrahedral topology for the log Neo-Hookean
// material. The non-symmetric sliding derivative is added at surface nodes.
extern "C" __global__ void pushGradients(int n, const int* v, const double* g,
    const double* u, const double* mu, const double* lambda, double* pushed, double* inv) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  if (e>=n) return;
  double F[3][3],C[3][3];
  for (int a=0;a<3;++a) for(int b=0;b<3;++b) {
    double f=(a==b);
    for(int k=0;k<4;++k) f+=u[3*v[k*n+e]+a]*g[(3*k+b)*n+e];
    F[a][b]=f;
  }
  for(int a=0;a<3;++a) for(int b=0;b<3;++b)
    C[a][b]=F[(a+1)%3][(b+1)%3]*F[(a+2)%3][(b+2)%3]-F[(a+2)%3][(b+1)%3]*F[(a+1)%3][(b+2)%3];
  double J=F[0][0]*C[0][0]+F[1][0]*C[1][0]+F[2][0]*C[2][0];
  for(int k=0;k<4;++k) for(int a=0;a<3;++a)
    pushed[(3*k+a)*n+e]=(C[a][0]*g[(3*k)*n+e]+C[a][1]*g[(3*k+1)*n+e]+C[a][2]*g[(3*k+2)*n+e])/J;
  inv[e]=mu[e]-lambda[e]*log(J);
}
extern "C" __global__ void assembleBlocks(int n,int nb,const int* offsets,const int* list,
    const int* contactIndex,const double* grad,const double* pushed,const double* vol,
    const double* mu,const double* lambda,const double* inv,const double* contact,float* out,const int* skinRow,const double* dp,int activeGraph) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=nb) return;
  double A[9]={};
  for(int l=offsets[i];l<offsets[i+1];++l){
    int code=list[l], e=code/16, a=(code/4)%4,b=code%4;
    double g[3],h[3],pg[3],ph[3],dot=0;
    for(int k=0;k<3;++k){
      g[k]=grad[(a*3+k)*n+e]; h[k]=grad[(b*3+k)*n+e];
      pg[k]=pushed[(a*3+k)*n+e]; ph[k]=pushed[(b*3+k)*n+e];
      dot+=g[k]*h[k];
    }
    for(int k=0;k<3;++k) for(int j=0;j<3;++j)
      A[k*3+j]+=vol[e]*((k==j?mu[e]*dot:0.)+lambda[e]*pg[k]*ph[j]+inv[e]*ph[k]*pg[j]);
  }
  if (activeGraph && skinRow[i]>=0) {
    int offset=3+3*skinRow[i];
    for (int j=0;j<3;++j) {
      double normalPart=dp[0]*A[j]+dp[1]*A[3+j]+dp[2]*A[6+j];
      for (int k=0;k<3;++k) A[3*k+j]-=dp[offset+k]*normalPart;
    }
  }
  int surface=contactIndex[i];
  for(int k=0;k<9;++k) out[9*i+k]=float(A[k]+(surface>=0?contact[9*surface+k]:0.));
}

extern "C" __global__ void expandBlockCSR(int n,const int* rows,const float* block,float* values) {
  int node=blockIdx.x*blockDim.x+threadIdx.x;
  if (node>=n) return;
  int first=rows[node],length=rows[node+1]-first;
  for(int k=0;k<length;++k) for(int i=0;i<3;++i) for(int j=0;j<3;++j)
    values[9*first+3*i*length+3*k+j]=block[(first+k)*9+i*3+j];
}

extern "C" __global__ void scalarProduct(int n,const int* rows,const int* cols,
    const float* values,const float* x,float* y) {
  int row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=n)return;
  double sum=0.;
  for(int k=rows[row];k<rows[row+1];++k) sum+=double(values[k])*x[cols[k]];
  y[row]=float(sum);
}
extern "C" __global__ void surfaceLaw(int n,const int* node,const double* X,const double* area,
    const int* offset,const int* row,const double* weight,const double* q,const double* pose,
    const double* history,const double* normalV,const double* multiplier,double slope,
    double kn,double kt,double mu,double damping,double* force,double* jac) {
  int a=blockIdx.x*blockDim.x+threadIdx.x;
  if(a>=n)return;
  int i=node[a];
  double x[3];
  for(int j=0;j<3;++j)x[j]=X[3*a+j];
  for(int k=offset[i];k<offset[i+1];++k)for(int j=0;j<3;++j)x[j]+=weight[k]*q[row[k]+j];
  double p[3];
  for(int j=0;j<3;++j)p[j]=pose[9+j]+pose[3*j]*x[0]+pose[3*j+1]*x[1]+pose[3*j+2]*x[2];
  double bias=-damping*normalV[a],pressure,normalK=kn;
  if(bias>0) {
    double dual=multiplier[a]-slope*p[2];
    pressure=kn*fmax(0.,-p[2])+fmin(bias,fmax(0.,dual));
    normalK=kn*(p[2]<0)+slope*(dual>0&&dual<bias);
  }else pressure=fmax(0.,-kn*p[2]+bias);
  double f[3]={}, h[9]={};
  if(pressure>0){
    double tx=0,ty=0,d00=0,d01=0,d11=0,sx=0,sy=0;
    if(history[3*a+2]>0 && mu>0){
      double dx=p[0]-history[3*a],dy=p[1]-history[3*a+1],d=sqrt(dx*dx+dy*dy);
      double limit=mu*pressure/kt;
      d00=d11=1;
      if(d>limit) {
        double ux=dx/d,uy=dy/d,r=limit/d;
        d00=r*(1-ux*ux); d01=-r*ux*uy;d11=r*(1-uy*uy);
        sx=-mu*normalK*ux;sy=-mu*normalK*uy;dx*=r;dy*=r;
      }
      tx=-kt*dx;ty=-kt*dy;
    }
    for(int b=0;b<3;++b){
      f[b]=area[a]*(pose[b]*tx+pose[3+b]*ty+pose[6+b]*pressure);
      for(int c=0;c<3;++c)
        h[3*b+c]=area[a]*(normalK*pose[6+b]*pose[6+c]+(pose[b]*sx+pose[3+b]*sy)*pose[6+c]
          +kt*(pose[b]*(d00*pose[c]+d01*pose[3+c])+pose[3+b]*(d01*pose[c]+d11*pose[3+c])));
    }
  }
  for(int j=0;j<3;++j)force[3*a+j]=f[j];
  for(int j=0;j<9;++j)jac[9*a+j]=h[j];
}
extern "C" __global__ void surfaceSum(int stride,const int* off,const int* sample,
    const double* w,const double* values,double* out) {
  __shared__ double partial[128];
  int index=blockIdx.x, term=index/stride,component=index%stride;
  double total=0;
  for(int k=off[term]+threadIdx.x;k<off[term+1];k+=blockDim.x)
    total+=w[k]*values[stride*sample[k]+component];
  partial[threadIdx.x]=total;__syncthreads();
  for(int n=64;n;n/=2){if(threadIdx.x<n)partial[threadIdx.x]+=partial[threadIdx.x+n];__syncthreads();}
  if(!threadIdx.x)out[index]=partial[0];
}
extern "C" __global__ void deformSources(int nm,int nc,const int* tet,const int* verts,const double* grad,
    const double* centers,const double* bary,const double* m0,const double* u,double* pos,double* moment){
  int source=blockIdx.x*blockDim.x+threadIdx.x;
  if(source>=nm)return;
  int e=tet[source];
  double m[3],x[3];
  for(int j=0;j<3;++j){m[j]=m0[3*source+j];x[j]=centers[3*source+j];}
  for(int a=0;a<4;++a){
    int node=verts[a*nc+e];
    double dm=0;
    for(int j=0;j<3;++j)dm+=grad[(3*a+j)*nc+e]*m0[3*source+j];
    for(int i=0;i<3;++i){double z=u[3*node+i];x[i]+=bary[4*source+a]*z;m[i]+=dm*z;}
  }
  for(int j=0;j<3;++j){pos[j*nm+source]=x[j];moment[j*nm+source]=m[j];}
}
extern "C" __global__ void chipField(int n,const double* pos,const double* mom,const double* obs,double* out) {
  __shared__ double partial[3][128];
  int chip=blockIdx.y,lane=threadIdx.x;
  double s[3]={};
  for(int k=blockIdx.x*128+lane;k<n;k+=gridDim.x*128){
    double r[3],dist=0,dot=0;
    for(int j=0;j<3;++j){r[j]=obs[3*chip+j]-pos[j*n+k];dist+=r[j]*r[j];dot+=r[j]*mom[j*n+k];}
    double scale=dist<1e-14?__longlong_as_double(0x7ff8000000000000ULL):1./(dist*sqrt(dist));
    for(int j=0;j<3;++j)s[j]+=(3.*dot*r[j]/dist-mom[j*n+k])*scale;
  }
  for(int j=0;j<3;++j)partial[j][lane]=s[j];
  __syncthreads();
  for(int stride=64;stride;stride/=2){
    if(lane<stride)for(int j=0;j<3;++j)partial[j][lane]+=partial[j][lane+stride];
    __syncthreads();
  }
  if(!lane)for(int j=0;j<3;++j)out[(chip*gridDim.x+blockIdx.x)*3+j]=partial[j][0];
}
extern "C" __global__ void packResidual(int n,const double* projected,const double* contact,
                                        int blocks,const double* minJ,double* packed) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) packed[i]=projected[i]-contact[i];
  if(i==n) {
    double minimum=minJ[0];
    for(int b=1;b<blocks;++b) minimum=fmin(minimum,minJ[b]);
    packed[n]=minimum;
  }
}
extern "C" __global__ void contactTangentWarp(int count,const int* offsets,const int* nodes,
    const double* weight,const double* jac,double* out) {
  int lane=threadIdx.x%32;
  int term=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(term>=count)return;
  int bin=term/9,component=term%9;
  double sum=0.;
  for(int j=offsets[bin]+lane;j<offsets[bin+1];j+=32)
    sum+=weight[j]*jac[9*nodes[j]+component];
  for(int shift=16;shift;shift/=2) sum+=__shfl_down_sync(0xffffffff,sum,shift);
  if(lane==0) out[term]=sum;
}
// Small-strain terms are evaluated without subtracting two nearly equal stresses.
// The standard FP64 material kernel still checks every accepted equilibrium.
extern "C" __global__ void materialMixed(int n,const int* nodes,const double* grad,
    const double* vol,const double* mu,const double* lambda,const double* u,
    double* local,double* minima) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  float J=1.f;
  if(e<n){
    float g[4][3], H[3][3]={}, C[3][3], P[3][3];
    for(int a=0;a<4;++a){
      int v=nodes[a*n+e];
      for(int j=0;j<3;++j)g[a][j]=float(grad[(a*3+j)*n+e]);
      for(int i=0;i<3;++i){
        float d=float(u[3*v+i]);
        for(int j=0;j<3;++j)H[i][j]=fmaf(d,g[a][j],H[i][j]);
      }
    }
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)
      C[i][j]=H[(i+1)%3][(j+1)%3]*H[(i+2)%3][(j+2)%3]-H[(i+2)%3][(j+1)%3]*H[(i+1)%3][(j+2)%3];
    float t=H[0][0]+H[1][1]+H[2][2];
    float high=C[0][0]+C[1][1]+C[2][2]+H[0][0]*C[0][0]+H[0][1]*C[0][1]+H[0][2]*C[0][2];
    J=1.f+(t+high);
    float r=1.f/J,b=float(lambda[e])*log1pf(t+high)*r,m=float(mu[e]),volume=float(vol[e]);
    for(int i=0;i<3;++i)for(int j=0;j<3;++j){
      float sym=H[j][i]-C[i][j];
      P[i][j]=volume*(m*(H[i][j]+(sym+(i==j?high:0.f))*r)+b*((i==j?1.f+t:0.f)-sym));
    }
    for(int a=0;a<4;++a)for(int i=0;i<3;++i)
      local[(3*a+i)*n+e]=P[i][0]*g[a][0]+P[i][1]*g[a][1]+P[i][2]*g[a][2];
  }
  __shared__ float warpMin[4];
  for(int offset=16;offset;offset>>=1)J=fminf(J,__shfl_down_sync(0xffffffff,J,offset));
  if((threadIdx.x&31)==0)warpMin[threadIdx.x>>5]=J;
  __syncthreads();
  if(!threadIdx.x)minima[blockIdx.x]=fminf(fminf(warpMin[0],warpMin[1]),fminf(warpMin[2],warpMin[3]));
}

extern "C" __global__ void projectPieces(int n,const int* begin,const int* end,
    const int* index,const double* weights,const double* fine,double* partial){
  int part=blockIdx.x;
  double v[3]={};
  for(int i=begin[part]+threadIdx.x;i<end[part];i+=blockDim.x){
    int row=index[i];
    for(int j=0;j<3;++j)v[j]+=weights[i]*fine[row+j];
  }
  __shared__ double shared[12];
  for(int j=0;j<3;++j){
    double value=v[j];
    for(int shift=16;shift;shift>>=1)value+=__shfl_down_sync(0xffffffff,value,shift);
    if((threadIdx.x&31)==0)shared[4*j+(threadIdx.x>>5)]=value;
  }
  __syncthreads();
  if(threadIdx.x<3){
    int i=4*threadIdx.x;
    partial[3*part+threadIdx.x]=(shared[i]+shared[i+1])+(shared[i+2]+shared[i+3]);
  }
}
extern "C" __global__ void projectFinish(int n,const int* offsets,const double* parts,double* result){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  double value=0;
  for(int p=offsets[i/3];p<offsets[i/3+1];++p)value+=parts[3*p+i%3];
  result[i]=value;
}
// Positive elastic tangent for preconditioning. The material and contact
// residual, and the operator used by Krylov, retain their original equations.
extern "C" __global__ void positiveBlocks(int n,int nb,const int* offsets,const int* list,
    const int* contactIndex,const double* p,const double* vol,const double* mu,
    const double* lambda,const double* contact,float* out){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=nb)return;
  double H[9]={};
  for(int k=offsets[i];k<offsets[i+1];++k){
    int entry=list[k],e=entry/16,a=(entry/4)%4,b=entry%4;
    double pa[3],pb[3],dot=0;
    for(int k=0;k<3;++k){
      pa[k]=p[(3*a+k)*n+e];pb[k]=p[(3*b+k)*n+e];dot+=pa[k]*pb[k];
    }
    for(int s=0;s<3;++s)for(int t=0;t<3;++t)
      H[3*s+t]+=vol[e]*(mu[e]*((s==t?dot:0.)+pb[s]*pa[t])+lambda[e]*pa[s]*pb[t]);
  }
  int surface=contactIndex[i];
  for(int j=0;j<9;++j)out[9*i+j]=float(H[j]+(surface>=0?contact[9*surface+j]:0.));
}
