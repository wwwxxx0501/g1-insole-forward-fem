// Per-film-tet quadrature. Integer mapping includes rigid nodes through zero displacement.
__global__ void hall_sources(int nt,int nq,const int* ft,const int* nid,const float* X,const float* grad,const float* vol,const float* rule,const float* sensor,const double* q,float3* parts){
 int i=blockIdx.x*128+threadIdx.x;float3 B{};if(i<nt*nq){int e=i/nq,k=i%nq;float pos[3]={},dir[3]={};
 for(int a=0;a<4;a++){int j=ft[4*e+a],id=nid[j];for(int c=0;c<3;c++){float x=X[3*j+c]+(id<0?0.f:float(q[id*3+c]));pos[c]+=rule[k*5+a]*x;dir[c]+=grad[e*12+a*3+2]*x;}}
 float v[3],rr=0,mr=0;float weight=vol[e]*rule[k*5+4]*float(.08/(4e-7*3.141592653589793));for(int c=0;c<3;c++){dir[c]*=weight;v[c]=sensor[c]-pos[c];rr+=v[c]*v[c];mr+=dir[c]*v[c];}
 float s=powf(rr,-1.5f);B=make_float3((3*v[0]*mr/rr-dir[0])*s,(3*v[1]*mr/rr-dir[1])*s,(3*v[2]*mr/rr-dir[2])*s);}
 __shared__ float3 a[128];int t=threadIdx.x;a[t]=B;__syncthreads();for(int j=64;j;j/=2){if(t<j){a[t].x+=a[t+j].x;a[t].y+=a[t+j].y;a[t].z+=a[t+j].z;}__syncthreads();}if(!t)parts[blockIdx.x]=a[0];
}
__global__ void hall_sum(int n,const float3* p,Frame* f){
 int t=threadIdx.x;float3 v{};for(int i=t;i<n;i+=128){v.x+=p[i].x;v.y+=p[i].y;v.z+=p[i].z;}
 __shared__ float3 a[128];a[t]=v;__syncthreads();for(int j=64;j;j/=2){if(t<j){a[t].x+=a[t+j].x;a[t].y+=a[t+j].y;a[t].z+=a[t+j].z;}__syncthreads();}if(!t){f->hall[0]=a[0].x*1e-7f;f->hall[1]=a[0].y*1e-7f;f->hall[2]=a[0].z*1e-7f;}
}
