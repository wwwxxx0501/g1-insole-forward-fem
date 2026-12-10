__global__ void normal_tangent(int n,const int* ci,const float* X,const float* b,const float* weights,const float* q,const Frame* f,UnitConstants u,float4* terms){
 int i=blockIdx.x*128+threadIdx.x;if(i>=n)return;double v[3];for(int j=0;j<3;j++){v[j]=double(X[3*i+j])-float(f->center[j]);for(int a=0;a<3;a++)v[j]+=double(b[3*i+a])*q[3*ci[3*i+a]+j];}
 double xy=v[0]*v[0]+v[1]*v[1],R=f->radius,r=sqrt(xy+v[2]*v[2]),d=(xy+(v[2]-R)*(v[2]+R))/(r+R);
 float4 t{};if(d>0&&d<u.dhat){double x=d/u.dhat,y=x-1;t=make_float4(v[0]/r,v[1]/r,v[2]/r,-double(weights[i])*u.gamma*(2*log(x)+4*y/x-y*y/(x*x)));}terms[i]=t;
}
__global__ void triangle_tangent(int n,const int* ptr,const int* id,const float4* terms,const float* b,float* dest){
 int face=blockIdx.x,t=threadIdx.x;if(face>=n||t>=81)return;int a=t/27,k=(t/9)%3,j=(t/3)%3,l=t%3;float sum=0;
 for(int m=ptr[face];m<ptr[face+1];m++){int i=id[m];float4 v=terms[i];const float nn[3]={v.x,v.y,v.z};sum+=b[3*i+a]*b[3*i+k]*v.w*nn[j]*nn[l];}
 dest[face*81+t]=sum;
}
__global__ void gather_blocks(int count,const int* keys,const int* ip,const int* indices,const float* partial,float* K,bool add){
 int id=blockIdx.x*128+threadIdx.x;if(id>=9*count)return;int i=id/9,k=id%9;float sum=add?K[9*keys[i]+k]:0;for(int j=ip[i];j<ip[i+1];j++)sum+=partial[9*indices[j]+k];K[9*keys[i]+k]=sum;
}
