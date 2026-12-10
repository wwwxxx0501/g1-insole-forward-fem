#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstddef>

namespace {
// A source carries its reference volume and its local magnetization transport T.
// D(r+u)T-D(r) maps the undeformed moment to the differential chip reading.
__global__ void transfer(int n, int nchip, const float* xyz, const float* u,
                         const int* element, const float* transform_minus_identity,
                         const float* weight, const float* chip, float* response) {
    const int s=blockIdx.x*blockDim.x+threadIdx.x;
    const int c=blockIdx.y;
    if (s>=n || c>=nchip) return;
    float r[3],d[3],v[3],r2=0.f,dr2=0.f;
    for(int i=0;i<3;++i){
        r[i]=xyz[3*s+i]-chip[3*c+i];d[i]=u[3*s+i];v[i]=r[i]+d[i];
        r2=fmaf(r[i],r[i],r2);dr2=fmaf(d[i],2.f*r[i]+d[i],dr2);
    }
    const float h0=rsqrtf(r2),h1=rsqrtf(r2+dr2);
    const float h03=h0*h0*h0,h13=h1*h1*h1;
    const float h15=h13*h1*h1;
    const float dh=-dr2*h0*h0*h1*h1/(h0+h1);
    const float dh3=dh*(h0*h0+h0*h1+h1*h1);
    const float dh5=dh*(h0*h0*h0*h0+h03*h1+h0*h0*h1*h1+h0*h13+h13*h1);
    const float* dt=transform_minus_identity+9*element[s];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j){
        float value=3.f*(r[i]*r[j]*dh5+(r[i]*d[j]+d[i]*v[j])*h15)-float(i==j)*dh3;
        for(int k=0;k<3;++k)
            value=fmaf(3.f*v[i]*v[k]*h15-float(i==k)*h13,dt[3*k+j],value);
        response[(size_t(9*c+3*i+j)*n)+s]=value*weight[s];
    }
}
__global__ void waves(int n,int angles,const float* xy,const float* k,float* phase) {
    const int a=blockIdx.x*blockDim.x+threadIdx.x;
    const int s=blockIdx.y*blockDim.y+threadIdx.y;
    if(s>=n || a>=angles)return;
    float sn,cs;sincosf(xy[2*s]*k[2*a]+xy[2*s+1]*k[2*a+1],&sn,&cs);
    phase[size_t(s)*2*angles+2*a]=sn;phase[size_t(s)*2*angles+2*a+1]=cs;
}
}

extern "C" int calibration_transfer(int n,int nchip,const float* xyz,const float* d,
        const int* elem,const float* dt,const float* w,const float* chip,float* a,cudaStream_t stream){
    if(n<=0 || nchip<=0)return -1;
    transfer<<<dim3((n+127)/128,nchip),128,0,stream>>>(n,nchip,xyz,d,elem,dt,w,chip,a);
    return cudaGetLastError();
}
extern "C" int calibration_waves(int n,int count,const float* xy,const float* k,float* phases,cudaStream_t stream){
    if(n<=0 || count<=0)return -1;
    waves<<<dim3((count+15)/16,(n+7)/8),dim3(16,8),0,stream>>>(n,count,xy,k,phases);
    return cudaGetLastError();
}
// Row-major A[9*nchip,n] times the exact sin/cos samples at every requested k.
extern "C" int calibration_project(cublasHandle_t handle,cudaStream_t stream,
        int n,int nchip,int count,const float* a,const float* phases,float* outputs){
    if (!handle || n<=0 || nchip<=0 || count<=0)return -1;
    cublasStatus_t status=cublasSetStream(handle,stream);
    if(status!=CUBLAS_STATUS_SUCCESS)return status;
    status=cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH);
    if(status!=CUBLAS_STATUS_SUCCESS)return status;
    const float alpha=1.f,beta=0.f;
    return cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,2*count,9*nchip,n,&alpha,
                       phases,2*count,a,n,&beta,outputs,2*count);
}
