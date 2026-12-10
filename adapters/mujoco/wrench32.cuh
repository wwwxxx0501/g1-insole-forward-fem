// Sum force and moment with FP32 arithmetic using two FP32 words per value.
// The six final sums are converted to MuJoCo's scalar ABI at publication.
namespace wrench32 {
struct Sum {float hi,lo;};
__device__ inline Sum split(double x){
 const unsigned long long bits=__double_as_longlong(x);
 const int exponent=int((bits>>52)&2047);
 float tail=ldexpf(float(unsigned(bits)&0x1fffffffu),exponent-1075);
 return {__double2float_rz(x),bits>>63?-tail:tail};
}
__device__ inline Sum add(Sum x,Sum y){
 float h=__fadd_rn(x.hi,y.hi),b=__fsub_rn(h,x.hi);
 float err=__fadd_rn(__fsub_rn(x.hi,__fsub_rn(h,b)),__fsub_rn(y.hi,b));
 err=__fadd_rn(err,__fadd_rn(x.lo,y.lo));
 float hi=__fadd_rn(h,err);
 return {hi,__fadd_rn(__fsub_rn(h,hi),err)};
}
__device__ inline Sum mul(Sum x,Sum y){
 float hi=__fmul_rn(x.hi,y.hi);
 float lo=fmaf(x.hi,y.hi,-hi);
 return {hi,fmaf(x.hi,y.lo,fmaf(x.lo,y.hi,lo))};
}
__device__ inline Sum reduce(Sum v,Sum* scratch){
 int t=threadIdx.x;scratch[t]=v;__syncthreads();
 for(int j=64;j;j>>=1){if(t<j)scratch[t]=add(scratch[t],scratch[t+j]);__syncthreads();}
 return scratch[0];
}
__global__ void tiles(int nq,int order,const double* gaps,double cutoff,const double* force,const double* point,Sum* partial){
 int c=blockIdx.y;
 Sum v{};
 for(int k=128*blockIdx.x+threadIdx.x;k<nq;k+=128*gridDim.x){
  if(gaps && __double_as_longlong(gaps[k/order])>__double_as_longlong(cutoff))continue;
  if(c<3){v=add(v,split(force[3*k+c]));continue;}
  int i=(c-2)%3,j=(c-1)%3;
  Sum fi=split(force[3*k+i]),fj=split(force[3*k+j]);
  if(fi.hi==0.f && fj.hi==0.f)continue;
  Sum a=mul(split(point[3*k+i]),fj),b=mul(split(point[3*k+j]),fi);
  v=add(v,add(a,{-b.hi,-b.lo}));
 }
 __shared__ Sum sums[128];v=reduce(v,sums);
 if(!threadIdx.x)partial[c*gridDim.x+blockIdx.x]=v;
}
__global__ void finish(int n,const Sum* partial,double* out){
 int c=blockIdx.x,t=threadIdx.x;
 __shared__ Sum sums[128];Sum v=reduce(t<n?partial[c*n+t]:Sum{},sums);
 if(!t){
  if(c>=3)v=mul(v,split(.001));
  out[c]=double(v.hi)+double(v.lo);
 }
}
}
