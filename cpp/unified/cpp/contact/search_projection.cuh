#pragma once
// Convert the local face block layout to a 9x9 matrix. Only the linear search
// direction changes; the full coupled traction still decides acceptance.
__device__ void project_psd_9x9(float A[81]) {
 float V[81];
 for(int i=0;i<81;++i){V[i]=0.f;}
 for(int i=0;i<9;++i)V[9*i+i]=1.f;
 // Symmetrize
 for(int i=0;i<9;++i)for(int j=i+1;j<9;++j){float s=0.5f*(A[9*i+j]+A[9*j+i]); A[9*i+j]=A[9*j+i]=s;}
 for(int sweep=0;sweep<8;++sweep){
  float off=0.f;
  for(int p=0;p<9;++p)for(int q=p+1;q<9;++q)off+=A[9*p+q]*A[9*p+q];
  if(off<1.e-26f)break;
  for(int p=0;p<9;++p){
   for(int q=p+1;q<9;++q){
    float apq=A[9*p+q];
    if(fabsf(apq)<1.e-15f)continue;
    float app=A[9*p+p], aqq=A[9*q+q];
    float tau=(aqq-app)/(2.f*apq);
    float t=(tau>=0.f)?(1.f/(tau+sqrtf(1.f+tau*tau))):(-1.f/(-tau+sqrtf(1.f+tau*tau)));
    float c=1.f/sqrtf(1.f+t*t), s=t*c;
    A[9*p+p]=app-t*apq;
    A[9*q+q]=aqq+t*apq;
    A[9*p+q]=A[9*q+p]=0.f;
    for(int r=0;r<9;++r){
     if(r==p||r==q)continue;
     float arp=A[9*r+p], arq=A[9*r+q];
     A[9*r+p]=A[9*p+r]=c*arp-s*arq;
     A[9*r+q]=A[9*q+r]=s*arp+c*arq;
    }
    for(int r=0;r<9;++r){
     float vrp=V[9*r+p], vrq=V[9*r+q];
     V[9*r+p]=c*vrp-s*vrq;
     V[9*r+q]=s*vrp+c*vrq;
    }
   }
  }
 }
 float eig[9];for(int k=0;k<9;++k)eig[k]=A[9*k+k];
 // Reconstruct H = V * diag(max(lam, 0)) * V^T
 for(int i=0;i<9;++i){
  for(int j=i;j<9;++j){
   float sum=0.f;
   for(int k=0;k<9;++k){
    float lam=eig[k];
    if(lam>0.f)sum+=lam*V[9*i+k]*V[9*j+k];
   }
   A[9*i+j]=A[9*j+i]=sum;
  }
 }
}


__global__ void project_face_blocks(int n,const int* slots,float* blocks){
 const int face=blockIdx.x*blockDim.x+threadIdx.x;
 if(face>=n)return;
 float matrix[81];bool nonzero=false;
 for(int r=0;r<9;r++)for(int c=0;c<9;c++){
  int pair=(r/3)*3+c/3;
  float x=slots[face*9+pair]>=0?blocks[face*81+9*pair+3*(r%3)+c%3]:0.f;
  matrix[9*r+c]=x;nonzero|=x!=0.f;
 }
 if(!nonzero)return;
 project_psd_9x9(matrix);
 for(int r=0;r<9;r++)for(int c=0;c<9;c++)
  blocks[face*81+9*((r/3)*3+c/3)+3*(r%3)+c%3]=matrix[9*r+c];
}
