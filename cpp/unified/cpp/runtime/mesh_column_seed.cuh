#pragma once
#include "../contact/capsule_chain.cuh"

namespace tactile {
// The fixed layer may have a different height in each material column.
__host__ __device__ inline V mesh_column_increment(V y,double base,double upper,double rest_z,
                                                   double rest_upper,bool surface,const double* from,const double* to){
 auto local=link_local(from,y);
 auto rotated=link_vector(to,local,true);
 double fraction=upper>base?(y[2]-base)/(upper-base):(rest_z-base)/(rest_upper-base);
 double weight=surface?1.:fmin(1.,fmax(0.,fraction));
 for(int j=0;j<3;j++)rotated[j]=weight*(to[9+j]+rotated[j]-y[j]);
 return rotated;
}
}
