#include "unified/cpp/runtime/mesh_column_seed.cuh"
#include <array>
#include <cmath>
#include <stdexcept>
using tactile::V;
void require(bool good){if(!good)throw std::runtime_error("material column invariant");}
int main(){
 const double c=std::cos(.014),s=std::sin(.014);
 const double from[12]={1,0,0,0,1,0,0,0,1,0,0,2};
 const double to[12]={c,0,s,0,1,0,-s,0,c,-.15,.12,1.7};
 for(double fixed:{-.5,0.,1.}){
  const double h=2.5, gap=.003;
  V basal{{0,0,fixed}},upper{{0,0,2.+gap}};
  auto zero=tactile::mesh_column_increment(basal,fixed,upper[2],fixed,h,false,from,to);
  for(int j=0;j<3;j++)require(zero[j]==0.);
  auto displace=[&](V p,bool surface){
   auto dx=tactile::mesh_column_increment(p,fixed,upper[2],surface?h:fixed,h,surface,from,to);
   for(int j=0;j<3;j++)p[j]+=dx[j];
   return p;
  };
  // A translated and rotated skin triangle retains its physical separation.
  V a=displace(upper,true),b=displace(V{{.2,0,upper[2]}},true),e=displace(V{{0,.2,upper[2]}},true);
  for(auto y:{a,b,e})require(std::abs(tactile::link_local(to,y)[2]-gap)<1.e-13);
   auto u=tactile::minus(b,basal),v=tactile::minus(e,basal);
   V cross{{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]}};
   auto triple=tactile::dot(tactile::minus(a,basal),cross);
   require(triple>0.);
  require(upper[2]==2.+gap);
 }
}
