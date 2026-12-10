#pragma once
#include "mesh_target_build.h"
#include <map>
#include <tuple>
#include <vector>
#include <cmath>
namespace mesh_test {
using namespace tactile::mesh;
struct Input{std::vector<Vec> v;std::vector<Triangle> t;};
// Boundary of an occupied voxel union. Shared lattice vertices are welded.
inline Input voxels(const std::vector<std::array<int,3>>& cells,double step=1.){
 Input out;std::map<std::array<int,3>,bool> occupied;
 for(auto c:cells)occupied[c]=true;
 std::map<std::array<int,3>,int> indices;
 auto vertex=[&](std::array<int,3> p){auto i=indices.find(p);if(i!=indices.end())return i->second;
  int id=out.v.size();out.v.push_back({{p[0]*step,p[1]*step,p[2]*step}});indices[p]=id;return id;};
 for(auto c:cells)for(int a=0;a<3;++a)for(int side=0;side<2;++side){
  auto neighbor=c;neighbor[a]+=side?1:-1;if(occupied.count(neighbor))continue;
  int b=(a+1)%3,d=(a+2)%3;std::array<int,3> corner[4]={c,c,c,c};
  for(auto& p:corner)p[a]+=side;
  corner[1][b]++;corner[2][b]++;corner[2][d]++;corner[3][d]++;
  int ids[4];for(int j=0;j<4;++j)ids[j]=vertex(corner[j]);
  if(side){out.t.push_back({{ids[0],ids[1],ids[2]}});out.t.push_back({{ids[0],ids[2],ids[3]}});}
  else {out.t.push_back({{ids[0],ids[2],ids[1]}});out.t.push_back({{ids[0],ids[3],ids[2]}});}
 }
 return out;
}
inline Input box(double hx=1,double hy=1,double hz=1){
 auto b=voxels({{0,0,0}},2.);
 for(auto& v:b.v){v[0]=(v[0]-1)*hx;v[1]=(v[1]-1)*hy;v[2]=(v[2]-1)*hz;}return b;
}
inline Input sphere(int n,double radius=5.){
 Input out;const double pi=acos(-1.);
 out.v.push_back({{0,0,radius}});
 for(int j=1;j<n;++j)for(int k=0;k<2*n;++k){
  double theta=pi*j/n,phi=pi*k/n;
  out.v.push_back({{radius*sin(theta)*cos(phi),radius*sin(theta)*sin(phi),radius*cos(theta)}});
 }
 int south=out.v.size();out.v.push_back({{0,0,-radius}});
 auto id=[&](int j,int k){return 1+(j-1)*2*n+(k+2*n)%(2*n);};
 for(int k=0;k<2*n;++k){
  out.t.push_back({{0,id(1,k),id(1,k+1)}});
  for(int j=1;j<n-1;++j){out.t.push_back({{id(j,k),id(j+1,k),id(j+1,k+1)}});
   out.t.push_back({{id(j,k),id(j+1,k+1),id(j,k+1)}});}
  out.t.push_back({{id(n-1,k),south,id(n-1,k+1)}});
 }return out;
}
inline Input cylinder(int n,double radius=3.,double half=2.){
 Input out;double pi=acos(-1.);
 for(int j=0;j<2;++j)for(int k=0;k<n;++k)
  out.v.push_back({{radius*cos(2*pi*k/n),radius*sin(2*pi*k/n),(j?1:-1)*half}});
 int lo=out.v.size();out.v.push_back({{0,0,-half}});int hi=out.v.size();out.v.push_back({{0,0,half}});
 for(int k=0;k<n;++k){int l=(k+1)%n;
  out.t.push_back({{k,l,n+l}});out.t.push_back({{k,n+l,n+k}});
  out.t.push_back({{lo,l,k}});out.t.push_back({{hi,n+k,n+l}});
 }return out;
}
}

