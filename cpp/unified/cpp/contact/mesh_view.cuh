#pragma once
// Geometry-only PODs: no CUDA allocation, process-global mutable state, or
// MuJoCo dependency. Host owners and device owners supply independent views.
#ifdef __CUDACC_RTC__
#include <math_constants.h>
#ifndef INFINITY
#define INFINITY CUDART_INF
#endif
#ifndef NAN
#define NAN CUDART_NAN
#endif
#else
#include <cmath>
#endif
#ifdef __CUDACC__
#define TM_HD __host__ __device__ inline
#else
#define TM_HD inline
#endif
namespace tactile { namespace mesh {
TM_HD bool finite(double x){
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
 return isfinite(x);
#else
 return std::isfinite(x);
#endif
}
constexpr double Epsilon=2.2204460492503130808472633361816e-16;
struct Vec { double x[3]; TM_HD double& operator[](int i){return x[i];}
 TM_HD double operator[](int i)const{return x[i];} };
TM_HD Vec add(Vec a,Vec b){for(int i=0;i<3;++i)a[i]+=b[i];return a;}
TM_HD Vec sub(Vec a,Vec b){for(int i=0;i<3;++i)a[i]-=b[i];return a;}
TM_HD Vec mul(Vec a,double b){for(int i=0;i<3;++i)a[i]*=b;return a;}
TM_HD double dot(Vec a,Vec b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
TM_HD Vec cross(Vec a,Vec b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
TM_HD double length(Vec a){return sqrt(dot(a,a));}
TM_HD Vec unit(Vec a){double l=length(a);return l>0?mul(a,1/l):Vec{};}
struct Triangle {int v[3];};
struct Node {Vec lo,hi;int left,right,first,count;};
struct MeshView {
 const Vec* vertices=nullptr; const Triangle* triangles=nullptr;
 const Node* nodes=nullptr; const int* order=nullptr;
 const Vec* face_normal=nullptr; const Vec* edge_normal=nullptr;
 const Vec* vertex_normal=nullptr;
 const int* edge_other_vertex=nullptr; const int* edge_key=nullptr;
 const int* vertex_offsets=nullptr; const int* vertex_neighbors=nullptr;
 const int* face_patch=nullptr; const int* vertex_flat=nullptr; int edge_count=0;
 int nv=0,nf=0,nn=0; Vec center{}; double radius=0;
 const Vec* support_normal=nullptr; const double* support_offset=nullptr; int support_count=0;
};
enum class Feature:int {Face=0,Edge=1,Vertex=2};
struct Closest {
 Vec point{}; double squared=INFINITY; Feature feature=Feature::Face;
 int local=0,triangle=-1;
};
struct Jet {
 double d=NAN;Vec n{};double H[9]={};Vec point{};
 Feature feature=Feature::Face;int triangle=-1;
 int nodes_visited=0,triangles_tested=0;bool valid=false,exact=false;
};
constexpr double CoplanarNormalTolerance=1.e-12;
struct Interval {double lower=0,upper=INFINITY;int iterations=0;bool valid=false;int nodes_visited=0,triangles_tested=0;bool support_exit=false;};
} }

