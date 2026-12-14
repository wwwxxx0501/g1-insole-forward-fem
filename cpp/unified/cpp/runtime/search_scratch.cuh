#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include "lu_krylov.cuh"

extern "C" void dispose_unified_graph(void*);
// Private to one solve context. A context is bound to one ordered stream.
struct SearchScratch {
 // Borrowed from this pad's independently owned lower-triangle cuDSS context.
 LinearMemory lagged_spd{};int spd_attempts{},spd_accepted{};
 int* factor_kind{};lu_krylov::Work cached_lu;bool numeric_available{};
 void* primary_graph{};void* other_graph{};bool graph_enabled{},resume_after_graph{};int graph_primary_calls{},graph_recoveries{},graph_completions{};
 int* mg_round_probe{};float* mg_ridge_trace{};
 cudaGraph_t mg_numeric{},mg_normalize{};float* mg_eta{};int* mg_refreshed{};const int* mg_iterations{};int* mg_reusable{};bool mg_reuse{};int mg_blocks{};float* mg_last_matrix{};unsigned char* mg_active_saved{};double* mg_saved_u{};
 cudaGraph_t backup_start{},backup_iteration{},backup_post{};const int* backup_live{};
 cudaGraph_t half_head{},half_tail{};const int* half_needed{};
 const int *bsr_row{},*bsr_col{}; // immutable finest-level sparsity, owned by the bound pad
 cudaGraph_t mg_source[4]{};const int* krylov_live{};
 cudaGraphExec_t mg_refresh{},mg_solve{},mg_unpack{};
 // Host-only totals include superseded passes. Never used by solver decisions.
 long long passes{}, assessments{}, rejected_trials{}, linear_checks{};
 double last_defect{},peak_defect{};
 int pure_refresh32_count{};
 int graph_calls{},graph_fallbacks{},coupled_rounds{},lagged_rounds{},last_search_rounds{};
 unsigned* link_masks{};
 unsigned long long* feature_bits{};
 int* inactive_faces{};size_t face_capacity{};
 static constexpr int check_blocks=128;
 double* partials{};
 double* loads{};
 float* direction{};float* merit_weights{};float* float_residual{};
 size_t load_capacity{}, direction_capacity{};
 SearchScratch()=default;
 SearchScratch(const SearchScratch&)=delete;
 SearchScratch& operator=(const SearchScratch&)=delete;
 void clear_graphs(){if(other_graph)dispose_unified_graph(other_graph);if(primary_graph)dispose_unified_graph(primary_graph);other_graph=primary_graph=nullptr;}
 ~SearchScratch(){clear_graphs();if(factor_kind)cudaFree(factor_kind);if(mg_saved_u)cudaFree(mg_saved_u);if(mg_active_saved)cudaFree(mg_active_saved);if(feature_bits)cudaFree(feature_bits);if(float_residual)cudaFree(float_residual);if(link_masks)cudaFree(link_masks);if(partials)cudaFree(partials);if(merit_weights)cudaFree(merit_weights);if(inactive_faces)cudaFree(inactive_faces);if(loads)cudaFree(loads);if(direction)cudaFree(direction);}
 bool reserve(size_t load_count,size_t dofs,size_t faces=0){
  if(!partials && cudaMalloc(&partials,4*check_blocks*sizeof(double))!=cudaSuccess)return false;
  if(faces>face_capacity){
   int* next=nullptr;
   if(cudaMalloc(&next,faces*sizeof(int))!=cudaSuccess)return false;
   if(inactive_faces)cudaFree(inactive_faces);
   inactive_faces=next;
   unsigned* masks=nullptr;
   if(cudaMalloc(&masks,2*faces*sizeof(unsigned))!=cudaSuccess)return false;
   if(link_masks)cudaFree(link_masks);
   link_masks=masks;face_capacity=faces;
  }
  if(load_count>load_capacity){
   double* next=nullptr;
   if(cudaMalloc(&next,load_count*sizeof(double))!=cudaSuccess)return false;
   if(loads)cudaFree(loads);
   loads=next;load_capacity=load_count;
  }
  if(dofs>direction_capacity){
   float* next=nullptr;
   if(cudaMalloc(&next,dofs*sizeof(float))!=cudaSuccess)return false;
   float* weights=nullptr;
   if(cudaMalloc(&weights,dofs*sizeof(float))!=cudaSuccess){cudaFree(next);return false;}
   if(merit_weights)cudaFree(merit_weights);merit_weights=weights;
   float* residual=nullptr;
   if(cudaMalloc(&residual,dofs*sizeof(float))!=cudaSuccess){cudaFree(next);return false;}
   if(float_residual)cudaFree(float_residual);float_residual=residual;
   if(direction)cudaFree(direction);
   direction=next;direction_capacity=dofs;
  }
  return true;
 }
};
