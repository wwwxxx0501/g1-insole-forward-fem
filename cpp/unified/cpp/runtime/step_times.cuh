#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
namespace tactile {
enum Phase { Geometry,Residual,Tangent,Analysis,Factor,Backsolve,Witness,HallSources,HallRead,Transfer,PhaseCount };
struct StepTimes {
 struct Interval {int stage;cudaEvent_t start,stop;};
 std::vector<Interval> pending;
 double ccd_ms=0.,ccd_host_ms=0.,lagged_sync_ms=0.;
 double gpu[PhaseCount]{},host_solve_ms[2]{},host_hall_ms=0.,host_callback_ms=0.;
 int rounds[2]{},linear_solves[2]{},passes[2]{};
 void clear(){
  for(auto& s:pending){cudaEventDestroy(s.start);cudaEventDestroy(s.stop);}
  pending.clear();
 }
 ~StepTimes(){clear();}
 void reset(){clear();ccd_ms=ccd_host_ms=lagged_sync_ms=0.;for(double& v:gpu)v=0.;for(int i=0;i<2;i++){host_solve_ms[i]=0.;rounds[i]=linear_solves[i]=passes[i]=0;}host_hall_ms=host_callback_ms=0.;}
 void collect(){
  for(auto& s:pending){float ms=0.;if(cudaEventSynchronize(s.stop)!=cudaSuccess||cudaEventElapsedTime(&ms,s.start,s.stop)!=cudaSuccess)throw std::runtime_error("CUDA phase timer");if(s.stage<0)ccd_ms+=ms;else gpu[s.stage]+=ms;}
  clear();
 }
};
struct PhaseSpan {
 StepTimes* ledger;cudaStream_t stream;cudaEvent_t start{},end{};int stage;
 PhaseSpan(StepTimes* l,cudaStream_t s,int id):ledger(l),stream(s),stage(id){
  if(l && (cudaEventCreate(&start)!=cudaSuccess||cudaEventCreate(&end)!=cudaSuccess||cudaEventRecord(start,s)!=cudaSuccess))throw std::runtime_error("CUDA phase begin");
 }
 ~PhaseSpan(){if(ledger){cudaEventRecord(end,stream);ledger->pending.push_back({stage,start,end});}}
};
}
