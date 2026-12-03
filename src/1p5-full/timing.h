#pragma once
#include <chrono>
inline double benchClock() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Stopwatch {
  double& acc;
  double start;
  explicit Stopwatch(double& cumulative):acc(cumulative),start(benchClock()){}
  ~Stopwatch(){acc+=benchClock()-start;}
};
