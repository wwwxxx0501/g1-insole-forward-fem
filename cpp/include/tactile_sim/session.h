#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
namespace tactile_sim {
struct SimConfig {std::string path;};
struct GraphAuditReport {int nodes=0,host=0,conditions=0;};

// 与 MuJoCo site_xpos / site_xmat(行主序 3x3) 直接内存兼容，单位恒为 SI(m)
struct Pose {
  double pos_m[3] = {0.0, 0.0, 0.0};
  double mat[9]   = {1,0,0, 0,1,0, 0,0,1}; // 刚体局部系 -> 世界系旋转矩阵 R（行主序）
};

// 与 MuJoCo mj_objectVelocity 语义对齐（世界系线速度 m/s + 角速度 rad/s）
struct Twist {
  double linear_mps[3]  = {0.0, 0.0, 0.0};
  double angular_radps[3] = {0.0, 0.0, 0.0};
};

enum class TargetKind { Sphere, Plane, Box, Cylinder, Capsule }; // Phase 1a 仅实现 Sphere；Capsule 用于线缆分段（MuJoCo cable 插件的胶囊段），Box 用于 USB 插头外壳；MeshSDF 不做

struct ContactTarget {
  TargetKind kind = TargetKind::Sphere;
  int32_t body_id  = -1;              // MuJoCo 对应刚体 ID（按目标回施反作用力；独立测试填 -1）
  int32_t geom_id  = -1;              // MuJoCo 稳定几何 ID（用于多几何刚体与摩擦历史关联）
  Pose  pose;                         // Sphere: 球心；Plane: 参考点 + mat 第3列法向；Box/Cyl/Cap: 中心与主轴姿态
  Twist twist;                        // 目标刚体速度（静态地面/固定压头为零）
  double radius_m          = 0.005;   // Sphere / Cylinder / Capsule 半径（m）
  double half_height_m     = 0.0;     // Cylinder / Capsule 半高（m）
  double half_extents_m[3] = {0, 0, 0}; // Box 半边长（m）
  double edge_radius_m     = 0.0;     // Box/Cylinder 倒角半径（m，保证 C2 光滑法向）
};

static constexpr int kMaxContactTargets = 8; // 定长 POD 数组：零堆分配、兼容 C ABI；8 个以覆盖 20 mm 指面同时压住 3–6 段线缆胶囊 + 相邻台面/卡扣

struct TargetWrench {
  int32_t body_id = -1;
  int32_t geom_id = -1;
  double force_N[3]   = {0.0, 0.0, 0.0}; // 施加到 pad 上的分量（pad/PCB 局部系，参考点为 pad 原点；反作用力取负施于 body_id）
  double torque_Nm[3] = {0.0, 0.0, 0.0};
};

enum EvalMask : uint32_t {
  kEvalSupport  = 1u << 0,  // 求解支撑力学（MuJoCo mjPLUGIN_PASSIVE 路径）
  kEvalObserver = 1u << 1,  // 求解独立磁观测网（DualMeshObserver 中的 Z4M）
  kEvalHall     = 1u << 2,  // 计算 Hall 磁场读出（MuJoCo mjPLUGIN_SENSOR 按 rate_Hz 触发）
};

enum OutputMask : uint32_t {
  kOutWrench       = 1u << 0, // 默认开启：force_N, torque_Nm（极小载荷）
  kOutHall         = 1u << 1, // 当 eval_mask 含 kEvalHall 时输出 hall_T
  kOutDiagnostics  = 1u << 2, // 默认开启：StepDiagnostics
  kOutGap          = 1u << 3, // 可选（大数组，仅订阅 _gap 传感器时开启 D2H）
  kOutPressure     = 1u << 4, // 可选（大数组，仅订阅 _pressure 传感器时开启 D2H）
  kOutDisplacement = 1u << 5, // 可选（3N 数组，仅订阅 _displacement / 可视化时开启 D2H）
};

struct StepInput {
  double sim_time_s = 0.0;  // MuJoCo d->time（用于幂等缓存键与速率解耦）
  double dt_s       = 0.001;// MuJoCo m->opt.timestep（FR3 准静态不使用；G1/FR3 v11 黏弹性与摩擦使用）
  Pose   pad_pose;          // 传感器 PCB / 垫片在世界系的位姿（FR3 固定指尖为单位阵+原点）
  Twist  pad_twist;         // 传感器 PCB / 垫片在世界系的速度（FR3 为零）
  ContactTarget targets[kMaxContactTargets]; // 多接触目标列表（Phase 1a 仅使用 num_targets == 1）
  int      num_targets = 1;
  uint32_t eval_mask   = kEvalSupport | kEvalHall;
  uint32_t output_mask = kOutWrench | kOutHall | kOutDiagnostics;
};

struct StepDiagnostics {
  // 以下 6 项直接对应现有 MuJoCo 插件 _diagnostics 传感器的 6 个槽位：
  double max_node_residual_N = 0.0; // slot 0
  int    newton_iters        = 0;   // slot 1（主牛顿 + 续算总轮数）
  double min_J               = 1.0; // slot 2
  int    active_contacts     = 0;   // slot 3
  int    cumulative_failures = 0;   // slot 4
  double max_penetration_mm  = 0.0; // slot 5（若全无穿透则为 0，否则取 max(0, -min_gap_mm)）

  // 扩展科研与验收诊断：
  double global_l2_residual_N = 0.0;
  double min_gap_m            = 0.0;
  double min_triangle_d_m     = 0.0;
  int    primary_newton       = 0;
  int    continuation_newton  = 0;
  int    factor_count         = 0;
  int    krylov_iters         = 0;
  int    last_backtracks      = 0;
  bool   ok                   = false;
  bool   linear_fail          = false;
  bool   cache_hit            = false;
  double wall_ms = 0.0, gpu_ms = 0.0, gpu_compute_ms = 0.0, h2d_ms = 0.0, d2h_ms = 0.0;
};

struct StepOutput {
  // 统一口径：pad/PCB 局部坐标系，力矩参考点为 pad/PCB 原点，SI 单位（N, N·m）
  double force_N[3]   = {0.0, 0.0, 0.0}; // 垫片所受总合力
  double torque_Nm[3] = {0.0, 0.0, 0.0}; // 垫片所受总力矩
  TargetWrench target_wrenches[kMaxContactTargets]; // 分目标力/力矩（供 MuJoCo 对每个 body_id 成对 mj_applyFT）
  int    num_target_wrenches = 0;
  // 统一口径：SI Tesla (T)，长度 3 * n_sensors（FR3 历史为 1 芯片=3；v11 为 9 芯片=27；G1 为 112 芯片=336）
  // MuJoCo 适配器按需减 B_zero 并 ×1e6 转为 µT
  std::vector<double> hall_T;
  StepDiagnostics diag;
  // 以下大数组仅在 output_mask 显式请求时填充，否则保持空（避免热路径 PCIe 拷贝）
  std::vector<double> gap_mm;
  std::vector<double> pressure_MPa;
  std::vector<double> displacement_mm;
};

struct SessionSnapshot {
  // 可序列化快照，用于 MuJoCo p.copy / plugin_state(mj_getState/mj_setState) / RL 回滚 / 离线复核
  uint64_t committed_version = 0;
  // 支撑网已提交状态：
  std::vector<double> q_comm_m;
  std::vector<double> prev_delta_m;
  std::vector<double> friction_anchors_m; // Phase 1a 为空，后续阶段启用
  // 双网模式下独立磁观测网已提交状态与采样相位（单网模式下为空）：
  std::vector<double> observer_q_comm_m;
  std::vector<double> observer_friction_anchors_m;
  int64_t last_hall_sample_step = -1;
  Pose   prev_pad_pose;
  ContactTarget prev_targets[kMaxContactTargets];
  int    prev_num_targets = 0;
  double prev_travel_m = 0.0;
  std::vector<double> last_hall_T;
  int    cumulative_failures = 0;
  int    observer_substep_failures = 0;
};

class Session {
 public:
  static std::unique_ptr<Session> create(const SimConfig& cfg);
  virtual ~Session() = default;

  // --- 两阶段核心接口（直接映射 MuJoCo p.compute / p.advance） ---
  // 1) 试算：基于已提交状态计算平衡与输出，写入 GPU trial 缓冲，**绝不修改已提交历史状态**。
  //    缓存键必须绑定 (committed_version, sim_time_s, dt_s, pad_pose, pad_twist, targets[0..num_targets-1])，
  //    并独立记录 cached_eval_mask 与 cached_output_mask：同一步内 PASSIVE 先算支撑、SENSOR 再追加 Hall 或大数组时，
  //    仅补算/补拷增量部分，绝不重算已收敛的支撑力学。
  virtual StepOutput evaluate(const StepInput& in) = 0;

  // 2) 异步双流接口（供双脚/多指并行重叠：先对左右脚/指各 submit_evaluate，再各 wait_evaluate）
  virtual void       submit_evaluate(const StepInput& in) = 0;
  virtual StepOutput wait_evaluate() = 0;

  // 3) 提交：将本步成功的 GPU trial 状态异步 D2D 复制到 committed 状态（0 次主机同步，约 0.5 µs）并递增 committed_version。
  //    双网模式下支撑 trial 与观测 trial 独立提交：观测子步失败不回滚已成功的支撑解，且显式累计 observer_substep_failures。
  virtual void commit() = 0;

  // --- 独立基准便捷入口（等价于 evaluate + commit，每步仍严格仅 1 次主机同步） ---
  StepOutput step(const StepInput& in) {
    StepOutput out = evaluate(in);
    commit();
    return out;
  }

  // --- 生命周期与审计接口 ---
  virtual void reset() = 0; // 恢复到配置初态并清空缓存与失败计数（映射 MuJoCo p.reset）
  virtual SessionSnapshot save_snapshot() const = 0;
  virtual void load_snapshot(const SessionSnapshot& snap) = 0;

  virtual int n_sensors() const = 0;
  virtual std::vector<double> hall_zero_T() const = 0; // 无载参考磁场 B_0（T），供适配器计算 delta
  virtual GraphAuditReport audit_graph() const = 0;
  virtual std::vector<double> export_displacement_m() const = 0; // 导出已提交自由位移（m），供离线 FP64 残差复核
};

} // namespace tactile_si
