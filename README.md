# G1 双脚鞋垫正向力学模型

给定 G1 双脚的运动、鞋垫几何、材料参数与接触历史，本项目用三维非线性有限元计算两脚的支撑力、力矩、表面压力和磁膜形变，并在每个 1 ms 物理步把六维支撑力回写给 MuJoCo。每 20 步（50 Hz）同步求解一次两脚的完整磁膜位移场。

本项目面向机器人开发与仿真集成，不是触觉传感器标定工具。四套发布配置均**关闭磁偶极积分**，Hall 接口输出零占位；本文报告的全部速度与精度数字都对应这一状态。

- 四套独立 C++/CUDA 求解器源码与目标 GPU 构建脚本
- 两张网格、两套增强基、材料配置与 21 步数值参考
- 回归检查、资产下载、性能调优入口
- 已在 RTX 3060 上完成源码重编译与短窗回归

---

## 1. 计算链路与性能口径

### 1.1 三个时间尺度

| 环节 | 频率 | 本项目状态 | 主要成本 |
|---|---|---|---|
| 支撑力与力矩 | 每个 1 ms 物理步 | 启用 | 非线性平衡迭代、接触、约化求解 |
| 磁膜位移场 | 每 20 步，50 Hz | 启用，全阶 | 1.5 mm 每脚 178,053 自由度 |
| 磁偶极积分 / Hall | 随膜场 | **关闭** | 本发布未计入 |

正确理解这三层，是读懂后面所有数字的前提。

### 1.2 磁学模块的实际状态

磁学实现在 `src/<配置>/hall_gpu.h`：初始化时把磁源的四面体、重心坐标和参考磁矩上传 GPU；每次采样先用当前位移更新磁源位置与磁矩，再对每颗芯片并行累加偶极场。

本发布中，`src/<配置>/insole.cc` 的 `fields()` 在计算膜位移之后立即返回零：

```cpp
Points fields(const Points &u) const {
  Points result(size.hall, V::Zero());
  return result;  // Timing only: disable magnetic field sum, retain full film mechanics.
  ...
}
```

因此：

- `hall_delta_uT` 全为零，`audit.json` 的 `max_hall_uT = 0`，`hall_diagnostics` 反映的是膜场求解，不是磁场；
- **磁膜力学仍然完整执行**，22,003 个膜节点（1.5 mm）或 1,618 个（5 mm）的位移照常保存；
- 速度数字包含"支撑 + 全阶膜场"，不包含磁偶极积分。

重新启用磁学需要删除上述提前返回并重新编译。启用后的代价本发布未测量，Hall 输出也需重新对照原插件验收；在此之前，不应把本仓库的 µT 相关结论用于精度判断。

### 1.3 速度口径

- 一帧 = 双脚共同推进一个 1 ms 物理步。
- `steps/s` = 已完成物理步数 / 整段推进循环墙钟，含策略、审计、同步膜采样，不含初始化与结束后的压缩存档。
- 30 步/s 对应每秒墙钟推进 0.030 s 仿真。
- 短窗口（21 步）包含最初腾空步，不能外推整段步态；长窗口（121 步、10 s）才包含完整落地与承重。

---

## 2. 四套配置

选择维度是**网格密度 × 支撑模型**：1.5 mm 保精度，5 mm 保速度；全阶保数值参考，615 维保吞吐。

| 启动名 | 网格 | 支撑模型 | 关键实现 | 步数 | 优化后步/s | 承重步 P50 | 采样步 P50 |
|---|---|---|---:|---:|---:|---:|---:|
| `1p5-full` | 1.5 mm | 全阶 | 稀疏正定近似刚度预条件 + GPU GMRES，真实非对称切线，原非线性残差验收 | 41 | 0.166 | 7,182 ms | 7,075 ms |
| `1p5-615` | 1.5 mm | 615 维 | 支撑内层用相邻迭代估计材料内力修正，外层重新积分全部四面体；膜场用预条件 GMRES | 121 | 2.614 | 69.9 ms | 6,693 ms |
| `5-full` | 5 mm | 全阶 | 把法向阻尼乘子的接触条件写入半光滑求解，同时检查力残差与逐点互补条件，失败回退 | 121 | 6.577 | 149.5 ms | 231.4 ms |
| `5-615` | 5 mm | 615 维 | 接触乘子带界 Anderson 加速、CUDA Graph、混合精度预测、FP64 全单元残差验收 | 121 | 41.471 | 17.4 ms | 164.5 ms |

> 表中"优化后"相对同网格、同模型的加速前实现；四组分别有 1.19–1.93 倍的同模型提速。所有计时为 RTX 3060 + i7-12700、单台自由基座 G1、磁学关闭。

### 2.1 规模与参数

| 项 | 1.5 mm | 5 mm |
|---|---:|---:|
| 每脚四面体 | 385,097 | 31,204 |
| 每脚膜节点 | 22,003 | 1,618 |
| 接触面节点（每脚） | 11,085 | 789 |
| 615 维构成 | 390 内部 + 225 表面接触块 | 同左 |

两套网格共用材料参数：硅胶 7 mm、E = 0.1601 MPa；磁膜 0.4 mm、E = 0.33 MPa、Br = 0.3624 T、空间周期 5.6891 mm；接触残差容差 1e-5 N。615 是每脚标量自由度总数，两种网格各自使用自己的增强基。

### 2.2 选型建议

| 目标 | 配置 | 理由 |
|---|---|---|
| 数值参考、力学校核 | `1p5-full` | 全阶、全自由度，作为其余配置的对照基准 |
| 1.5 mm 的快速联调 | `1p5-615` | 承重步 70 ms，相对全阶 Fz 误差 5.7–6.7% |
| 5 mm 的精度参考 | `5-full` | 5 mm 内的全阶解，用于区分网格误差与降阶误差 |
| 长步态、批量数据生成 | `5-615` | 五种 10 s 步态 45.8–52.5 步/s，承重步 17 ms |

**5 mm 的精度代价不能忽略**：同一段 1.5 mm 全阶轨迹上，5 mm 全阶的 Fz 相对误差已达 25–27%，5 mm 615 维为 36–37%。5 mm 适合速度优先的场景，不适合作为力的数值参考。

---

## 3. 精度与误差

### 3.1 同模型一致性（优化前 vs 优化后）

同一网格、同一阶模型、同一段轨迹，优化后相对优化前的最大差：

| 配置 | 最大竖直力差 N | 六维分量最大差 | 压力差 | 最大膜位移差 mm |
|---|---:|---:|---:|---:|
| `1p5-full` | 0.00127 | 0.0019% | 0.0010% | 3.47e-05 |
| `1p5-615` | 9.53e-05 | 0.00017% | 0.00019% | 1.20e-04 |
| `5-full` | 0.00482 | 0.0033% | 0.00050% | 3.68e-06 |
| `5-615` | 6.28e-05 | 0.00020% | 0.000045% | 2.69e-07 |

这组数字说明加速没有改变原方程的解；它不说明解本身有多准。

### 3.2 615 维相对全阶的建模误差

各自网格的全阶落地轨迹强制重放相同的基座与关节位置、速度，两条分支独立推进接触历史：

| 网格 | Fz 相对 L2 左 / 右 | Fz 逐步最大差 左 / 右 N | 膜位移最大差 mm |
|---|---:|---:|---:|
| 1.5 mm | 6.70% / 5.67% | 41.8 / 33.7 | 3.66e-05 |
| 5 mm | 8.25% / 7.12% | 65.1 / 56.3 | 8.33e-07 |

### 3.3 跨网格误差（5 mm 对 1.5 mm 全阶）

同一段 41 步轨迹、逐步对齐位置与速度；膜只比较静止坐标重合的 276 个节点：

| 5 mm 支撑模型 | Fz 相对 L2 左 / 右 | 六维分量最大误差 | 共同节点最大膜位移差 |
|---|---:|---:|---:|
| 全阶 | 25.23% / 26.79% | 42.38% | 0.0713 mm |
| 615 维 | 35.68% / 36.88% | 93.08% | 0.0713 mm |

### 3.4 21 步回归阈值

`tools/check.py` 对照 `reference/<配置>/`，要求：

- 支撑与膜场零失败、最小 J > 0、两类残差 ≤ 1e-5 N；
- 逐步 Fz 最大差 ≤ 0.01 N；
- 采样时刻三轴力 ≤ 0.01 N、力矩 ≤ 0.001 N·m、压力 ≤ 1e-4 MPa；
- 单节点膜位移向量差 ≤ 0.001 mm。

这些是**软件回归阈值**，不是物理精度指标。

---

## 4. 安装

已验证平台：Ubuntu Linux x86-64、RTX 3060、CUDA 12.6 用户态库、cuDSS 0.8.0、MuJoCo 4.0.1、Python 3.12。

```bash
git clone https://github.com/wwwxxx0501/g1-insole-forward-fem.git
cd g1-insole-forward-fem
sudo apt-get install git g++ libeigen3-dev python3.12-venv libgl1 libglfw3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-linux-x86_64-py312.lock
python tools/fetch_assets.py
```

说明：

- 固定 wheel 清单对应 Linux x86-64 / CPython 3.12；其他兼容平台可用 `requirements-cuda12.txt` 让 pip 选择本机 wheel。
- 需要舞蹈动作时执行 `python tools/fetch_assets.py --dances`。
- 下载器固定上游提交并核验行走配置、策略权重与舞蹈文件；离线机器可整体复制 `assets/`，运行时用 `--assets` 指定。
- 其他 GPU 需要匹配的驱动、CUDA 与 cuDSS；Windows 需 GPU 透传的 Linux 环境；ARM、WSL、AMD、Apple GPU 未实测。
- 第三方资产许可见 [NOTICE](NOTICE.txt)。

---

## 5. 编译

```bash
export CUDA_VISIBLE_DEVICES=0
python tools/build.py all          # 或 1p5-full / 1p5-615 / 5-full / 5-615
```

编译流程：

1. 通过 CUDA 驱动查询目标卡计算能力；
2. 查询已安装 NVRTC 支持的虚拟架构，取共同最高值生成 PTX；
3. 驱动加载 PTX 后为本机生成指令；
4. 生成的架构与选项写入 `build/<配置>/build.json`。

默认以通用 CPU 指令编译；固定 CPU 后可用 `--native` 重新编译，测量宿主代码优化收益。迁移显卡、CPU、Python 环境或动态库后必须重新编译。

---

## 6. 运行与输出

```bash
python tools/run.py 5-615 --steps 21 --out runs/quick
python tools/check.py runs/quick
```

四套逐一复核：

```bash
set -e
for v in 1p5-full 1p5-615 5-full 5-615; do
  python tools/run.py "$v" --steps 21 --out "runs/landing-$v"
  python tools/check.py "runs/landing-$v"
done
```

长动作：`--motion {slow,reverse,turn,braking,side,dance_102,gangnam_style}`，`--steps 10000` 对应 10 s。用 `--replay runs/xxx/replay.npz` 可让另一模型在完全相同的足部运动历史上推进自己的接触历史。

### 输出文件

| 文件 | 内容 |
|---|---|
| `per_step.csv` | 左右脚逐步 Fz、接触面积、支撑/膜场残差、单步耗时 |
| `world_wrench.npy` | 世界坐标系六维力与力矩（N、N·m） |
| `walk.npz` | `wrench_PCB`、`pressure_MPa`、`film_node`、`film_mm`、`hall_delta_uT`、`diagnostics`、`hall_diagnostics` 等，按 `time_s` 索引 |
| `audit.json` / `stability.json` | 完成步数、失败计数、最小 J、最大支撑力与膜位移 |
| `run.json` / `build.json` / `provenance.json` | 推进时间、GPU 架构、编译选项、动态库位置、输入哈希 |
| `replay.npz` | 每步积分前的姿态与速度，用于同运动对照 |

`walk.npz` 中膜场形状为 `采样数 × 2 脚 × 膜节点数 × 3`；`hall_delta_uT` 形状为 `采样数 × 2 × 112 × 3`，本发布恒为零。

---

## 7. 在目标 GPU 上调优

1. **固定设备与依赖**：`nvidia-smi -L` 确认设备，编译与运行使用相同的 `CUDA_VISIBLE_DEVICES`；插件使用进程可见的第 0 张卡。
2. **建立可移植基线**：默认通用 CPU 指令编译，先在目标机跑 21 步回归；再用 `--native` 重编对比。只有比较虚拟架构时才用 `--arch`，构建器会拒绝不可用的选择。
3. **逐项调参**：`tools/tune.py` 可扫描 OMP/BLAS 线程数并重复计时；独占 GPU、固定功耗与 CPU 负载，保持资产、材料、步长、容差与膜场频率一致。
4. **定位热点**：用 Nsight Systems 区分 CPU 等待、数据搬运、GPU 求解与同步膜帧，再用 Nsight Compute 分析最热的 CUDA 核；分别记录普通承重步与每 20 步的膜场峰值。

```bash
python tools/tune.py 5-615 --out runs/tune --omp 1 2 4 --blas 1 --steps 121 --repeats 3
nsys profile --trace=cuda,nvtx,osrt -o runs/profile python tools/run.py 5-615 --steps 121 --out runs/profile-data
```

---

## 8. 已知限制

- **磁学关闭**：四套配置的 Hall 输出为零，本仓库不能用于磁读数精度验证；重新启用后需重新测量代价与精度。
- **无实物力板真值**：所有"误差"都是相对 1.5 mm 全阶仿真的建模误差，不是实物精度。
- **5 mm 的精度代价大**：Fz 相对 1.5 mm 全阶约 25–37%，只适合速度优先场景。
- **30 步/s 同步交付未达成**：`5-615` 的 41.5 步/s 是 5 mm、磁学关闭、承重步 17 ms 的结果；1.5 mm 615 维仅 2.6 步/s。
- **舞蹈动作未通过**：Dance 102 在 0.860 s、江南 Style 在 1.560 s 首次膜场求解失败；严格模式不产出 10 s 成绩。
- **更换硬件需重新验证**：新 GPU/CPU 必须重跑 21 步回归、短窗性能与所需长动作。
- **短窗口不可外推**：21 步包含腾空段，不能代表整段步态吞吐。

---

## 9. 仓库结构

```
g1-insole-forward-fem/
├── src/{1p5-full,1p5-615,5-full,5-615}/   四套独立求解器快照
├── data/{1p5,5}/                           网格、材料配置、增强基
├── runtime/                                装配、挂载、步态与记录
├── reference/                              四份 21 步数值参考与 RTX 3060 校验
├── tools/                                  构建、资产、运行、校验、调优
├── assets/                                 G1 模型、策略、舞蹈（不随仓库分发权重许可）
└── README.md
```

`src/<配置>/` 中关键文件：

| 文件 | 作用 |
|---|---|
| `insole.cc` | 插件主体：接触、牛顿迭代、输出；`fields()` 为磁学入口 |
| `material.cu` / `material_gpu.h` | 设备端材料核与装配 |
| `hall_gpu.h` | 磁偶极积分（本发布短路） |
| `cuda_direct.h` / `full_direct.h` | cuDSS 直接解 |
| `block_assembly.h` | 稀疏切线装配 |
| `projected_contact.h` / `patch_contact.h` | 投影与分区接触 |

---

## 10. 验证记录与引用

- 四套源码在 RTX 3060 上重新生成 compute_86 PTX 并链接，21 步回归全部通过；相对历史实现的最大差见 `reference/rtx3060-checks/`。
- 全新 Python 3.12 虚拟环境按锁定清单 SHA-256 离线安装，`pip check` 通过，`5-615` 完成短窗回归与调优计时。
- 上游资产固定提交：[G1 宿主模型](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1) · [宇树策略](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy)

如引用本工作，请注明配置名（`1p5-full` / `1p5-615` / `5-full` / `5-615`）与是否启用磁学；不同配置的力与形变结果不可直接混用。
