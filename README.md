# 磁性触觉皮肤统一物理仿真引擎（tactile_sim · v0.3.0）

> **版本说明**：本仓库自 `v0.3.0` 起将原有 G1 双足磁性鞋垫插件与 FR3 双指磁性触觉指垫统一至同一套 **C++17 / CUDA + MuJoCo 4.0.1 原生插件**（`libtactile_sim.so` + `libtactile_mujoco.so`），新增**原始三角面（STL）触觉接触**、**柔性线缆接触**、**G1 斜坡与圆角小台阶受控适配**及 **Python 标准化强化学习环境接口（`FR3TactileEnv` / `G1TactileEnv`）**。  
> 若需检出历史纯鞋垫 `v0.2.2` 版本，可执行 `git clone --branch v0.2.2 https://github.com/wwwxxx0501/g1-insole-forward-fem.git`（原 `v0.2.2` 标签完整保留）。

---

## 一、物理条件与核心参数设定

本仿真器采用**纯物理第一性原理建模**（无代理弹簧近似、无数据驱动拟合、不做静默凸包替代）：

- **超弹性软体有限元**：3D GPU 超弹性 FEM（$F$-bar Neo-Hookean / 可配置 Yeoh 高阶项，消除近不可压缩硅胶体积锁死）。
- **无穿透接触力学**：$C^2$ Log-Barrier 增量势接触（IPC）+ 光滑库仑摩擦；接触力完全由 FEM 求解并直接回传 MuJoCo 动力学循环，保证指垫/鞋垫原生 MuJoCo 接触力 **`native_N = 0`**。
- **磁触觉传感模型**：基于变形后磁膜体网格的 14 点四面体磁偶极子积分，输出每颗 Hall 芯片三轴磁场变化 $\Delta B$（$\mu\text{T}$）与表面连续压力分布（$\text{kPa}$）。
- **数值与验收红线**：全局禁用 `--use_fast_math`；每步强制检查单元无翻转（`min_J > 0`）、连续间隙严格正值（`min_d > 0`）、候选零溢出（`overflow = 0`），并配套独立 CPU FP64 双精度复核器（`apps/verification/mesh_fem_cpu.py` / `fr3_cpu.py` / `independent.py`）。

| 项目 | FR3 双指触觉指垫 | 宇树 G1 双足磁性鞋垫 |
|---|---|---|
| 求解规模（双侧合计） | `5,568 DOF × 2`（`11,136 DOF`） | `59,625 DOF × 2`（`119,250 DOF`） |
| Hall 芯片阵列 | `9 × 2` 颗三轴芯片 | `112 × 2` 颗三轴芯片 |
| 屏障激活厚度 `dh` | `0.005 mm`（`5 µm`） | `0.005 mm`（`5 µm`） |
| 默认仿真步长 `dt` | `1 ms`（柔性线缆 `0.5 ms`） | `1 ms` |
| 在线力平衡残差门 `max_N` | `1e-3 N`（严格标定对拍 `1e-6 N`） | `3e-3 N` |
| 默认摩擦系数 $\mu$ | `0.3` | `0.3` |
| 标定硅胶/磁膜参数 | `configs/calibrated_shared_material.json`<br>`configs/fr3_v11_sensor_cal.json` | `configs/calibrated_shared_material.json`<br>`configs/g1_insole_sensor_cal.json` |
| 支持目标几何 | 解析 Box / Sphere / Cylinder、24 段 `CapsuleChain`、**原始三角面 STL (`Mesh`)** | 解析 `Plane`、受控圆角 `Box`（`r = 0.5 mm`）、`Sphere` |

---

## 二、快速开始：跨机一键编译与验收

**前置环境**：Linux x86-64、NVIDIA GPU + 驱动、CUDA `12.3–12.x`（`nvcc`）、CMake $\ge 3.24$、`g++`（C++17）、`zlib1g-dev`、Python `3.12`；离线视频渲染需 EGL。

```bash
# 1. 克隆仓库并安装 Python / CUDA 运行时依赖
git clone https://github.com/wwwxxx0501/g1-insole-forward-fem.git
cd g1-insole-forward-fem
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 动态探测 MuJoCo / cuDSS / CUPTI / CUDA 并编译原生插件
# 默认针对本机 GPU 架构（native）；跨机编译可用 CUDAARCHS=86 等显式指定
bash apps/build.sh

# 3. 运行 C++ / CUDA 工程回归单测（期望 11/11 全绿）
apps/tactile test

# 4. 跑通 3 个开箱示例（原始 STL 压入、G1 ONNX 行走、标准化 Python Env 接口）
export TACTILE_EXPERIMENTAL_MESH=1
python examples/fr3_my_stl.py --stl tests/assets/stl/box12.stl --output runs/example_stl
python examples/g1_my_policy.py --steps 50 --mesh profiles/g1/candidates/compact_Z4B_diagfix.npz --output runs/example_g1
PYTHONPATH="$PWD/adapters/python:$PYTHONPATH" python tests/test_tactile_env.py
```

- **确定性依赖版本**：见 `requirements-lock.txt`；可选网格预处理工具见 `requirements-mesh.txt`。
- **Docker 构建参考**：仓库提供根目录 `Dockerfile`（`docker build -t tactile-sim .`），已完成隔离虚拟环境从零编译验证。
- **自动 GPU 加速配置**：自 `v0.3.0` 起，`NativePair` 自动应用 `configs/default_runtime.json` 中的 `backend_environment` 加速开关，直接调用 Python 接口或示例脚本即可满速运行（同时保留用户手动环境变量覆写权）。

---

## 三、当前实测进度与速度表现（单卡 RTX 3060 12 GB）

所有速度按统一三列口径披露（**中位 P50 / P99 / 全窗均值**），均包含完整 FEM + IPC + Hall 求解，并保持独立 CPU FP64 双精度复核通过（发布力差 $< 10^{-9}\text{ N}$、`native_N = 0`）：

| 平台 | 验证场景 | 中位 P50（FPS） | P99 | 全窗均值（FPS） | 精度 / 验收结论 |
|---|---|---:|---:|---:|---|
| **FR3** | 24 段柔性线缆（0.5 ms `CapsuleChain`） | **6.67 ms（150.0 FPS）** | 39.86 ms | 8.83 ms（113.3 FPS） | 桌面取线 + 抬升 34.9 mm + 7,500 次触柱零穿柱，CPU 10/10 |
| **FR3** | 12 面方块自由抓取 | **16.19 ms（61.8 FPS）** | ~25 ms | 13.67 ms（73.2 FPS） | C1 压入力差 $6.3\times 10^{-9}\%$，CPU 复核全过 |
| **FR3** | **1,024 面原始 STL 圆柱自由抓取（1,700 步）** | **18.87 ms（53.0 FPS）** | 163.38 ms | 25.82 ms（38.7 FPS） | 50 g 抬升稳持通过；C2 压入力差 **`0.076%`**，CPU 8/8（力差 $3.1\times 10^{-12}\text{ N}$） |
| **FR3** | 196,608 面高密 STL 块（C4） | **42.17 ms（23.7 FPS）** | 208.05 ms | 47.73 ms（21.0 FPS） | 20 万面极限加载压入零溢出（`overflow = 0`） |
| **FR3** | 5,120 面 `ico4` 球体全曲线（`subdiv=12`） | **74.95 ms（13.3 FPS）** | — | — | `0.1–1.0 mm` 全曲线最大误差 **`0.618% < 1%`**，CPU 10/10 |
| **G1** | **双足 ONNX 平地行走（1,500 步，悬空快退后）** | **38.63 ms（25.9 FPS）** | 284.17 ms | **57.24 ms（17.5 FPS）** | 单脚摆动段 **`34.14 ms（29.3 FPS）`**；5,000 步全段前进 `1.73 m` 零摔倒，CPU 8/8 |
| **G1** | 受控斜坡夹具（15° / 17° / 20°） | **58.5–83.4 ms（12–17 FPS）** | 82–85 ms | 61.5–71.5 ms | 3 档斜坡全完成，`native_Fz = 0`，CPU 6/6 |
| **G1** | 受控圆角小台阶（2 / 5 / 10 mm，`r=0.5 mm`） | **104.3 ms（9.6 FPS）** | 128.4 ms | **98.1 ms（10.2 FPS）** | 前掌探出 `58.8 mm` 跨棱支承，开启 `compact_features` 提速 `+24%`，CPU 6/6 |

---

## 四、核心演示预览（1080p 离线渲染）

演示画面均采用离线渲染（仿真计时循环内绝不执行 OpenGL），同步展示真实场景、连续接触压力云图、压力中心与 Hall $|\Delta B|$ 阵列：

| 演示任务 | 预览帧 | 1080p 视频文件 |
|---|---|---|
| **FR3 1,024 面原始 STL 圆柱自由抓取**（1,700 步，`53 FPS`） | ![FR3 STL 圆柱自由抓取](docs/media/smoke_1700_cylinder_STL_4e65553.png) | [观看/下载 MP4](docs/media/smoke_1700_cylinder_STL_4e65553.mp4) |
| **宇树 G1 双足鞋垫 5 秒 ONNX 平地行走**（5,000 步，零摔倒） | ![G1 5秒行走](docs/media/walk_mode3_Z4B_calibrated_5000_3591941.png) | [观看/下载 MP4](docs/media/walk_mode3_Z4B_calibrated_5000_3591941.mp4) |
| **FR3 球体控制对照自由抓取**（完整抬升稳持） | ![FR3 球体自由抓取](docs/media/smoke_1700_sphere_control_ee9a35f.png) | [观看/下载 MP4](docs/media/smoke_1700_sphere_control_ee9a35f.mp4) |

---

## 五、二次开发与第三方适配文档导航

要把本仿真插件接入**你自己的机器人、自己的 `.stl` 物体、自己的控制策略，或更换硅胶材料与 Hall 芯片布局**，请直接按需阅读以下中文指南：

| 适配目标 | 文档入口 | 适用场景 |
|---|---|---|
| **接入其他机械臂 / 灵巧手 / 人形机器人** | [机器人接入与接口.md](机器人接入与接口.md) | MJCF `<extension><plugin>` 挂载、坐标系标定、原生碰撞隔离、`FR3TactileEnv` / `G1TactileEnv` RL 环境接口 |
| **导入自定义 `.stl` 物体** | [自定义物体STL接入指南.md](自定义物体STL接入指南.md) | 网格水密质检、触觉原三角 `0/0` + CoACD 碰撞 `4/8` 双轨分离、`examples/fr3_my_stl.py` 与 `stl_conformance.py` |
| **接入 G1 自定义 ONNX 策略与地形** | [G1双脚行走与地形适配.md](G1双脚行走与地形适配.md) | 替换 29-DOF 行走策略、`compact_Z4B_diagfix` 网格选型、斜坡与 `2/5/10 mm` 圆角小台阶夹具复现 |
| **更换硅胶材料、磁膜与 Hall 阵列** | [自定义材料与传感器指南.md](自定义材料与传感器指南.md) | 修改 `calibrated_shared_material.json`、磁膜参数、自定义芯片坐标/体网格及 CPU FP64 独立复核 |
| **核对全量能力边界与测试口径** | [docs/CAPABILITY_MATRIX.md](docs/CAPABILITY_MATRIX.md) | 逐形状/逐地形的已验证范围、速度三列口径与当前边界 |

---

## 六、目录结构速览

```text
├── adapters/
│   ├── mujoco/          # MuJoCo 4.0.1 原生插件 (unified.cu -> libtactile_mujoco.so)
│   └── python/          # NativePair (unified.py) 与标准 RL 接口 (tactile_env.py)
├── apps/                # 统一入口 (apps/tactile)、抓取/行走/地形/符合性测试与离线视频渲染
├── configs/             # 运行时加速配置、标定硅胶材料与 FR3/G1 磁膜传感器参数
├── cpp/                 # 纯物理 CUDA FEM + IPC + 多重网格 + Hall 求解核心 (libtactile_sim.so)
├── docs/                # 技术文档、能力边界矩阵与演示媒体 (docs/media/)
├── examples/            # 20 行开箱示例 (fr3_my_stl.py, g1_my_policy.py)
├── profiles/            # FR3 / G1 四面体体网格与 Hall 芯片坐标
├── scenes/              # FR3 与 G1 MuJoCo 场景资产、策略配置
├── tests/               # CTest 11 项原生单测、基础 STL 夹具与 Env 契约测试
└── tools/               # 环境激活脚本 (env.sh) 与几何/验证工具
```

---

## 七、当前已知边界与后续路线

- **当前认证范围**：已验证单目标刚体接触（每垫 1 个目标）、FR3 TOP 触觉面、`r = 0.5 mm` 圆角棱、以及上述受控与自由任务。**全部验证属于纯物理仿真与独立 CPU FP64 数学一致性范围，不构成真机 Sim-to-Real 精度承诺**（真实传感器有限敏感体积、温漂、迟滞、安装重复性及物体磁干扰需结合实机样件标定）。
- **持续演进方向**：
  1. 在现有 CUDA Graph 求解器内引入严格保守的精确原语（点-三角 / 边-边）补充屏障，进一步覆盖高曲率锐棱真实 3D 扫描物体与 `r = 0` 直角锐边；
  2. 新增 `Kind::Heightfield` 高度场接口以原生支持复杂起伏地面与连续楼梯，并扩展多目标同步接触（如物体 + 桌面同时接触触觉垫）；
  3. 进一步压低 G1 高冲击落地帧的图退出尖刺（P99），推动双足仿真稳态持续向 30+ FPS 逼近。
