# 磁性触觉皮肤统一物理仿真引擎 · v0.3.2 + RTX 6000D

[**下载 main 源码 ZIP**](https://github.com/wwwxxx0501/g1-insole-forward-fem/archive/refs/heads/main.zip) · [**RTX 6000D 安装和选卡**](docs/RTX6000D.md) · [第一次抓取与自定义运动](docs/STUDIO_QUICKSTART.md) · [原 v0.3.2 发布页](https://github.com/wwwxxx0501/g1-insole-forward-fem/releases/tag/v0.3.2)

**RTX 6000D 用户请下载 main 分支。** 原 v0.3.2 发布包没有本次 CUDA 条件图修复。第一次使用或从旧版升级，请按[专用安装步骤](docs/RTX6000D.md#安装和升级)创建独立环境并重新编译。

已装好的用户可在仓库根目录运行 `apps/rtx6000d 3 bash tools/studio.sh --port 8765`，将 3 换成获分配的物理卡号。打开[工作台](http://127.0.0.1:8765/)，点 **载入示例 → 抬起保持 → 运行仿真**。远程连接和两卡同时使用见[启动指南](docs/RTX6000D.md#启动工作台)。

**FR3 指端已更新为 v12A。** 重启 Studio，刷新页面后点「指端」或「分层」查看。双指满开间距为 68.6 mm。新任务自动使用[新版装配](docs/STUDIO.md#三维视图)。下方 RTX 6000D 的 FR3 数据来自旧指端。

**[RTX 6000D 实测](docs/RTX6000D.md#实测结果)**　两张卡分别通过 16/16 项原生测试。两卡各自运行同一段 24 步 FR3 任务，7 组数组逐字节相同。单卡抓取 50 g 圆柱稳持 1.051 秒，滑移约 0.020 mm。G1 完成 250 步短行走。每个任务使用一张卡。

**v0.3.2 同版更新（2026-12-15）**　[多自由 STL 示例和并行验证](docs/MULTI_STL.md)覆盖 FR3 单指、双指和固定 G1 鞋垫。多物体通过命令行和插件接入，Studio 仍用于单物体编排。升级后请按所用显卡的安装步骤重新编译插件。

本版本在 Linux 上增加了 FR3 三维抓取工作台。导入 STL，选择两指接触位置和目标力，编排平移、转向与落台松开。先在浏览器预演，再运行 CUDA FEM 仿真，查看物体是否滑移、实际指力和 Hall 信号。G1 行走仍使用命令行入口。

![FR3 三维抓取与动作编排](docs/media/studio-motion.webp)

**自定义运动**请按[图文教程](docs/STUDIO_QUICKSTART.md)操作。在工作台点“载入方案”并选择 [15° 搬运](examples/studio/place-15.json) 或 [45° 分段运动](examples/studio/turn-45.json)。两个方案都内置了圆柱 STL。

有关双垫诊断、显存预算与求解器残差复用，见 [GPU 调优验证](docs/STUDIO_CHECKS.md) 和 [FEM 对照与动作验收](docs/GRASP_CHECKS.md)。

<details>
<summary>历史版本与数值验证范围</summary>

> 本仓库自 `v0.3.0` 起将原有 G1 双足磁性鞋垫插件与 FR3 双指磁性触觉指垫统一至同一套 **C++17 / CUDA + MuJoCo 4.0.1 原生插件**（`libtactile_sim.so` + `libtactile_mujoco.so`）。
> **v0.3.1 历史验证**（内部里程碑 `v1.0-rc1`）
> 1. **Pure IPC 精确原语接触与真实 YCB 扫描网格**：支持真实 3D 扫描网格的点-三角/边-边精确无穿透屏障（`TACTILE_MESH_PURE_IPC=1`），附带 5 件冻结盲测与多物体验证资产；
> 2. **全栈同二进制逐字节确定性**：FR3 Pure IPC、G1 平地/斜坡与 FR3 柔性线缆（`CapsuleChain`）全栈实现同二进制双跑 `Δqpos = Δforce = ΔHall = 0`；
> 3. **双垫并行加速（零数值差）**：Pure Mesh 双指/双足并行求解合入主线，FR3 `011_banana` 提速 **1.32×**（均值 `32.07 ms`，`31.2 step/s`）、`004_sugar_box` 提速 **1.27×**（均值 `39.35 ms`，`25.4 step/s`），24/24 对照逐字节一致；
> 4. **磁学大变形护栏与独立复现闭环**：新增 G1 单足位移 `> 8 mm` 自动回退全域偶极积分护栏（D2）、`CTest 16/16` + `pytest 96/96` 全绿、独立清洁目录复现脚本 `tools/reproduce_delivery.sh`，并在 [docs/CAPABILITY_MATRIX_V1.md](docs/CAPABILITY_MATRIX_V1.md) 中逐工况明码披露已验证范围与边界。

</details>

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

## 二、选择安装方式

**RTX 6000D** 请直接使用 [sm_120 安装与验收指南](docs/RTX6000D.md#安装和升级)，跳过下方旧版命令。

### 原 v0.3.2 环境（RTX 3060）

**前置环境**：Linux x86-64、NVIDIA GPU + 驱动、CUDA `12.3–12.x`（`nvcc`）、CMake $\ge 3.24$、`g++`（C++17）、`zlib1g-dev`、Python `3.12`；离线视频渲染需 EGL。

```bash
# 1. 克隆仓库并安装 Python / CUDA 运行时依赖
git clone --branch v0.3.2 https://github.com/wwwxxx0501/g1-insole-forward-fem.git
cd g1-insole-forward-fem
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-mesh.txt

# 2. 动态探测 MuJoCo / cuDSS / CUPTI / CUDA 并编译原生插件
# 默认针对本机 GPU 架构（native）；跨机编译可用 CUDAARCHS=86 等显式指定
bash apps/build.sh

# 3. 打开三维工作台。按 Ctrl+C 停止服务后再执行其余命令
bash tools/studio.sh

# 可选回归测试。无历史冲击记录时，一项 G1 恢复测试会跳过
python -m pip install pytest
apps/tactile test
source tools/env.sh
"$PY" -m pytest -q tests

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

## 三、原版速度记录（单卡 RTX 3060 12 GB）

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
| **导入 STL 并编排动作** | [三维工作台图文教程](docs/STUDIO_QUICKSTART.md) | 示例方案、六个轨迹点、预演与回放 |
| **接入其他机械臂 / 灵巧手 / 人形机器人** | [机器人接入与接口.md](机器人接入与接口.md) | MJCF `<extension><plugin>` 挂载、坐标系标定、原生碰撞隔离、`FR3TactileEnv` / `G1TactileEnv` RL 环境接口 |
| **导入自定义 `.stl` 物体** | [自定义物体STL接入指南.md](自定义物体STL接入指南.md) | 网格水密质检、触觉原三角 `0/0` + CoACD 碰撞 `4/8` 双轨分离、`examples/fr3_my_stl.py` 与 `stl_conformance.py` |
| **接入 G1 自定义 ONNX 策略与地形** | [G1双脚行走与地形适配.md](G1双脚行走与地形适配.md) | 替换 29-DOF 行走策略、`compact_Z4B_diagfix` 网格选型、斜坡与 `2/5/10 mm` 圆角小台阶夹具复现 |
| **更换硅胶材料、磁膜与 Hall 阵列** | [自定义材料与传感器指南.md](自定义材料与传感器指南.md) | 修改 `calibrated_shared_material.json`、磁膜参数、自定义芯片坐标/体网格及 CPU FP64 独立复核 |
| **核对 `v0.3.1` 全量能力边界与实测口径** | [docs/CAPABILITY_MATRIX_V1.md](docs/CAPABILITY_MATRIX_V1.md) | 逐工况通过/失败/未测/超范围裁决、P50/P99/均值/最慢帧与已知边界 |
| **外部接入与复现说明** | [docs/EXTERNAL_IMPORT_GUIDE.md](docs/EXTERNAL_IMPORT_GUIDE.md) | `tools/reproduce_delivery.sh` 干净目录复现步骤、环境依赖与接口约定 |
| **历史 `v0.3.0` 能力边界矩阵（封存参考）** | [docs/CAPABILITY_MATRIX.md](docs/CAPABILITY_MATRIX.md) | 早期形状/地形回归基线对照 |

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
├── studio/              # 离线 3D 工作台、FR3 可视模型与浏览器测试
├── tests/               # 原生单测、pytest 回归与 Env 契约测试
└── tools/               # 环境激活脚本 (env.sh)、clean-room 复现脚本 (reproduce_delivery.sh) 与几何/验证工具
```

---

## 七、当前已知边界与后续路线（v0.3.2）

- **工作台**支持三轴平移和绕世界 Z 轴旋转。整臂逆运动学预演不验证避障或实际抓取稳定性。GPU 调优基于单卡实测，尚不支持跨卡拆分。详见 [v0.3.2 说明](docs/releases/v0.3.2.md)。
- 下列数据来自 v0.3.1 及此前的专项实验。v0.3.2 没有重新标定材料与磁学参数。

- **数值验收范围（已证实）**：
  - **FR3 抓取**：有效验证域限于投影夹持宽度 `≤ 62 mm`、非铁磁、常规质量的刚体（5 件冻结盲测标称 `3/5`、全扰动 `13/25`：`012_strawberry` `5/5`、`018_plum` `5/5`、`009_gelatin_box` `3/5`；`026_sponge` 6.2 g 超轻件与 `065-b_cups` 薄壁开口件 `0/5`）。
  - **G1 双足行走**：平地 `Plane` 通道 `5,000 × 3` 步逐字节一致（均值 `90.58 ms`，RTX 3060 单环境 `graph_only` 理论上限约 `15.8 step/s`，不承诺单卡 3060 单环境 `≥ 20 step/s`）；`±1°` 斜坡三臂 `6/6` 完成 `1,500` 步；`±3°` 陡坡与 `3 mm` 台阶当前未通过/暂缓；G1 MPS 与显式 `DUAL_PAD=1` 多进程尚未认证。
  - **柔性线缆（实验性）**：`box=7` 全段 `5.8 s`（`11,600` 步）双跑逐字节一致、CPU 复算 `10/10`，但严格绕柱保角与 `15 mm` 净距任务门尚未通过。
- **实物精度声明**：**全部验收属于纯物理仿真与独立 CPU FP64 数学一致性范围，真机实物精度目前标注“未定”**（尚未完成独立硬件台架 V01–V04 全项认证；现有同装配单鞋垫 222 点 R6.2 球压回顾性交叉验证显示法向力相对 L2 约 `4.6%–6.4%`、物理谐波磁模型约 `26.4%`）。详细数据与边界见 [docs/CAPABILITY_MATRIX_V1.md](docs/CAPABILITY_MATRIX_V1.md)。
- **持续演进方向**：
  1. 开展独立硬件台架标定与验证（V01–V04：多压头/切向滑移、空载绝对磁场反演与第二样件、时间同步与重复拆装、真机抓取/分脚测力台步行对照）；
  2. 推进 G1 陡坡（`±3°`）、`Heightfield` 起伏地形与多目标同步接触支持；
  3. 融合 F-bar 表面体积稳定项并优化 CUDA Graph 尾部尖刺，持续提升单卡与多环境并行吞吐。
