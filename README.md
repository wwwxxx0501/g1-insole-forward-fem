# G1 双脚磁性鞋垫 · MuJoCo 正向仿真插件

这个仓库提供可嵌入 G1 控制循环的 C++ 插件。控制器调用 `mj_step`，通过 MuJoCo 传感器接口读取每只脚的六维力与力矩、接触压力，以及 112 颗三轴 Hall 芯片的读数。

## 从 Git 检出并验证

下面的命令从空工作目录开始，在 Linux x86-64、Python 3.12 和 NVIDIA GPU 上编译 **B 路径的 5 mm / 615 维配置**。需要 GitHub 仓库读取权限，主机需能通过 `nvidia-smi` 看到目标卡。其他 GPU 的架构选择、依赖路径和调优参数见[目标 GPU 构建指南](deploy/mujoco_insole/path_b_gpu/README.md)。

```bash
git clone --branch v0.2.2 https://github.com/wwwxxx0501/g1-insole-forward-fem.git
cd g1-insole-forward-fem
sudo apt-get install make g++ libeigen3-dev python3.12-venv libgl1 libglfw3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r deploy/mujoco_insole/path_b_gpu/requirements-linux-x86_64-py312.lock
export CUDA_VISIBLE_DEVICES=0
make assets
make build-b VARIANT=5-615
make check-b VARIANT=5-615
```

`make check-b` 运行 21 个双脚闭环物理步，先与同配置的力、压力及膜位移参考比较，再用独立 CPU 磁积分复算每个 Hall 分量。两项通过时返回 0。结果目录打印在终端，包含运行参数、构建信息、每步诊断和两帧 Hall 数据。依赖已安装的团队可用 `PYTHON=/path/to/python` 指定解释器，用 `ASSETS=/path/to/assets` 指定已有的校验资产目录。

| 接入任务 | 入口 |
|---|---|
| 将插件挂到自己的脚部刚体，核对坐标系、单位、传感器名和反馈方向 | [机器人接入与接口](机器人接入与接口.md) |
| 在原 G1 行走策略中运行 A、B 或 C，选择 B 的支撑配置 | [G1 双脚行走](G1双脚行走.md) |
| 构建原三路径共享库 | 按下文第 3 节安装依赖，执行 `make build-plugin` |
| 核对四种 B 配置的磁学和力学回归记录 | [RTX 3060 验证数据](deploy/mujoco_insole/path_b_gpu/reference/hall-on) |

**集成边界。** 行走记录按实际芯片数量导出，ΔB 与绝对场分字段保存。更换 G1 足部几何需要重新配准，双层膜需要匹配的体网格，随包代理绑定其标定用的 5 mm 配置。默认磁相位与芯片高度是仿真配置，逐通道实物误差仍待验证。[导出字段与旧数据兼容](G1双脚行走.md#自定义-hall-数量与下游数据契约) · [显存与磁学校核](deploy/mujoco_insole/path_b_gpu/README.md#平台与校准边界)

## 三条 MuJoCo 路径

| 原路径 | 谁把支撑力施加给机器人 | Hall 从哪里来 |
|---|---|---|
| A · `observer` | MuJoCo 原生足底接触 | 鞋垫随运动求形变，按配置采样 |
| B · `coupled` | 双脚鞋垫 FEM 每个物理步反馈支撑力与力矩 | 独立的全阶磁膜 FEM 加磁场积分，采样之间保持上次读数 |
| C · `proxy` | 原 60 点代理接触 | 原独立全阶观测支路与磁场积分 |

**B 可选 1.5 mm 全阶、1.5 mm 615 维、5 mm 全阶、5 mm 615 维。** 默认行走示例在 1 ms 物理步长下以 50 Hz 更新 Hall；原插件的通用配置默认 10 Hz。四个新配置均启用磁学。历史性能表中的 **0.166、2.614、6.577、41.471 步/s 均为关闭磁场积分、保留全阶膜形变时测得**。新增配置使用实测时的 0.1601 MPa 硅胶，原插件的名义默认材料见下表。选型、编译及误差记录见[路径 B 四种支撑配置](deploy/mujoco_insole/path_b_gpu/README.md)。从原入口选择配置见[G1 双脚行走](G1双脚行走.md)。

| 项目 | 值 |
|---|---|
| 构建产物 | 在目标机编译的 MuJoCo 共享库 `libinsole.so` |
| 目标平台 | Linux x86-64 |
| MuJoCo | 4.0.1（编译与加载必须同一版本） |
| 磁膜 | 单层 X 向，厚 0.4 mm，**Br = 0.3624 T**，空间周期 **λ = 5.6891 mm** |
| 硅胶 | 厚 7 mm，E = 0.130 MPa（名义值），ν = 0.49 |
| 磁膜参数位置 | `deploy/mujoco_insole/settings.json` → `layers[0]` |
| 默认网格 | 标称边长 1.5 mm（`reference_mesh_1p5.npz`）；`reference_mesh.npz` 为 5 mm 参考网格 |

本插件把可变形磁性鞋垫接入 MuJoCo 动力学循环，在每一步输出足底接触压力、膜面位移与 112 颗三轴 Hall 芯片的磁场读数，并可选地由鞋垫自身承担机器人支撑力。

---

## 1. 系统概述

### 1.1 功能边界

插件计算并输出：

- 膜顶面各节点到指定地面的有符号间隙与法向压力；
- 硅胶与磁膜的准静态三维非线性有限元平衡（节点位移场）；
- 磁膜在该位移场下的偶极子重分布，以及 112 颗芯片处的三轴磁场变化；
- 每只脚的合力与力矩（PCB 坐标系）；
- 可选的足-地支撑力反馈。

插件不包含：粘弹性、动态冲击标定、磁滞与温度漂移、芯片电子学噪声以外的信号链、非平面地形、以及从 Hall 反推接触状态的生产级反演（反演代码在 `src/magnetic_skin/`，属研究代码，未接入插件）。

### 1.2 计算链

```
PCB 相对地面的位姿
        │
        │ ① 几何：膜顶面节点到地面的有符号间隙（mm，负值为压入）
        ▼
硅胶 + 磁膜的三维非线性有限元（log 或 stable Neo-Hookean，F-bar 分组）
        │
        │ ② 力学：准静态平衡，节点位移与接触压力
        ▼
磁膜积分点的新位置与新姿态（m = F·m0，push_forward）
        │
        │ ③ 磁学：有限外轮廓内偶极子叠加，1–8 阶体积分
        ▼
传感器输出：Hall（µT）、压力（MPa）、间隙（mm）、位移（mm）、合力（N / N·m）
```

材料核为 log Neo-Hookean（默认）或 stable Neo-Hookean；六四面体组按参考体积加权求平均 J 后做 F-bar 平均。接触为平面法向惩罚 + 库仑切向锚点模型。数值失败时按载荷增量切分重试，仍失败则保留最近一次收敛解并在诊断通道计数。

### 1.3 两条独立的解算路径

这是集成时最需要理解的结构：

| 路径 | 作用 | 由谁计算 |
|---|---|---|
| **支撑路径** | 决定施加给机器人足部的力与力矩，影响位姿轨迹 | 原生接触、鞋垫 FEM 或代理模型（由运行模式决定） |
| **感知路径** | 决定 Hall、压力、位移、间隙读数 | 三种模式下均为完整非线性 FEM（模式 A 可用投影法） |

**支撑方式与感知结果解耦。** 在模式 B 与 C 中，Hall 始终由一套独立的全自由度 FEM 在 `hall.rate_Hz` 上重算，不使用支撑求解的近似场。实测：同一条 6,000 物理步轨迹分别施加给 B、C 两个模型，双脚 Hall 逐位相等（最大差 0 µT），而支撑反力分量最高相差 642.77 N。

由此得到两条集成约束：

- 比较两种支撑模式的传感器输出，必须将同一组完整的 `qpos, qvel` 与采样时刻依次施加给两个模型（`replay_decoupling.py`）；直接比较两段自由步态没有意义。
- 更换支撑模式不需要重新标定 Hall。

### 1.4 交付内容

本包为源码快照。使用前须在目标机器编译 `libinsole.so`。包内包含默认网格 `reference_mesh_1p5.npz`、5 mm 参考网格 `reference_mesh.npz`、代理曲线 `proxy.json`、PCB 几何 `geometry.json` 与全部 Python 工具；不包含 G1 模型、ONNX 策略与历史验收数据。

---

## 2. 运行模式

### 2.1 模式定义

| | **A 观测** | **B 有限元耦合** | **C 代理耦合（不建议）** |
|---|---|---|---|
| `contact.model` | `fem` | `fem` | `proxy` |
| `contact.feedback` | `false` | `true` | 自动 `true` |
| `contact.fem_solver` | — | `grid_nonlinear`（默认）或 `full` | — |
| 支撑力来源 | 宿主原生足底碰撞 | 鞋垫三维 FEM | 60 点非线性弹簧 + 库仑摩擦 |
| `_wrench` 语义 | **鞋垫预测值，非实际支撑** | 实际施加值 | 实际施加值 |
| Hall 求解 | `mesh.solver`（默认 `full`） | 独立全自由度 FEM | 独立全自由度 FEM |
| 1 ms 步长下每步耗时（中位） | ≈ 0（原生接触） | 205.6–217.3 ms | ≈ 0.17 ms |
| 已验证步长上限 | 宿主决定 | 1 ms | 1 ms |

### 2.2 模式 A：观测

宿主模型保留原有足底碰撞，插件只读取 PCB 相对地面的位姿并独立求解鞋垫响应。

适用：已有控制器、仅需传感器数据；传感器标定；已知载荷回放。

注意：`_wrench` 与 `_pressure` 为鞋垫自身模型的预测结果，不是机器人实际受到的地面反力。需要真实支撑力时，遍历原生接触并用 `mj_contactForce` 读取（见 6.4）。

### 2.3 模式 B：有限元耦合

插件在每个物理步求解足-地平衡，并将反力与反力矩施加到足部和地面刚体。挂载器关闭 `support_geoms` 列出的原生碰撞。

- `grid_nonlinear`：在 20 mm 位移基上投影非线性残差，为发布配置使用的支撑算法。
- `full`：全自由度求解，精度更高、开销显著更大，适合离线算例。

适用：研究鞋垫对行走与平衡的影响；精度优先的离线分析；需要在已知轨迹上复核力与 Hall 的一致性。

### 2.4 模式 C：代理耦合（不建议使用）

当前交付配置不建议启用模式 C。随包代理曲线 `proxy.json` 绑定 5 mm 网格，默认 1.5 mm 网格下 `prepare.py` 会直接拒绝；代理为拟合模型，超出拟合压深后幅值未经验证。如确需使用，须将两处 `mesh` 边长改回 5，或在 1.5 mm 网格上重新拟合，并在目标步长下复核。

---

## 3. 构建

### 3.1 依赖

```bash
sudo apt-get install g++ libeigen3-dev python3-venv libglu1-mesa
```

Python 3.10+，`requirements.txt` 固定 `mujoco==4.0.1`、`numpy`、`gmsh`。

### 3.2 构建步骤

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r deploy/mujoco_insole/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python deploy/mujoco_insole/build.py
```

产物为 `deploy/mujoco_insole/libinsole.so`。

约束：

- `build.py` 拒绝在系统解释器下运行，必须先激活虚拟环境。
- 链接目标为当前环境 `mujoco` 包自带的 `libmujoco.so`，编译与运行不可跨环境。
- Eigen 不在默认路径时使用 `--eigen /path/to/eigen3`。

### 3.3 可选构建项

| 选项 | 用途 |
|---|---|
| `--mkl-prefix <venv>` | 通过 oneMKL 使用直接法求解（离线性价比更高） |
| `--cudss-prefix <prefix>` | 通过 cuDSS 使用 GPU 直接求解 |
| `--condense-sphere` | 离线无摩擦球压算例的外域消元，需配合 `--mkl-prefix` |
| `--sphere-lbfgs` | 在消元搜索方向上附加全空间 L-BFGS 修正 |

---

## 4. 最小验证流程

### 4.1 执行

```bash
# 从仓库根目录执行
P="$PWD/deploy/mujoco_insole"
python "$P/prepare.py" --config "$P/settings.json" --output run/press
python "$P/demo.py" run/press/press.xml --output run/press/hall.npz
```

`prepare.py` 生成自包含场景 `run/press/press.xml`，并将节点、四面体、层参数、芯片布局与积分规则写入 XML。`demo.py` 执行 1,000 个 1 ms 步的竖直往复与轻微翻滚，每 10 步保存一帧。

默认 1.5 mm 网格共 178,098 个自由度，该示例的 1,000 步耗时会明显长于 5 mm 网格。若只需先确认工具链，可把 `settings.json` 中两处 `edge_mm` 改为 5（`prepare.py` 自动选用 `reference_mesh.npz`），跑完再改回 1.5。参考工作站上 5 mm 网格的该示例实测 **7 分 44 秒**（1,000 步，含每步完整 FEM），1.5 mm 未做整段计时。

### 4.2 判据

终端输出：

```
Feet: ['foot_hall']  | peak absolute Hall channel (µT): [ ... ]
```

数据形状为 `(100, 1, 112, 3)`，依次为采样帧、脚、芯片、轴。`settings.json` 中 `hall.rate_Hz = 10`，物理步长 1 ms，因此连续 10 帧读数相同属预期行为。

固定姿态加载判据（上一轮 Linux 记录，5 mm 网格、水平压入 0.030 mm）：最大绝对 ΔB = 15.32917 µT，求解失败 0。该量级与新磁膜一致：磁膜位于 z = 7.0–7.4 mm，芯片敏感点 z = 0.5 mm，间距约 6.5 mm，λ ≈ 5.7 mm 时场按 `exp(-2πd/λ)` 衰减。**当前默认网格为 1.5 mm，该工况尚未复跑。**

---

## 5. 宿主模型集成

### 5.1 前置条件

- 宿主 MJCF 直接包含足部 body（不能仅通过 include 间接引用）。
- 存在可用的平面 geom 作为地面；其局部 +Z 为法向。
- 输出文件写在原模型同目录，模型引用的网格与 include 才能按相对路径解析。

### 5.2 挂载

```bash
python "$P/prepare.py" --config my_settings.json --output run/mine
python "$P/mount.py" robot/robot.xml run/mine robot/robot_insole.xml \
  --mounts my_mounts.json --ground floor
```

挂载项（每只脚一项）：

```json
[
  {
    "name": "right_insole",
    "body": "right_foot",
    "existing_site": "right_pcb_mount",
    "support_geoms": ["right_sole_collision"],
    "outputs": ["hall", "pressure", "gap", "displacement", "wrench", "femwrench", "diagnostics", "halldiagnostics", "solverinfo"]
  }
]
```

PCB 安装位姿支持三种描述：

| 输入 | 字段 | 说明 |
|---|---|---|
| 已标定 site | `existing_site` | 优先使用 |
| 基准点 | `landmarks`：`pcb_mm`、`foot_m`、`tolerance_mm` | 至少三组非共线同序点，程序拟合刚体变换并报告最大残差；膜侧方向由点序确定 |
| 直接位姿 | `pos_m` + `quat_wxyz` | 板到足部 body |

### 5.3 `support_geoms` 语义

模式 B/C 下，挂载器关闭此处列出的原生足底碰撞，并移除与目标平面的显式碰撞对。**必须列全实际承重的 geom 名或 class**：

- 漏列：地面同时通过原生碰撞与鞋垫托脚，支撑力偏大。
- 多列：误关非足底碰撞。
- 宿主已自行关闭原生碰撞时，声明 `"native_sole_contacts_disabled": true`。

### 5.4 状态与重置

双脚的摩擦锚点、膜层状态与 Hall 扫描保持值存放在插件的 MuJoCo state 中，支持 `mj_resetData`、状态复制与带插件状态的快照恢复。切换接触模型后须重新执行 `prepare.py` 与 `mount.py`，使数据集状态布局与新模式一致。

### 5.5 质量与惯量

包内场景将显示外壳质量设为零。PCB 与鞋垫增加的质量、惯量应按实物更新足部惯性参数。

---

## 6. 运行时接口

### 6.1 加载顺序

```python
from pathlib import Path
import mujoco as mj
import numpy as np

mj.mj_loadPluginLibrary(str(Path("deploy/mujoco_insole/libinsole.so").resolve()))
m = mj.MjModel.from_xml_path("robot/robot_insole.xml")
d = mj.MjData(m)
mj.mj_forward(m, d)

# 控制循环
mj.mj_step(m, d)

prefix = "right_insole"
hall     = d.sensor(prefix + "_hall").data.copy().reshape(-1, 3)   # (112, 3) µT
pressure = d.sensor(prefix + "_pressure").data.copy()              # (S,) MPa，默认 S = 11085
wrench   = d.sensor(prefix + "_wrench").data.copy()                # (6,) PCB 系
diag     = d.sensor(prefix + "_diagnostics").data.copy()           # (6,)
```

`mj_loadPluginLibrary` 必须先于 `MjModel` 构造。传感器数组为活视图，跨步保存须 `.copy()`。

### 6.2 传感器契约

名称 = 实例名 + 后缀。1.5 mm 默认网格下 `H = 112`、`S = 11085`、`N = 78126`（5 mm 网格为 112 / 789 / 8994）；实际值见生成目录 `metadata.json` 的 `sizes`，顺序为 `[N, S, H]`。**`S` 随网格变化，集成代码不得写死。**

| 后缀 | 维度 | 坐标系 / 单位 | 内容 |
|---|---:|---|---|
| `_hall` | 3H | 芯片自身轴，µT | reshape 为 `(H,3)`；通道顺序见 `channel_ids.json`；默认 `delta`，相对无载自场 |
| `_gap` | S | 平面法向，mm | 变形后膜顶面到地面的有符号间隙，负值为压入 |
| `_pressure` | S | 平面法向，MPa | 节点法向压力，压缩为正；与 `top_node_ids`、`area_mm2` 同序 |
| `_displacement` | 3N | PCB 系，mm | `nodes_mm + displacement` 为变形后坐标 |
| `_wrench` | 6 | PCB 系，N / N·m | Fx,Fy,Fz + Mx,My,Mz，力矩参考 PCB 原点 |
| `_femwrench` | 6 | PCB 系，N / N·m | Hall 力学支路的合力与力矩 |
| `_diagnostics` | 6 | — | 最大平衡残差 N、迭代数、最小体积比 J、受压节点数、累计失败帧数、最大穿透 mm |
| `_halldiagnostics` | 6 | — | 同上，来自 Hall 力学支路 |
| `_solverinfo` | 2 | — | 自由度数；线性解法编号（0 投影 / 1 全阶直接 / 2 全阶迭代） |

合力校验：`pressure @ area_mm2` 给出法向合力；`_wrench` 给出 PCB 系三轴力与力矩。

### 6.3 诊断与失败处理

每个物理步应读取 `_diagnostics[4]`（累计未收敛帧数）。计数增长表示该步力学未收敛，插件沿用最近一次收敛解；高频出现时依次检查：`contact.residual_N`、`max_iterations`、物理步长、`contact.fem_solver`。`_diagnostics[2]`（最小 J）低于 0.05 时需评估体积锁死风险。设置 `INSOLE_TRACE_FAILURES=1` 可输出切分触发原因。

### 6.4 原生接触力读取（模式 A）

```python
floor_id = m.geom("floor").id
total = np.zeros(3)
w = np.zeros(6)
for i in range(d.ncon):
    c = d.contact[i]
    if floor_id not in (c.geom[0], c.geom[1]):
        continue
    mj.mj_contactForce(m, d, i, w)                 # 作用在 geom2 上
    world = c.frame.reshape(3, 3).T @ w[:3]
    total += world if c.geom[1] != floor_id else -world
```

### 6.5 外部牵引输入

在挂载项设置 `traction_userdata_offset`（非负整数，双脚分配不同区间），并关闭 `feedback`：

```python
d.userdata[off:off + 3 * S] = traction_MPa.reshape(-1)   # (S, 3)，PCB 系；S 取 metadata.json
```

此时该脚以给定面牵引为边界条件，`_pressure` 为牵引沿 PCB 负 Z 的分量。适用于已知载荷分布、只需传感器响应的回放。

### 6.6 C/C++ 访问

传感器 ID 查 `m->sensor_adr[id]` 与 `m->sensor_dim[id]`，数据从 `d->sensordata` 读取，与 Python 接口逐位一致。

---

## 7. 配置参考

### 7.1 几何与材料

| 键 | 默认 | 说明 |
|---|---|---|
| `silicone_mm` | 7 | PCB 顶面到硅胶顶面高度，允许 3–7 |
| `silicone_E_MPa` | 0.130 | 硅胶弹性模量；名义值，实物应另行拟合 |
| `poisson` | 0.49 | 共用泊松比 |
| `constitutive` | `log_neo_hookean` | 可选 `stable_neo_hookean` |

### 7.2 磁膜

| 键 | 当前值 | 说明 |
|---|---|---|
| `axis` | `x` | 磁化条纹变化轴，仅 x/y |
| `thickness_mm` | 0.4 | 膜厚 |
| `period_mm` | **5.6891** | 空间周期 λ |
| `Br_T` | **0.3624** | 剩磁 |
| `phase_deg` | 0 | 相位 |
| `E_MPa` | 0.330 | 磁膜模量 |

支持 1 或 2 层；数组顺序为从 PCB 向接触面。`phase_origin_xy_mm` 为各层共用相位原点。`magnetic_order` 为磁源积分阶数（1 为质心，2–8 为 Duffy–Gauss 体积分）。

### 7.3 网格与求解

| 键 | 默认 | 说明 |
|---|---|---|
| `mesh.silicone_edge_mm` / `film_edge_mm` | 1.5 / 1.5 | Gmsh 目标边长，0.5–5；与包内归档网格匹配时直接读取，否则重新制网 |
| `mesh.discretization` | `generating_tets` | 或 `archive_mean_J` |
| `mesh.solver` | `full` | 观测路径求解器；可选 `grid_nonlinear`、`grid_linear` |
| `mesh.linear_solver` | `auto` | 自由度 < 75,000 走直接法 |
| `mesh.basis_spacing_mm` | 20 | 投影基间距 |

### 7.4 接触与阻尼

| 键 | 默认 | 说明 |
|---|---|---|
| `contact.model` | `fem` | `proxy` 不建议使用，见 2.4 |
| `contact.feedback` | `false` | 模式 B/C 的核心开关 |
| `contact.fem_solver` | `grid_nonlinear` | 支撑求解器；可选 `full` |
| `contact.fem_timestep_s` | 0.001 | 宿主未指定步长时使用 |
| `contact.normal_N_mm3` / `tangent_N_mm3` | 10 / 2 | 惩罚刚度 |
| `contact.mu` | 0.3 | 库仑系数 |
| `contact.damping_ratio` | 0.1 | 阻尼比 ζ（先验值） |
| `contact.effective_normal_N_mm3` | 0.143598 | 阻尼用等效刚度，随网格/模量改变须重算 |
| `contact.damping_N_s_mm3` | `null` | 直接指定阻尼系数，覆盖上式 |
| `contact.residual_N` / `max_iterations` | 1e-5 / 90 | 平衡容差与迭代上限 |

### 7.5 Hall 电子学

| 键 | 默认 | 说明 |
|---|---|---|
| `hall.layout` | `pcb` | 或相对配置文件的 JSON 路径 |
| `hall.sensitive_z_mm` | 0.5 | 敏感点高度 |
| `hall.rate_Hz` | 10 | 整帧采样率；G1 行走演示使用 50 |
| `hall.sequential` | `false` | 帧内顺序扫描 |
| `hall.noise_std_uT` / `seed` | 0 / 123 | 噪声与复现种子 |
| `hall.output` | `delta` | 或 `absolute`（叠加背景场与偏置） |
| `hall.gain_xyz` / `bias_uT` / `resolution_uT` / `saturation_uT` | 1 / 0 / 0 / 0 | 逐轴增益、偏置、量化、饱和；0 表示不启用 |

### 7.6 参数变更后的重生成规则

| 变更 | 处理 |
|---|---|
| 磁膜 Br、λ、相位 | 重新 `prepare.py`；Hall 幅值近似正比于 Br |
| 硅胶厚度、层数、网格边长 | 重新 `prepare.py`（可能触发 Gmsh）；重新 `mount.py` |
| 切回 5 mm 网格 | 将两处 `edge_mm` 改为 5，`prepare.py` 自动选用 `reference_mesh.npz` |
| 模量、接触刚度 | 代理需重新拟合；阻尼用等效刚度需重算 |
| 仅 `hall` 电子学参数 | 重新 `prepare.py` 即可 |
| 支撑模式切换 | `prepare.py` + `mount.py`（状态布局不同） |

**磁膜版本兼容性。** 本版 Br = 0.3624 T，为旧版 0.003556 T 的约 102 倍；λ 由 6 mm 改为 5.6891 mm。旧版任何 µT 数值、包内历史演示视频与 `G1双脚行走.md` 的幅值均不可直接比较，只能用于趋势与波形参考。

---

## 8. 性能与数值特性

### 8.1 计算开销

测试平台 ThinkStation，MuJoCo 4.0.1，**5 mm 网格**（31,204 四面体，14,448 自由度），20 mm 位移基，名义 E = 0.130 MPa，自由基座 6 s 行走。1.5 mm 网格（178,098 自由度）的计算开销未测，按自由度规模预计显著高于下表。

| 配置 | 步长 | 每步中位耗时 | 备注 |
|---|---:|---:|---|
| B（`grid_nonlinear`） | 1 ms | 205.6–217.3 ms | ζ ∈ {0.1…0.9} 均在区间内 |
| B | 0.5 ms | 226.1–241.7 ms | 全行最小 J = 0.0889 |
| B | 0.25 ms | 184.1–187.5 ms | 全行最小 J = 0.08281 |
| C（仅代理动力学） | 1 ms | ≈ 0.17 ms | 6 s 仿真用时 1.04 s |

集成版双脚动力学 + 50 Hz Hall 零回退，支撑全步最小 J = 0.11453。

### 8.2 稳定域

已验证 1 ms 步长、ζ ∈ {0.1, 0.3, 0.5, 0.7, 0.9} 各 6 s 自由行走零回退。1 ms 是已测最大步长，扫描区间内未发现失稳分界；**超过 1 ms 须降低步长或改用观测模式，并在目标工况下复核**。模式 C 不在推荐范围。

### 8.3 确定性

同种子、同实例名可复现 Hall 噪声；不同脚序列独立。代理与 FEM 的同一轨迹回放逐位一致。历史发布使用单线程 MKL 与 `MKL_CBWR=COMPATIBLE` 获得位级一致；跨机器比较前应固定线程数与 BLAS。

### 8.4 精度记录

| 项目 | 结果 |
|---|---|
| C++ 与 Python 材料核 | PK1 逐分量一致；随机方向切线差分通过 |
| 代理拟合 | 169 工况力/力矩/区域峰值过门槛；台架 11 点 × 32 档留一位置 Fz RMSE 0.995 N（log）、1.029 N（stable） |
| B 与 C 的 Hall | 同轨迹 6,000 步最大差 0 µT |
| B 与 C 的支撑力 | 同轨迹最大分量差 642.77 N |
| 原生接触与代理自由行走 | 双脚总平均反力差 2.53%；逐帧 RMSE 180.50 / 189.88 N（旧版未相位对齐记录） |
| 固定姿态 Hall | 0.030 mm 压入，最大 ΔB 15.32917 µT，失败 0 |

---

## 9. 验证状态与使用边界

### 9.1 已验证

- 材料律一致性（C++ / Python）与切线差分；
- 1 ms 步长下三种 ζ 区间的 6 s 行走稳定性；
- 支撑与感知解耦（同轨迹 Hall 0 µT 差）；
- 代理在 169 个拟合工况上的合力、力矩与区域峰值；
- 5 mm 网格固定姿态的 Hall 幅值与零失败。

### 9.2 未验证

- **动态冲击与粘弹性**：当前为准静态力学，真实落地的高频冲击未标定；ζ = 0.1 为先验值。
- **样件逐通道精度**：Br、λ、芯片高度为设计值。实物应按低于 3 mm 的压入记录拟合 Br、周期、高度与相位（`hall_absolute.py`），再做 3 mm 独立检查。
- **网格收敛**：2→1.5 mm 的 45 个载荷仅 7 个通过全部磁误差门槛，尚未进入渐近区；1.5 mm 不是冻结级。**当前默认网格即为该 1.5 mm 级**，5 mm 是已实测的发布基准。
- **1.5 mm 默认配置未复跑**：`prepare.py` 已用 1.5 mm 归档网格生成场景（78,126 节点 / 385,097 四面体 / 11,085 顶面节点），但未运行动力学与 Hall；阻尼先验 0.143598 N/mm³ 由 5 mm 网格算得，切换网格后应重算。
- **代理外推**：超出最高拟合压深后沿用末段斜率，幅值未验证。
- **非平面地形**：接触范围为单个平面 geom。
- **反演模块**：`src/magnetic_skin/` 下的接触反演与牵引解码未接入生产路径。

### 9.3 使用边界

仿真输出可用于：算法开发、控制策略训练、传感器布局与量程设计、力/磁耦合趋势分析。

仿真输出不可直接用于：替代样件标定、作为安全关键阈值、在没有实测的情况下宣称绝对力或绝对磁场精度。

---

## 10. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 加载 XML 报插件未注册 | 未先加载动态库 | 先 `mj_loadPluginLibrary`，再构造 `MjModel` |
| 找不到 Eigen / 动态库 | 头文件路径或环境不一致 | `--eigen` 指定；`ldd libinsole.so` 检查依赖 |
| 找不到传感器 | `outputs`、实例名或 XML 不符 | 单脚演示为 `foot_hall_hall`，G1 右脚为 `right_insole_hall` |
| 支撑力偏大 | `support_geoms` 漏列 | 补全承重 geom 或设置 `native_sole_contacts_disabled` |
| 连续帧读数相同 | 采样率低于物理步频 | 对照 `hall.rate_Hz` 与保存间隔 |
| 每步数百毫秒 | 处于模式 B | 改用模式 A，或降低 `fem_solver` 精度 |
| 诊断 4 持续增长 | 力学未收敛 | 检查 `residual_N`、`max_iterations`、步长 |
| 定位某点的力/位移 | — | `top_node_ids` 对应压力行；`nodes_mm + displacement` 给变形后坐标 |

---

## 11. 文件清单

```
g1-insole-forward-fem/
├── README.md                        本文件
├── 机器人接入与接口.md               挂载、传感器与排错的操作版
├── G1双脚行走.md                     G1 1.5 s 步态示例
├── deploy/mujoco_insole/
│   ├── insole.cc                    插件主体（C++）
│   ├── constitutive.h               材料核
│   ├── static_condensation.h        静态消元
│   ├── build.py                     构建
│   ├── prepare.py                   场景生成
│   ├── mount.py                     宿主挂载
│   ├── demo.py                      最小验证
│   ├── settings.json                默认参数
│   ├── reference_mesh_1p5.npz       1.5 mm 默认网格（78,126 节点）
│   ├── reference_mesh.npz           5 mm 参考网格（14,448 自由度）
│   ├── proxy.json                   60 点代理曲线（签名绑定网格与力学参数）
│   ├── geometry.json                PCB 器件与轮廓
│   ├── verify.py                    验收入口
│   └── README.md                    完整源码说明与历史验证记录
├── experiments/g1_walking_hall_20261129/
│   └── walk.py                      G1 行走驱动
└── src/magnetic_skin/               Python 参考实现与研究代码
```

历史验证的原始报告、稳定性扫描与精度链记录未包含在本源码快照内；相关原始出处见 `deploy/mujoco_insole/README.md`。
