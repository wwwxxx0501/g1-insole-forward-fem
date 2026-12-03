# G1 鞋垫 MuJoCo 插件

`magnetic_skin.insole` 是原生 C++ 引擎插件。每只脚通过安装在 PCB 上的 MuJoCo site 独立运行。地面平面和 PCB 可以平移和转动。插件在变形的膜顶网格上计算法向间隙，求三维准静态有限元平衡，再积分磁膜的磁场，输出按芯片自身坐标轴排列的 Hall 读数。

> 本包磁膜：单层 X 向，厚 0.4 mm，**Br = 0.3624 T**，空间周期 **λ = 5.6891 mm**，参数在 `settings.json` 的 `layers[0]`。旧版 3.556 mT / 6 mm 的 Hall 数值不可直接比较；修改后须重新执行 `prepare.py`。
>
> 本包默认网格为 **1.5 mm**（`reference_mesh_1p5.npz`，78,126 节点 / 385,097 四面体 / 178,098 自由度），5 mm 参考网格保留为 `reference_mesh.npz`。`prepare.py` 按 `settings.json` 的边长自动选用归档网格。下文第 5 节的验收与性能数字均来自 5 mm 网格；1.5 mm 未复跑，且 `proxy.json` 绑定 5 mm 网格。

## 从交付包运行

在 Linux x86-64 解压 ZIP，进入包含本说明的目录。包内有 ThinkStation 编译的 `libinsole.so`、预生成的单脚与 G1 双脚场景、G1 的模型资源、源码与验收数据。二进制对应 MuJoCo 4.0.1。Python 3.12 推荐用虚拟环境运行。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py g1/insole.xml --output g1_hall.npz
python demo.py example/press.xml --output press_hall.npz
```

在有图形桌面的机器上加 `--viewer` 可以看回放。演示在每一步设定浮动基座的高度和俯仰，观察接触和读数变化。它输出的 `hall_uT` 依次为记录时刻、脚、芯片、轴，记录时间在 `time_s`。源码目录单独使用时，先用 `python build.py` 编译，再按下文生成场景。编译依赖 C++17、OpenMP 和 Eigen 3 头文件，可用 `--eigen /path/to/eigen3` 指定头文件目录。编译和加载应使用同一 MuJoCo 版本。

控制器或自己的仿真程序可以直接读取原生传感器。

```python
from pathlib import Path
import mujoco

mujoco.mj_loadPluginLibrary(str(Path("libinsole.so").resolve()))
model = mujoco.MjModel.from_xml_path(str(Path("g1/insole.xml").resolve()))
data = mujoco.MjData(model)
mujoco.mj_step(model, data)
left_uT = data.sensor("left_insole_hall").data.reshape(-1, 3).copy()
right_uT = data.sensor("right_insole_hall").data.reshape(-1, 3).copy()
```

## 改配置并重新生成

编辑一份 `settings.json`，再生成自包含的 MJCF 数据。默认配置使用整鞋、单层 X 磁膜、非线性 FEM。交付包的 `example/settings.json` 是 10 Hz 的快速演示配置。

```bash
python prepare.py --config settings.json --output my_shoe
python demo.py my_shoe/press.xml --output trial.npz
python mount.py g1/g1.xml my_shoe g1/my_shoe.xml --add-ground --initial-lift-m 0.03
```

`my_shoe/insole_data.xml` 内嵌节点、材料、传感器和积分规则。移动场景时保留 XML include 的相对位置。默认网格直接读取原包的 `reference_mesh.npz`。修改硅胶或磁膜厚度、层数、网格尺寸时，生成器调用随包的 Gmsh 制网代码，保留整鞋轮廓、403 个器件凹槽、固定面和共节点层间界面。已有相同参数的归档网格可以通过 `--mesh some_mesh.npz` 重用。加密整鞋会显著提高内存需求。

| 配置项 | 作用 |
|---|---|
| `silicone_mm`、`silicone_E_MPa`、`poisson` | PCB 顶面到硅胶顶面的名义高度 3–7 mm，硅胶弹性模量和材料共用泊松比 |
| `layers` | 从 PCB 向接触面排列的 1 或 2 层。每层有 `axis`（x/y）、`thickness_mm`、`period_mm`、`Br_T`、`phase_deg`、`E_MPa`。交换数组顺序即交换上下膜 |
| `phase_origin_xy_mm` | 各层共用的 PCB 平面相位原点。每层相位沿自身条纹变化轴计算 |
| `mesh.silicone_edge_mm`、`film_edge_mm` | 两种材料独立的 Gmsh 目标边长，各为 0.5–5 mm |
| `mesh.discretization` | `generating_tets` 使用制网母四面体。默认鞋垫有 31,204 个。 `archive_mean_J` 使用归档细分四面体及每六个子单元的平均体积比，默认鞋垫有 748,896 个 |
| `mesh.linear_solver` | 完整 FEM 的线性方程解法。缺省 `auto` 在自由度数小于 75,000 时走直接法，其余走迭代法。指定 `direct` 或 `iterative` 可固定跨网格比较的解法。 |
| `mesh.solver` | `full` 在选定网格的全部自由节点上求非线性平衡。`grid_nonlinear` 投影非线性残差，`grid_linear` 投影参考态弹性刚度，适合小变形和速度对比。后两者以 `basis_spacing_mm` 设置平面位移插值间距，高度方向在硅胶中部和材料界面设节点，贴附器件和 PCB 的节点保持固定 |
| `contact` | `normal_N_mm3`、`tangent_N_mm3`、`mu` 分别控制平面惩罚刚度、切向弹性和库仑系数。`residual_N` 和 `max_iterations` 控制平衡容差和迭代次数 |
| `contact.model` | `fem`（默认）使用 FEM。选 `proxy` 后，60 个固定在 PCB 上的接触点每个动力学步产生支撑力和力矩，自动关闭已列出的宿主足底碰撞。|
| `contact.fem_solver`、`contact.fem_timestep_s` | 双向 FEM 动力学求解器和宿主未指定步长时使用的步长。随包配置为 `grid_nonlinear` 与 0.001 s。设置 `full` 可在全部自由度上求支撑力。显式指定的宿主 timestep 仍由宿主控制。|
| `contact.proxy_file` | 可选，生成配置文件所在目录下的拟合 JSON 路径。缺省读取插件目录的 `proxy.json`。取 `null` 时使用随包曲线。生成时核对材料、层厚、网格、惩罚刚度与网格文件摘要。|
| `contact.feedback`、`mechanics_Hz` | feedback 为 true 时，每个物理步求平衡并向足部和地面刚体施加互反的力和矩，mechanics_Hz 取 0。传感器观测模式可用正频率更新力学，两次更新间保持最近的完整力学场，取 0 则每步更新 |
| `magnetic_order` | 独立于力学网格的磁源积分阶数 1–8。1 为四面体质心，2–8 为 Duffy–Gauss 体积分。短磁化周期需要检查积分收敛 |
| `hall` | 布局、敏感点高度、整帧频率、顺序采样、噪声、随机种子、输出类型、世界坐标背景磁场、逐轴增益/偏置、量化步长与饱和范围 |

磁化采用每层独立的正弦面内分量与余弦法向分量，定义在未变形 PCB 坐标中。每个积分点随膜移动，磁矩按变形梯度更新，112 颗芯片处的磁场由有限外轮廓内全部磁源叠加。名义磁化强度和敏感点高度供设计仿真使用，实物预测应换成对应样件的标定值。

例如，要模拟 **下层 Y、上层 X**，把配置中的 `layers` 替换为

```json
[
  {"axis":"y","thickness_mm":0.30,"period_mm":6,"Br_T":0.003556,"phase_deg":37,"E_MPa":0.330},
  {"axis":"x","thickness_mm":0.45,"period_mm":8,"Br_T":0.006,"phase_deg":-42,"E_MPa":0.330}
]
```

`hall.layout="pcb"` 从归档 PCB 读取 H1–H112 的中心和封装角，默认芯片敏感轴按封装角放置。自定义阵列时，把 `layout` 改为相对于配置文件的 JSON 路径。数组顺序就是输出和扫描顺序。四元数 wxyz 表示芯片坐标到 PCB 坐标的旋转，每颗芯片可以覆盖本机的增益、偏置和噪声。

```json
[
  {"id":"H1","xyz_mm":[39.04,-21.20,0.48],"quat_wxyz":[1,0,0,0],"noise_std_uT":[0.2,0.2,0.3]},
  {"id":"H2","xyz_mm":[49.04,-21.20,0.52],"quat_wxyz":[1,0,0,0],"gain_xyz":[1.01,1,0.99]}
]
```

`output="delta"` 给出相对本鞋无载磁膜自场的变化。`output="absolute"` 叠加投影到芯片轴的 `background_world_uT` 和通道偏置。噪声标准差单位 µT。相同种子和实例名可以复现噪声，不同脚具有独立序列。`sequential=true` 在一帧内按芯片顺序等间隔采样，芯片首次采样前输出为零。每步只能产生该时刻可观察到的新样本，需按所需扫描时间分辨率选物理步长。

## G1 与其他足部模型

`g1_mounts.json` 使用制作 PCB 时的左右踝滚转连杆 STL 作为基准。脚底投影对应中央硅胶区。PCB 的 X 轴沿参考足部横向，Y 轴朝鞋尖，Z 轴从芯片指向地面。平面位置基于轮廓对齐；高度采用足底 STL 最低点下面放置 1.6 mm PCB 的名义装配。实物垫片、安装胶及安装高度可在 mounts 中修正。

挂载程序核对标准 STL 的 SHA-256 和尺度，并将视觉网格的局部刚体变换纳入安装位姿。第三方脚型可在 `--mounts` 中给出不同 `body` 并提供以下一种安装描述：

- `existing_site` 指向目标足部上已经标定的 PCB site。
- `landmarks` 含同序的 `pcb_mm` 与 `foot_m` 三维基准点数组（至少三个非共线点），以及可接受的 `tolerance_mm`。程序在固定尺度下拟合平移、旋转并报告最大残差。PCB 的膜侧方向由有序的基准点确定。
- `pos_m` 和 `quat_wxyz` 直接给定板到足部 body 的安装位姿。自定义配置仅在有对应参考文件时使用 `reference_mesh`。

程序把结果写入宿主 XML 旁的新文件，以保留宿主资源路径；请传入实际包含足部 body 的 MJCF。已有地面时用 `--ground 对应名称`，需要补充世界平面时用 `--add-ground`。地面采用平面 geom 的局部 +Z 法向，两侧数据在 PCB 与平面系间转换。`--initial-lift-m` 同时作用于浮动基座初始高度和已有关键帧，便于加装鞋底后从悬空状态启动。

单向观测保留宿主足底支撑。G1 配置会按板厚及鞋垫厚度把四个支撑球移至新鞋底高度。若启用双向耦合，挂载器关闭所选足底原生碰撞并移除与目标平面的对应显式碰撞对；第三方模型应列全相关支撑 geom 名或类。该模式的接触范围为指定平面，其他复杂地形需要独立适配。显示外壳随脚刚性移动，实际变形场从 displacement 输出读取。外壳质量设为零；若要模拟 PCB 和鞋垫增加的质量及惯量，应按实物更新足部惯性参数。

## 原生输出

| 传感器后缀 | 数组顺序、单位及方向 |
|---|---|
| `_hall` | `N × 3`，芯片轴，µT。芯片 ID 在生成的 `channel_ids.json` |
| `_gap` | 膜顶网格当前变形位置到平面的有符号间隙，mm，负值为穿入 |
| `_pressure` | 每个膜顶节点的法向压力，N/mm²（MPa），压缩为正。节点分担相邻三角形参考面积的三分之一 |
| `_wrench` | 地面对鞋垫的三轴力 N、相对 PCB 原点的三轴矩 N·m，分量在 PCB 系中 |
| `_femwrench` | 采样时刻的 Hall 力学解合力和力矩，单位及参考系同 `_wrench`，可在 mounts 的 outputs 中添加。双向耦合时该输出来自独立的完整 FEM。|
| `_solverinfo` | 当前动力学 FEM 的自由度数和实际线性解法编号。0 表示投影空间，1 表示完整直接法，2 表示完整迭代法。 |
| `_halldiagnostics` | Hall 路径对应的六项诊断，与下行列序一致。|
| `_diagnostics` | 最大平衡残差 N、非线性迭代数、最小体积比 J、正压力采样点数、累计未收敛帧数、最大穿透 mm。投影模式报告投影方程残差 |
| `_displacement` | 全部节点的 `ux,uy,uz`，PCB 系，mm。默认 G1 配置节省输出带宽，按需在 mounts 的 `outputs` 中加 `displacement` |

`coordinates.npz` 附有未变形节点、顶面三角形、顶面节点索引及其分担面积。用 `pressure @ area_mm2` 可核对法向合力。双脚的摩擦锚点、膜层状态和扫描保持值各自独立，保存在 MuJoCo 插件状态中，支持 reset、复制与带插件状态的快照恢复。库仑切向模型在接触建立时建立参考点，滑移后更新，脱离后清除。

**外部载荷输入**适用于已知分布牵引的回放。在一只脚的 mounts 项中指定 `traction_userdata_offset`（非负整数，双脚分配不同区间），并关闭 feedback。每步在 `data.userdata[offset:offset+3*Ntop]` 填入每个膜顶节点的三轴面牵引，单位 MPa，分量在 PCB 系中。该脚以这些牵引作为边界条件。此时 pressure 为牵引沿 PCB 负 Z 的分量，gap 继续给出几何间隙。积分点编号与 `top_node_ids` 一致。

## 验收与适用范围

```bash
OPENBLAS_NUM_THREADS=1 python verify.py --work verify_out --g1 g1/g1.xml --archive
```

覆盖 G1 双脚随动和独立踝运动、法向力积分、侧向摩擦、双向力反馈、脚跟/前掌倾斜、给定牵引回放、单/双层磁场、独立 NumPy 磁积分、非默认芯片轴、噪声、逐颗扫描及状态恢复。完整归档网格另做倾斜浅压验算。报告中的双脚计时使用 1 ms 物理步、10 Hz 力学和 Hall，输入为受控的小幅基座起伏和俯仰，另有独立的自由基座短时双向反馈测试。计时不含加载、制网及画图。报告同时给出实际用时、采样步的延迟、两个求解模式的逐通道误差。设备、装配、运动轨迹和精度配置都会影响性能。

插件与用户提供的球压包共用几何、网格和固定边界。本轮材料表达与仓库 Python 实现同步。本插件对平面采用法向惩罚接触，球压包采用球面 IPC 障碍势。两种工况的力和位移应分别验证。当前力学为准静态，动态冲击、粘弹性、真实步态预测和样件逐通道精度仍需对应实测验证。数值失败会触发增量切分，最终失败可在逐脚诊断中识别。

## 材料律、接触阻尼和诊断

| 设置 | 含义 |
|---|---|
| `constitutive` | `log_neo_hookean`（默认）和 `stable_neo_hookean` 对应 Python 的同名材料律，同时用于硅胶与磁膜。|
| `contact.damping_ratio` | 双向 FEM 的阻尼比 ζ。默认 0.1，取自 6 s 自由步态扫描。0 可关闭阻尼；代理使用同一 ζ 计算各段阻尼。|
| `contact.effective_normal_N_mm3` | 计算阻尼使用的单位面积鞋垫等效刚度。默认 0.143598 来自当前网格在 0.001 mm 均匀压深处的完整 FEM 刚度。改变模量、网格或层厚后应重新计算。|
| `contact.damping_N_s_mm3` | 可选的直接阻尼系数，单位 N·s/mm³。缺省或 `null` 时使用 `2 ζ effective_normal_N_mm3 / 2236`。单向观测保留原有的静态接触边界。|

C++ 与 Python 使用同一套 PK1 公式和 F-bar 分组规则。六单元组先求参考体积加权的平均 J，然后将每个单元的 F 映射到该体积比，并对整组能量求导。两条律在参考构型具有相同的 Lamé 常数。参考刚度的局部偏应变项和组内平均体积项均参与投影。修改任一实现时须同步核对另一侧，并重跑以下验证。从仓库根目录在虚拟环境内运行，Eigen 目录可通过 `--eigen` 指定。

```bash
python deploy/mujoco_insole/verify_constitutive.py \
  --reference src/magnetic_skin/constitutive.py --report constitutive.json
```

在解压包根目录，Python 参考文件为 `reference_python/magnetic_skin/constitutive.py`。也可单独构建 C++ 驱动运行随机方向有限差分。

```bash
c++ -std=c++17 -O2 -I/usr/include/eigen3 test_constitutive.cc -o test_constitutive
./test_constitutive --tangent
python verify_constitutive.py --reference reference_python/magnetic_skin/constitutive.py --report constitutive.json
```

该测试编译调用插件材料核的 C++ 驱动，逐分量对照 Python 两条材料律。另在非等体积的六四面体组上施加随机节点位移，用中心差分检验参考刚度对方向向量的作用。报告包含同一 F 下 stable 与 log 的应力差。误差基准使用完整非线性 FEM；`grid_linear` 只用于速度对比。

单四面体的 log 能量含 `−μ log J + λ (log J)²/2`，当 J 从正侧趋于零时发散。六单元 F-bar 材料核取组平均 J，组内单个四面体仍须独立检查。两种律的每个试步都逐单元验 J，只提交正体积且满足残差门槛的状态。

速度取地面法线的外向分量，采用最近收敛的节点偏移和刚体当前速度，单位 mm/s。每个物理步首次求值时冻结速度，重复的 passive、sensor 及 Newton 求值共用该值。MuJoCo advance 后更新。闭合侧为 `max(0, -kn·gap - cn·vn)`，张开侧为零。在零间隙处闭合速度引起压力跳跃，增广乘子解出平衡所需的接触压力。步内数值切分只更新试算量；输出接受完整载荷的收敛解。切分下限 0.001，仍失败时保留最近收敛的形变和反力。

`_diagnostics` 追加索引 4 和 5。索引 4 为该脚累计失败的力学帧数，索引 5 为当前位姿下已输出形变的最大穿透（mm）。失败时前四项描述保持的收敛结果，计数增量用于识别该帧。两脚分别计数。设置 `INSOLE_TRACE_FAILURES=1` 可检查触发切分的原因。

### 先验参数

ζ 和 2236 rad/s 为阻尼先验。等效刚度由静态 FEM 计算。二者均缺乏动态落地试验标定。配置中的 E 是本轮算例输入，旧本构的拟合结果需用新律重验。台架标定与两种材料律的优劣比较须使用同一压头和逐点加载记录。

### 行走稳定性扫描

`stability_scan.py` 接受 `--walk`（G1 行走驱动）、`--base`（插件和宿主目录）、`--policy`（ONNX 策略目录）与 `--out`（新结果目录）。默认执行 15 组完整行走。`--screen` 用于在首次回退时提前筛除，CSV 中整程统计留空。并发度 `--jobs` 会影响计时。6 秒双向耦合的稳定步长须以该配置完成扫描、全程零回退并通过步态检查为准。


## 动力学支撑与 Hall 采样

| 工作模式 | 施加到机器人的力 | Hall 与压力输出 |
|---|---|---|
| `fem`、`feedback=false` | 宿主原生碰撞 | `mesh.solver` 选定的观测求解器。发布配置使用 `full`，可显式选择投影法做算法对比 |
| `fem`、`feedback=true` | 每个物理步施加 `contact.fem_solver` 的足地反力和反力矩 | Hall 在 `hall.rate_Hz` 由另一套完整非线性 FEM 解算。`_pressure`、`_displacement`、`_diagnostics` 对应动力学 FEM |
| `proxy` | 每个物理步施加分布弹簧及库仑摩擦的合力和力矩 | `_pressure`、`_gap`、`_displacement`、`_diagnostics` 均来自 Hall 的完整 FEM，每两个 Hall 力学采样之间保持 |

两个反馈模式中，`_wrench` 始终给出实际施加的支撑力矩。Hall 路径使用 PCB 相对地面的位姿、自身的摩擦锚点历史和相同的磁读出参数。动力学阻尼、代理压力及代理的切向滑移历史均独立于 Hall 状态。足底顶面有 789 个压力采样点，芯片阵列有 112 个三轴观测点。自由行走时两种支撑方式通常产生不同的位姿轨迹。比较传感器需将同一组完整的 qpos、qvel 和采样时间依次施加给两个模型。

### 静态代理的生成与复核

以当前档案的 31,204 个四面体为固定网格。每个代理点关联一个 Voronoi 区域，以 FEM 节点分担面积累加出参考面积。逐工况汇总 FEM 压力，先拟合各区域的单调分段线性曲线，再约束法向力、绕 PCB 原点的力矩和峰值区域。`proxy.json` 的每行依次为 PCB 系的 x、y、z（mm）、面积（mm²）及每段斜率（N/mm³）。超过最高拟合深度会延续最后一段斜率，超范围压深的幅值未经验证。文件还保存逐点压力拟合 RMSE。参数拟合以完整 FEM 为参考，磁膜 Br、相位与 Hall 电子参数可以独立修改。仅换胶料、模量或机械几何时，需对新的完整 FEM 重新拟合。

```bash
python -m pip install scipy matplotlib
python fit_proxy.py generate --bench /path/to/summary.csv --out design
python fit_proxy.py fit --bench /path/to/summary.csv --out design --points 60
```

`generate` 支持 `--config`、`--law`、`--silicone-E` 与可复用的 `--mesh`。`--groups` 可选择设计矩阵中的部分组。均匀和倾斜工况的压深从未变形顶面最低点开始量。11 点局部按压使用半径 6.2 mm 的球形刚体，由完整 FEM 在变形顶面上解球面惩罚接触，深度以球顶首触为零。球压夹具用于无摩擦静态试验，行走支撑使用平面地面。相邻峰值按 FEM 表面三角形连接的代理区域判定。

随包的曲线拟合了 169 个加载工况。布点根据局部压力峰值修正过 1 个网格位置。要复现该组曲线，在上面的 `design` 数据基础上执行下列命令。`--layout` 仅读入文件中的 PCB 点坐标，重新计算每个区域的面积与压力律。独立组的 32 个解保存在另一个目录。

```bash
python fit_proxy.py generate --bench /path/to/summary.csv --out mixed --mixed --groups 24 25 26 27
python fit_proxy.py generate --bench /path/to/summary.csv --out heldout --mixed --groups 28 29 30 31
python fit_proxy.py fit --bench /path/to/summary.csv --out design --extra-design mixed --destination fitted --points 60 --curve-step-mm 0.1 --layout proxy.json --prior-zeta 0.1 --tolerance-fraction 0.99
python compare_forces.py --fit fitted/proxy.json --static fitted/proxy_errors.csv --mixed heldout --bench /path/to/summary.csv --out force_checks
```

交付包已包含这一轮完整 FEM 的原始压力场。用同一批数据重拟合 60 点代理，可在解压目录直接运行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python fit_proxy.py fit \
  --bench verification/forefoot_bench.csv --out verification/full_design \
  --extra-design verification/mixed_design --destination fitted --points 60 \
  --curve-step-mm 0.1 --layout proxy.json --prior-zeta 0.1 --tolerance-fraction 0.99
sha256sum proxy.json fitted/proxy.json
```

代理使用每段弹簧斜率和 `contact.damping_ratio` 计算阻尼 `c_i=2 ζ g_i′/2236`。阻尼功的耗散性与离散时间积分的稳定性是两个条件。行走步长的适用范围取实际扫描结果。切向锚点随 MuJoCo 插件 state 一起重置、复制和恢复。接触模型切换后请重新执行 prepare 和 mount，使数据集中的状态布局与新模式一致。

### 完整验收入口

在虚拟环境中用 `python -m pip install onnxruntime==1.23.2 PyYAML scipy matplotlib` 安装行走与验收依赖。驱动读取部署文件 `deploy.yaml` 和对应的 29 自由度 `policy.onnx`。仓库中的驱动位于 `experiments/g1_walking_hall_20261129/walk.py`。使用 `--mode coupled` 或 `--mode proxy` 执行 6 秒自由行走。用 `--mode observer --record-replay` 采集每个物理步的关节状态和两脚 PCB 的刚体位姿。只用足底位置与骨盆姿态不足以重建踝关节的相对转动。

`replay_decoupling.py` 对 fem 和 proxy 分别重放同一轨迹。`verify.py --qualification manifest.json` 汇总本构、15 档稳定性、法向力及力矩、峰值、固定轨迹 Hall 和按各支撑段起点对齐的步态反力。与 `--regression-result` 一起使用可复用同一发布构建已完成的回归。`verification.json` 逐项记录通过、失败和待验证。任一必需门槛失败或缺失，命令写出报告后以非零状态退出。原始自由行走的 `support_vertical_N` 是 `_wrench` 三轴力旋转到世界坐标后的垂直分量。

在解压包根目录，可使用保存的双脚轨迹、稳定性扫描和本构结果重新计算验收结论。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python verify.py --work checked \
  --qualification verification/qualification_manifest.json \
  --regression-result verification/regression.json \
  --archive-result verification/archive_verification.json
```

台架复核可用 `bench_compare.py --confirm` 读入拟合模量处的实际完整 FEM 解。提供独立复测时，`--repeats` 读取含 `trial_id,point,depth_mm,fx_N,fy_N,fz_N` 的 CSV，`--proxy-errors` 指向相同工况的代理误差表。有三轴外参时以 `--ati-from-pcb` 提供 PCB 到 ATI 的 3×3 旋转矩阵。复核按点将 3 mm 的预测与独立试次各轴实测范围比较，并保留每个点的样本数与范围。

交付包内提供本轮使用的 `policy/deploy.yaml`。在包的根目录下载对应版本的宇树策略，核对摘要后，可直接运行自由基座步态并画图。图中的压力单位为 kPa，Hall 色标为相对无载的 µT。

```bash
curl -fL https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx -o policy/policy.onnx
echo '610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f  policy/policy.onnx' | sha256sum -c -
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python walk.py --base . --policy-dir policy --mode proxy --rate 50 --dt 0.001 --duration 6 --out proxy_walk
python plots.py proxy_walk --policy policy/policy.onnx
```

## 本次发布的实测边界

ThinkStation，MuJoCo 4.0.1，原有 31,204 四面体和 20 mm 非线性位移基。扫描使用名义硅胶 E = 0.130 MPa。表中每档均为自由基座行走 6 s、零回退。首先扫描动力学支撑，集成完整 Hall 后在选定配置复跑。扫描及发布库各自的摘要见交付包的 `verification/build_provenance.json`。

| 步长 ms | 已通过的阻尼比 ζ | 全行最小 J | 每步中位耗时范围 ms |
|---:|---|---:|---:|
| 0.25 | 0.1、0.3、0.5、0.7、0.9 | 0.08281 | 184.1–187.5 |
| 0.5 | 0.1、0.3、0.5、0.7、0.9 | 0.08890 | 226.1–241.7 |
| 1 | 0.1、0.3、0.5、0.7、0.9 | 0.10096 | 205.6–217.3 |

默认双向步长 1 ms、ζ=0.1。1 ms 是已测最大步长，扫描区间内未发现失稳分界。**超过 1 ms 请改用代理并在实际步长下复核。** 集成版双脚动力学及 50 Hz Hall 均为零回退，支撑全步 min J 为 0.11453。仅运行代理动力学时，6 s 用时 1.04 s。计算完整 Hall 时的吞吐率见报告。

- 两种材料律的 PK1 对照和 group=1、6 的随机方向切线差分均通过。台架 11 点 × 32 档重拟合后，log、stable 的留一位置 Fz RMSE 为 0.995、1.029 N。默认保留 log。样件的 log 拟合配置位于 `verification/ati_material/settings.json`，与数值回归用的名义模量分开。
- 发布曲线在 169 个拟合工况的 Fz、规定的 Mx/My 和面积加权区域压力峰值均满足门槛。直接取单个 FEM 节点的最高压力时，拟合组的峰值落在相同或邻接区域的有 127/169 组。32 组额外斜向倾斜只有 25/32 组峰值相同或相邻，力和矩的外推精度未通过。切换材料或网格后请重新生成完整 FEM 数据。
- 同一条 6,000 物理步轨迹的双脚 Hall 在 fem 和 proxy 间逐位相等，最大差 0 µT。两种支撑反力分量最高相差 642.77 N。另将 Hall 降到仅初始采样，实测代理自由步态和支撑力逐位相等。
- 原生接触与代理自由行走的双脚总平均反力差 2.53%，左右逐帧 RMSE 为 180.50、189.88 N，这是旧版未经相位对齐的记录。当前闭环判据见下节。3 mm 球压每个台架位置只有一次独立加载，三轴重复性待测。
- 5 mm 基准网格上的代理误差和加密力学网格引起的差别须独立查看。网格加密复核的原始结果在 `verification/mesh_convergence.csv`，报告含各网格 3 mm 的力值。阻尼及磁参数的实测依据见报告的先验参数节。

在解压包里查看 `verification/REPORT.md`、`verification/verification.json` 与左右脚原始图表。在本仓库里同一组结果位于 `output/g1_insole_coupling_repair/`。交付的 `verification/forefoot_bench.csv` 保留生成设计矩阵与三轴力比较所需的点位、深度及 ATI 读数。

## 数值收敛与样件验证

数值稳定、给定轨迹的传感器解耦、网格收敛、样件的绝对 Hall 幅值各自有单独门槛。6 秒稳定域沿用上表的名义材料、积分步长、阻尼和 G1 策略。台架拟合模量处的最小 J 曾降至 **0.0323**，换刚度、接触参数或工况后需要复核。

本轮使用原有 352 条深压记录及可匹配的既有重复扫。重复性按相同点位、深度和机床平面位置筛选，通过 112 颗芯片三轴向量的摘要剔除同一采集的复制记录。峰值指各通道三轴向量范数的最大值。次峰组是随后四颗，远端组是距峰值芯片至少 30 mm 的芯片。磁误差用 µT，逐轴残差与分组 RMS 均保留。

| 阶段 | 入口 | 可复核的输出 |
|---|---|---|
| 侧向力 | `precision_cases.py T1`、`lateral_diagnostic.py` | 球头旋转、重制网格、节点扰动、填平器件凹槽、局部同心加密的逐点力与方向合成长度 R |
| 力与 Hall 收敛 | `bench_fields.py`、`precision_quadrature.py`、`mesh_accuracy.py` | 同一形变场的 1/2/4/6 阶独立积分、45 个载荷的力与 Hall 跨网格误差、实际自由度及求解路径 |
| 模量 | `modulus_sweep.py`、`mesh_modulus.py` | 每级两条材料律的 11 点 × 32 深度曲线、拟合 E、留一位置误差及外推依据 |
| 绝对 Hall | `hall_absolute.py` | 固定网格和 E 后，用低于 3 mm 的记录拟合 Br、周期、高度和各位置相位。3 mm 独立检查峰值幅值与通道，并提供逐通道残差和空间衰减 |
| 代理 | `proxy_precision.py`、`fit_proxy.py --help` | 60 点单调曲线联合优化，相邻区域在相同压深处的压力差构成正则项，合力、力矩与峰值同时受约束。保留原 169 组，并另外设置 128 个交叉倾斜训练工况，独立评估固定的 32 组 |
| 步态 | `gait_events.py`、`verify.py --precision` | 支撑段冲量、时长、峰值分位数、步频、步长、前进距离、对齐 RMSE 和逐次落地时间漂移 |

**网格登记。** 225/225 个静态载荷通过完整节点平衡检查。2→1.5 mm 的 45 个载荷仅 7 个满足全部磁误差门槛，4 条磁峰值序列出现超过 20% 的反向跳动，本次冻结级为 **无**。最细档四阶→六阶积分最大相对变化为 0.000173%。参考发布网格为 5 mm。数值收敛试验使用保留全部器件凹槽的接触区局部加密网格。5、4、3、2、1.5 mm 对应自由度数 14,448、19,818、35,043、87,891、178,098。每档使用 `full` 并显式设置 `linear_solver=direct`。1 mm 试制网格有 523,839 个自由度。本次采用 1.5 mm 作为最细实算级。项目的精度冻结级以 `T2.json` 与 `T3.json` 的 `frozen_edge_mm` 同时成立为准；值为 `null` 时仍缺少可迁移至样件的机械基准。

**材料登记。** 以 11 个点、每点 32 档的已有 ATI 曲线拟合。2→1.5 mm 时，log 律的 E 从 0.14090 升到 0.16010 MPa，stable 律从 0.14131 升到 0.15904 MPa。以较细级为分母，变化分别为 11.99% 和 11.15%，均超过 5% 迁移门槛。1.5 mm 上留一位置 Fz RMSE 分别为 0.453 和 0.457 N。两项冻结条件均未通过，当前 `settings.json` 采用 log 律，0.13 MPa 仍为名义值。五级拟合与有条件的外推区间见 [T3 结果](../../output/g1_insole_precision_chain/T3.json)。

**闭环步态。** 使用同一只脚的 10 N 上穿时刻配对完整支撑段，把插值得到的落地时刻对齐后，在真实时间尺度比较，提前离地的一侧补零。步频与步长从 1 s 后的步行事件计入。初始双支撑也计算逐段冲量、时长和峰值，另报含启动段的全程对齐 RMSE。边界截断的支撑段和首次触地时间单独记录。分别验收每段冲量误差 <10%、时长误差 <5%、峰值力 P90 误差 <15%、步频/步长/距离误差 <5%，对齐后 RMSE <120 N。未经相位对齐的逐帧 RMSE 不作为闭环判据。

**复核。** 在项目虚拟环境设置 `OPENBLAS_NUM_THREADS=1`。仓库内的精度验证清单保留了上版二进制的 SHA-256、原始轨迹与采集数据的关联。由插件目录运行下列命令，输出的非零返回码表示存在 failed 或 unverified 门槛。

```bash
python verify.py --precision ../../output/g1_insole_precision_chain/precision_manifest.json \
  --work ../../output/g1_insole_precision_chain
```

完整实验记录见[精度报告](../../output/g1_insole_precision_chain/REPORT.md)。试验采用完整非线性 FEM 及实际收敛残差。标准构建依赖 Eigen 和 MuJoCo。离线直接求解可通过 `build.py --mkl-prefix <venv-prefix>` 使用 oneMKL，或通过 `--cudss-prefix <prefix>` 使用 cuDSS。独立磁积分可用 `nvcc -O3 -shared -Xcompiler -fPIC precision_field.cu -o field_cuda.so` 构建双精度 CUDA 核心。省略积分库路径使用同公式的 NumPy 版本。

离线球压可在 oneMKL 构建中加 `--condense-sphere`。该选项用外部区域的参考切线消元，更新两个区域的全部节点，收敛检查使用每个节点的完整非线性残差。可再加 `--sphere-lbfgs`，基于本次载荷步最近五组位移与全节点残差变化修正搜索方向。该迭代的终止条件仍为完整节点残差。模量扫描以已算深度与相邻模量的全节点位移作初值，两条材料律各自保持独立。缓存的初值使用单精度，最终求解使用双精度。对支撑和实物精度的判定均读取最终的双精度解。oneMKL 直接取界面 Schur 补所用参数见 [Intel PARDISO 参数说明](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/pardiso-iparm-parameter.html)。

在插件目录运行下列命令可从已归档的精度网格重新生成力与场。参数 `--bench` 在分析重复性时要指向含各 Hall 原始文件相对路径的深压汇总，系统需能沿这些路径读取原始记录。若要复算既有网格，将报告目录中 `mechanics/mesh/` 的文件复制到新实验目录的 `mesh/`。省略这一步会由 Gmsh 重新剖分，同一标称边长可得到不同的局部四面体方向。交付的 `mechanics/tasks/refined*/` 也保存了 225 个载荷的膜节点位移、接触压力、合力矩和诊断。直接使用这些位移可以独立重积分 Hall 场。

```bash
export OPENBLAS_NUM_THREADS=1
study=/path/to/new_study
deep=/path/to/forefoot_deep_20261129_complete_mhew8vor/summary.csv
python bench_fields.py --bench "$deep" --out "$study/output"
python precision_cases.py T1 --base "$study" --bench "$deep"
python precision_cases.py T2 --base "$study" --bench "$deep"
python precision_quadrature.py --base "$study" --lib /path/to/field_cuda.so
python modulus_sweep.py --base "$study" --bench "$deep" --lib /path/to/libinsole.so
```

按同一份报告目录生成绝对 Hall、代理和闭环步态的判定。当前网格尚未冻结，前两个命令会登记缺少的输入，步态命令直接读取已有的两段 6 秒记录。

```bash
legacy=../../output/g1_insole_coupling_repair
python hall_absolute.py --base "$study"
python proxy_precision.py --base "$study" --bench "$deep" --legacy-holdout "$legacy/mixed_tilt_metrics.json"
python gait_events.py --observer "$legacy/observer_walk.npz" \
  --proxy "$legacy/release_walk/walk.npz" --out "$study/output/T6.json"
```

网格与模量均冻结后，`hall_absolute.py --folder` 读取对应模量下 11 个位置各 32 档的完整膜位移，`--measured-triangles` 可指定三列实测芯片编号的 JSON。联合代理另传 `--config`、`--mesh` 和 `--layout`，其中布局为 60 点的原始代理 JSON。两个入口都核对实际四面体网格的 SHA-256。验收已拟合的绝对磁场时，精度清单中的 `magnetic_fem` 指向上述位移目录，`measured_triangles` 与标定输入一致。

### G1 行走演示的网格密度与材料

网格密度可由用户通过 `mesh.silicone_edge_mm` 和 `mesh.film_edge_mm` 调节。复现以下数值时，两项均设为表中边长，并用 `walk.py --volume` 指定原 T3 的 `refined*.npz`。同样标为 5 mm 的发布参考网格与 T3 接触区局部加密网格具有不同的节点和 SHA-256。表中拟合来自已有的 11 点 × 32 档球压实验，采用 log Neo-Hookean 律、固定磁膜 E=0.330 MPa、公共泊松比 0.49。[T3 原始拟合](../../output/g1_insole_precision_chain/T3.json)

| 局部加密网格边长（mm） | 配对硅胶 E（MPa，演示精度） |
|---:|---:|
| 5 | 0.0576 |
| 4 | 0.0763 |
| 3 | 0.1023 |
| 2 | 0.1409 |
| 1.5 | 0.1601 |

**这些网格密度均未经收敛验证，1.5 mm 仍未进入渐近区**。已有五级收敛计算，最细相邻两级在 45 个载荷中仅 7 个通过全部磁场门槛。网格边长和拟合 E 应一起记录。模式 3 的动力学使用 `contact.fem_solver=grid_nonlinear`，在该体网格上投影非线性 FEM 残差。两段演示的 Hall 均在全部自由度上以 50 Hz 求解。[收敛记录](../../output/g1_insole_precision_chain/REPORT.md)
