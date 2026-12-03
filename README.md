# G1 双脚鞋垫正向力学模型

给定 G1 双脚的运动、鞋垫几何、材料和接触历史，本项目用三维非线性 FEM 计算两脚的支撑力、力矩、压力和磁膜形变。双脚每 1 ms 将力反馈给 MuJoCo，每 20 步同步保存一次两脚的完整磁膜节点位移。**四个发布配置均关闭磁偶极积分。Hall 接口返回零占位，不能用这些结果验证 2% 磁场误差。**

## 1. 选择配置

| 启动名称 | 每脚网格 / 支撑模型 | 已测优化 | RTX 3060 历史落地窗 |
|---|---|---|---|
| `1p5-full` | 1.5 mm / 全阶 | 稀疏正定预条件、GPU GMRES、原非线性残差验收 | 41 步，0.166 步/s |
| `1p5-615` | 1.5 mm / 615 标量坐标 | 支撑内力修正、外层全单元重新积分、全阶膜场 GPU GMRES | 121 步，2.614 步/s |
| `5-full` | 5 mm / 全阶 | 半光滑接触求解、逐点互补条件检查与回退 | 121 步，6.577 步/s |
| `5-615` | 5 mm / 615 标量坐标 | 接触乘子 Anderson 加速、CUDA Graph、混合精度预测及 FP64 验收 | 121 步，41.471 步/s |

1.5 mm 每脚 385,097 个四面体、22,003 个膜节点。5 mm 每脚 31,204 个四面体、1,618 个膜节点。硅胶厚 7 mm，E = 0.1601 MPa；磁膜厚 0.4 mm，E = 0.33 MPa，Br = 0.3624 T，空间周期 5.6891 mm。接触容差为 1e-5 N。615 是每脚的标量自由度数，两种网格使用各自的增强基。

力学校核优先用 `1p5-full` 作数值参考。快速步态联调用 `5-615`。该版历史上五种步态各完成 10 s，45.83–52.50 步/s。Dance 102 与江南 Style 的磁膜分别在 0.860 s 和 1.560 s 首次求解失败。同一段 41 步落地运动，以 1.5 mm 全阶为参考，两脚竖直力相对 L2 误差如下。降阶与变粗网格都会改变结果，残差很小仍可有较大建模误差。这里的参考来自仿真，实物精度仍需力板和位移测量校核。

| 比较配置 | 左脚 Fz | 右脚 Fz |
|---|---:|---:|
| 1.5 mm / 615 | 6.70% | 5.67% |
| 5 mm / 全阶 | 25.23% | 26.79% |
| 5 mm / 615 | 35.68% | 36.88% |

## 2. 在新机器上安装

已验证的平台为 Ubuntu Linux x86-64、RTX 3060、CUDA 12.6 系列用户态库、cuDSS 0.8.0、MuJoCo 4.0.1、Python 3.12。新 NVIDIA GPU 需要支持该设备的驱动，以及兼容的 CUDA 和 cuDSS。Windows 可在具备 NVIDIA GPU 透传的 Linux 环境试建。ARM、WSL、AMD 和 Apple GPU 尚无本项目实测，其中 AMD 和 Apple GPU 需要另行实现计算后端。

先安装 NVIDIA 驱动并确认 `nvidia-smi` 可见目标显卡。以下以提供 Python 3.12 的 Ubuntu 为例。私有仓库成员须先取得读取权限。ZIP 用户从解压目录执行安装命令。

```bash
git clone https://github.com/wwwxxx0501/g1-insole-forward-fem.git
cd g1-insole-forward-fem
sudo apt-get install git g++ libeigen3-dev python3.12-venv libgl1 libglfw3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-linux-x86_64-py312.lock
python tools/fetch_assets.py
```

固定 wheel 清单对应 Linux x86-64 和 CPython 3.12。其他兼容平台可用 `python -m pip install -r requirements-cuda12.txt` 让 pip 选取本机 wheel。需要舞蹈时执行 `python tools/fetch_assets.py --dances`。下载器固定机器人、策略和电机模型的上游提交，并核验行走配置、权重和舞蹈文件。离线机器可将下载完成的整个 `assets/` 目录复制过去，或运行时指定 `--assets /path/to/assets`。外部模型与权重沿用各自上游许可。[G1 宿主模型](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1) · [宇树策略](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy)

## 3. 编译、运行和复核

```bash
export CUDA_VISIBLE_DEVICES=0
python tools/build.py all
python tools/run.py 5-615 --steps 21 --out runs/quick
python tools/check.py runs/quick
```

`all` 编译四套源码，也可只编译指定配置。每次运行使用一个新输出目录。以下命令逐一复核四个版本，包括两次磁膜采样和落地承重。

```bash
set -e
for v in 1p5-full 1p5-615 5-full 5-615; do
  python tools/run.py "$v" --steps 21 --out "runs/landing-$v"
  python tools/check.py "runs/landing-$v"
done
```

21 步回归对照的是同网格、同模型的历史记录。检查器检查形状、时间和节点编号，要求两路求解零失败、J 为正、支撑和膜场残差均 ≤1e-5 N。为检测移植退化，逐步 Fz 与采样三轴力最大差限取 0.01 N，采样力矩 0.001 N·m，压力 0.0001 MPa，单个膜节点位移向量差 0.001 mm。程序列出各项实测最大差并用退出码报告结果。这些是短窗软件回归阈值。

单个动作的 10 s 等于 10,000 个连续物理步。五项行走为 `slow reverse turn braking side`，另有 `dance_102 gangnam_style`。逐项运行能保留其他运动的结果。收敛失败或跌倒会返回非零并保留已有诊断。

```bash
python tools/run.py 5-615 --motion slow --steps 10000 --out runs/slow10
# 在相同的足部运动历史下检查另一模型，按原步长推进其自身的接触历史
python tools/run.py 1p5-615 --motion slow --steps 10000 --replay runs/slow10/replay.npz --out runs/slow10-replay
```

| 文件 | 内容和读法 |
|---|---|
| `per_step.csv`、`world_wrench.npy` | 双脚逐步 Fz、接触面积、残差、耗时及世界坐标系六维力和力矩（N、N·m） |
| `walk.npz` | 按 `time_s` 读取 `wrench_PCB`（PCB 坐标系）、`pressure_MPa`、`film_node` 和 `film_mm`。膜场形状为采样数 × 2 脚 × 膜节点数 × 3 |
| `audit.json`、`stability.json` | 已完成步数、支撑和膜场失败计数、最小 J、逐步耗时。历史字段名 `hall_failures` 指观测支路力学求解失败 |
| `run.json`、`build.json`、`provenance.json` | 推进时间、GPU 架构、编译选项、动态库位置和输入哈希。跨机比较时一起保存 |
| `replay.npz` | 每步积分前的姿态与速度。自由闭环检验支撑反馈，同运动回放用于逐点比较模型输出 |

## 4. 在目标 GPU 上调优

1. **先选设备和依赖。** 用 `nvidia-smi -L` 确认设备，编译和运行时设置相同的 `CUDA_VISIBLE_DEVICES`。多卡机器可填 GPU UUID，插件使用该进程可见的第 0 张卡。编译器询问 CUDA 驱动获取设备计算能力，再查询已安装 NVRTC 的架构列表，选择设备支持的最高共同虚拟架构，生成 PTX。驱动加载 PTX 后为本机 GPU 生成指令。若 NVRTC 只能生成较旧 PTX，可先跑回归，再用明确支持新卡的 CUDA 12 与 cuDSS 组合复测。具体架构写入 `build/<配置>/build.json`。[NVRTC 架构查询](https://docs.nvidia.com/cuda/nvrtc/index.html) · [cuDSS 安装与兼容性](https://docs.nvidia.com/cuda/cudss/getting_started.html)
2. **用可移植版本建立基线。** 默认 C++ 以通用 CPU 指令编译。固定 CPU 后可用 `--native` 重新编译，在同一显卡上测量宿主代码优化收益。只有比较虚拟架构时才加如 `--arch 86`，构建器会拒绝当前 GPU 或 NVRTC 无法使用的选择。迁移显卡、CPU、Python 虚拟环境或动态库后重新编译。CUDA 依赖优先从当前解释器的 wheel 定位，也支持 `NVIDIA_PY_LIB` 指向另一环境的 `site-packages/nvidia`，`CUDA_HOME`、`CUDSS_ROOT` 指向系统安装前缀，`EIGEN3_INCLUDE_DIR` 指向含 Eigen/ 的目录。采用系统安装时仍须有匹配的 SciPy wheel 及其 LAPACK 接口。
3. **同一配置逐项调参。** 下面先自动跑 21 步精度门槛，随后每组跑三次 121 步。查看 `summary.json` 中的循环步/s 中位数、单次结果、MuJoCo 单步耗时 P95。独占 GPU、保持相同 CPU 负载与功耗设置，同样的资产、材料、时间步、残差容差和膜场输出频率贯穿全部试验。另用空闲时刻抽测和实际并发负载分别记录服务性能。
4. **定位时间花在哪里。** 用 Nsight Systems 区分 CPU 等待、数据搬运、GPU 求解及同步膜帧，再用 Nsight Compute 分析耗时最高的 CUDA 核。比较普通承重步及每 20 步的膜场峰值，观察双脚并发时显存余量。新卡的 FP64 性能、显存带宽、CPU 分解开销和主机到 GPU 的传输都会影响结果。修改求解器后应复核全阶参考与独立动作，最后用 10 s 自由闭环验收。[CUDA 性能指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

```bash
python tools/tune.py 5-615 --out runs/tune-generic --omp 1 2 4 --blas 1 --steps 121 --repeats 3
python tools/build.py 5-615 --native
python tools/tune.py 5-615 --out runs/tune-native --omp 1 2 4 --blas 1 --steps 121 --repeats 3
nsys profile --trace=cuda,nvtx,osrt -o runs/profile5 python tools/run.py 5-615 --steps 121 --out runs/profile5-data
```

`loop_steps_per_s` 是完成的物理步数除以推进循环墙钟，含策略、审计与同步膜采样。`elapsed_wall_s` 沿用旧驱动的计时位置，额外计入结束时的结果写盘和压缩。两项都从初始化完成后开始。30 步/s 对应每秒墙钟推进 0.030 s 仿真。新平台的性能应使用本机实际结果。

## 5. 排错与目录

- 找不到 `libcuda.so.1` 或 `cuInit` 报错时，在运行环境检查驱动、容器 GPU 透传和 `CUDA_VISIBLE_DEVICES`。若加载 PTX 时提示驱动或架构不兼容，核对驱动、NVRTC 和 cuDSS 支持范围并重建插件。
- 缺少 `crt/host_config.h`、`nv/target` 或 `cudss.h` 时检查 CUDA 编译器头、CCCL 和 cuDSS 开发头的安装。用 `ldd build/5-615/libinsole.so` 检查库来自哪套环境。内存不足时从 5 mm 开始，检查其他 GPU 进程和系统内存。保留两脚、完整膜场和严格容差才能复现同一基线。
- `src/<配置>/` 保存四份已测的独立 C++/CUDA 求解器快照。`data/` 包含两张原网格、材料配置和增强基。`runtime/` 负责装配、安装双脚、步态与记录。`reference/` 保存四份 21 步数值参考。`tools/` 提供构建、资产下载、运行、校验与调优入口。第三方资产来源见 [NOTICE](NOTICE.txt)。

## 6. 这次交付实际验证了什么

四套源码均在 RTX 3060 机上重新生成 compute_86 PTX 并链接对应插件，每套从同一初态自由推进 21 步，全部通过第 3 节的回归。以下是相对于原优化版的最大绝对差，涵盖左右脚。

| 配置 | 逐步 Fz 差（N） | 膜节点位移向量差（mm） |
|---|---:|---:|
| 1p5-full | 2.08e-4 | 2.27e-7 |
| 1p5-615 | 0 | 5.38e-10 |
| 5-full | 1.41e-5 | 1.08e-8 |
| 5-615 | 0 | 2.55e-9 |

完整数值含力矩、压力和原方程残差，见 [四份机器校验记录](reference/rtx3060-checks)。这里验证的是源码交付与移植流程。第 1 节的 10 s 结果来自同一批求解器的历史动作实验。更换 GPU 后请在目标机器重新执行短窗回归、性能测试及所需的长动作验证。

另用全新的 Python 3.12 虚拟环境按锁定清单的 SHA-256 核验 wheel 后离线安装，`pip check` 通过。该环境使用重新下载的上游资产，以默认通用 CPU 编译选项重建 `5-615`，完成短窗回归和调优脚本的计时流程。复现主机同期还有其他 GPU 进程，此项用于检查可安装性，性能选型请使用目标机的独占测试。
