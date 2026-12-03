# ThinkStation 上的 G1 双脚行走记录

平地、自由基座，宇树 G1 29 自由度速度策略以 50 Hz 更新关节位置目标。仿真步长 1 ms。速度指令在 0.25–0.75 s 从零升至 0.35 m/s，此后保持。初始时鞋底高于地面 1 mm。行走过程中骨盆与足部均由动力学积分，两侧鞋垫在同一次仿真中输出。模型和图采用左右脚各自的 PCB 坐标，双方使用同一套物理板形与通道编号。

## 这组数据的条件

- 单向观测。原生碰撞使用鞋垫外表面的刚性碰撞网格，替代脚上的四个球。MuJoCo 解算机器人承重。插件利用同一帧 PCB 对地面的位置与姿态，在可变形鞋垫表面独立解惩罚接触。图中节点压力来自插件。
- 原生接触的时间常数为 6 ms，阻尼比为 1。插件使用 31,204 个四面体、20 mm 位移基函数间距的线性投影模型。磁膜为单层 X 向，厚 0.4 mm、磁化周期 6 mm。硅胶厚 7 mm。磁场以无载为基线，传感器附加噪声设为零。（此记录对应旧磁膜 Br=3.556 mT、周期 6 mm；当前交付包为 Br=0.3624 T、λ=5.6891 mm，Hall 幅值不可直接与本文图表比较。）
- 时间轴 0–5.98 s，共 300 帧、50 Hz。足端原生垂直力超过 10 N 记为落地，首次回落至 10 N 或以下记为离地。排除 0.75 s 前开始的支撑段，以及录制边界处的非完整支撑段。图中选取最靠近记录中点的一对相邻异侧支撑段。支撑段时长至少 0.12 s。虚线时间精度受 20 ms 的帧间隔限制。
- 压力图按实际顶面三角形对节点值插值，压力中心用节点分担面积加权计算。两脚各阶段共用一个非线性色标，以便同时分辨低压大面积接触和局部高压。末帧取离地后首个压力完全归零的采样。
- 原生地面反力和压力积分可分别从原始数据核对。1.0 s 以后的双脚平均值分别为 326.3 N、283.3 N，同期左、右脚的逐帧均方根差分别为 86.4 N、101.1 N。原生接触时间常数改为 3 ms 时，两者分别为 322.2 N、73.4 N。绝对幅值对原生支撑设置敏感。
- 另行试跑了直接由鞋垫支撑机器人的双向反馈模式。20 mm 基函数/1 ms 步长在 1.204 s 报线性有限元单元翻转，40 mm/2 ms 在 1.242 s 遇到同样的问题。图表使用完成了全程且单元体积比为正的单向工况。实物步态下的压力与 Hall 幅值尚待标定。

## 数据

| 文件或数组 | 内容 |
|---|---|
| gait.png | 全程垂直力、局部峰值压力及骨盆位移 |
| pressure.png | 左右脚各六帧压力与压力中心 |
| hall.png、hall_trace.png | 全部芯片三轴有符号热图；各脚该步响应最大的芯片三轴曲线 |
| hall.csv.gz | 可用表格软件解压查看，列为 time_s、foot、channel、Bx_uT、By_uT、Bz_uT，三个分量都是相对无载的变化 |
| walk.npz / hall_delta_uT | 300 × 2 × 112 × 3，依次为时刻、左/右、H1–H112、芯片 x/y/z，单位 µT |
| walk.npz / pressure_MPa | 300 × 2 × 789，压缩为正，与 coordinates.npz 的 top_node_ids 一一对应 |
| walk.npz / native_vertical_N | 300 × 2，机器人原生地面垂直支撑力 |
| walk.npz / wrench_PCB | 300 × 2 × 6，鞋垫预测的力和相对 PCB 原点的矩，单位 N、N·m |
| walk.npz / root_qpos、foot_xyz_m | 骨盆位置与 wxyz 四元数、PCB site 的世界坐标 |
| coordinates.npz、chip_layout.json | 未变形节点坐标、表面索引、三角面及分担面积；Hall 芯片中心和在 PCB 平面内的安装角 |
| analysis.json、run.json、settings.json | 所有入选支撑区间、统计、运行计时、材料和接触参数 |

`walk.npz["pressure_MPa"] @ coordinates.npz["area_mm2"]` 给出各脚沿地面法线的鞋垫预测合力，单位 N。芯片编号和脚的方向请结合 g1_mounts.json 阅读。

## 重跑

以下命令在本数据包解压目录运行。BASE 指向上一版 G1 鞋垫插件交付包解压后包含 libinsole.so 的目录。ThinkStation 也支持原有的 plugin/ 和 unitree_g1/ 工作目录结构。policy.onnx 来自宇树公开发布的策略，另存于当前目录；配套 deploy.yaml 随本数据包提供。运行会在 BASE 下的机器人目录中创建带鞋垫的新场景文件。

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r "$BASE/requirements.txt" onnxruntime==1.23.2 PyYAML matplotlib
curl -fL https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx -o policy.onnx
OPENBLAS_NUM_THREADS=1 python walk.py --base "$BASE" --mode observer --out repeat --support-time .006
python plots.py repeat
```

模型 SHA-256 为 `610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f`。直接重画已有数据时，运行 `python plots.py . --policy policy.onnx`。
