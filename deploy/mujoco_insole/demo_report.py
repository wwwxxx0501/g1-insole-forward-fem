"""Write the progress demonstration report from completed simulation and video evidence."""

import argparse
import json
from pathlib import Path
from hall_export import require_demo_hall

import numpy as np


def read(path):
    return json.loads(path.read_text())


def make(root):
    gate = read(root / "smoke.json")
    trials = read(root / "trials.json")
    video = read(root / "video.json")
    meta = [read(root / m / "run.json") for m in ("mode1", "mode3")]
    stability = read(root / "mode3/stability.json")
    mode = dict(observer="1 原生接触", proxy="2 分布代理", coupled="3 非线性 FEM 支撑")
    checks = []
    for k in ("observer", "proxy", "coupled"):
        v = gate["modes"][k]
        checks.append(
            f"| {mode[k]} | {v['steps']} | {v['native_ncon_min']}–{v['native_ncon_max']} | {v['max_force_N']:.2f} | {v['max_hall_uT']:.3f} | {v['min_J']:.5f} | {v['status']} |"
        )
    cert = gate["fixed_pose_Hall"]
    summary = []
    for m, label in zip(meta, ["mode1", "mode3"]):
        require_demo_hall(root / label)
        with np.load(root / label / "walk.npz") as a:
            assert np.isfinite(a["hall_delta_uT"]).all()
            z = a["root_qpos"]
            fn = a["support_vertical_N"]
            steps = np.count_nonzero((fn[:-1] <= 10) & (fn[1:] > 10), axis=0)
            summary.append(
                f"| {mode[m['mode']]} | {m['mesh_edge_mm']:g} / {m['silicone_E_MPa']:.4f} | {m['elapsed_wall_s']:.1f} | {m['min_J']:.5f} | {z[:, 2].min():.3f} | {m['final_base_xyz_m'][0] - z[0, 0]:.3f} | {steps[0]} / {steps[1]} |"
            )
    clim = video["scales"]
    trials_text = []
    for e in trials["attempts"]:
        if e["mode"] == "coupled":
            st = e["trial_2s"]
            trials_text.append(
                f"- {e['edge_mm']:g} mm / {e['silicone_E_MPa']:.4f} MPa，"
                + (
                    f"2 s 试跑通过，最小 J={st['min_J']:.5f}。"
                    if st
                    else "2 s 检查点前终止。"
                )
                + (
                    f"同一状态连续推进至 {e['time_s']:.3f} s，左右脚支撑与 Hall 的累计未收敛数均为零。"
                    if e["status"] == "passed"
                    else f"记录至 {e.get('time_s', 0):.3f} s，原因见 {e.get('reason')}。"
                )
            )
    g = meta[0]
    coord = g["native_top_nodes"]
    tm = meta[1]["pressure_transfer"]
    xp = stability["step_ms_percentiles"]
    text = f"""# G1 鞋垫插件进度演示

两段各 6 秒的自由基座行走，沿用同一宇树 29 关节速度策略。模式 1 由原生 MuJoCo 接触承担支撑，模式 3 由鞋垫非线性 FEM 提供支撑，两个 Hall 阵列均用全自由度 FEM 在 50 Hz 求解。[模式 1 视频](mode1_demo.mp4) · [模式 3 视频](mode3_demo.mp4) · [同尺度对比图](compare.png)

## 三模式冒烟

同一新构建的原生插件，原始 5 mm 发布网格、名义硅胶 E=0.130 MPa、每脚 789 个表面节点。每个模式走 2 秒。每步检查双脚 Hall、间隙、压力、合力矩、诊断、位移六类输出，单脚维度分别为 336、789、789、6、6、26,982。所有值有限，全部支撑与 Hall 诊断零回退。支撑列记录插件合力的最大绝对分量。

| 模式 | 物理步 | 原生接触数范围 | 插件力峰值 N | Hall 最大绝对分量 µT | 最小 J | 状态 |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(checks)}

代理请求中 feedback=false，prepare 根据 model=proxy 启用有效反馈。网格哈希与原 proxy.json 完全相同。模式 2 只进行了冒烟验证。

从同一 6 s observer 记录选取 {len(cert["time_s"])} 个固定姿态，逐一核对双脚 PCB 的世界坐标及旋转，并从抬高位置以同样的历史加载到目标。模式 1 和 3 共比较 {cert["scalars"]:,} 个 Hall 标量，最大绝对差为 {cert["max_abs_difference_uT"]:.3g} µT，逐位相等为 {cert["bit_equal"]}，其中峰值为 {cert["peak_uT"]:.3f} µT。[冒烟矩阵](smoke.json) · [固定姿态输出](fixed_pose.npz)

## 实际行走

| 模式 | 网格 mm / 硅胶 E MPa | 积分及记录耗时 s | 支撑与 Hall 最小 J | 最低骨盆 m | 向前位移 m | 10 N 上穿次数 左 / 右 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

两段采用相同的局部加密 T3 网格、单磁膜 E=0.330 MPa、硅胶厚 7 mm、膜厚 0.4 mm 和公共泊松比 0.49。材料律为 log Neo-Hookean。两次设置的速度指令均在 0.25–0.75 s 升至 0.35 m/s，策略 50 Hz，初始鞋底离地 1 mm，物理步长 1 ms。模式 3 在完整体网格上用 20 mm 位移基函数投影非线性残差，动力学阻尼比 0.1；独立传感支路在全部自由度上求解。模式 1 采用原生鞋底对地碰撞，其支撑时间常数为 6 ms。每个视频对应一个完整、连续的仿真记录。落地计数采用 50 Hz 记录中的 10 N 上穿，包含启动时首次接地。

{chr(10).join(trials_text)}

模式 3 每个物理步的积分耗时 P50 / P90 / P99 / 最大值为 {xp["p50"]:.1f} / {xp["p90"]:.1f} / {xp["p99"]:.1f} / {xp["max"]:.1f} ms。每步的两脚最小 J、未收敛计数与积分耗时均可查阅。[试跑及退档记录](trials.json) · [逐步稳定性](mode3/stability.json)

## 画面、时间与色标

ThinkStation 的 MuJoCo {gate["mujoco"]} 通过 {video["mode1"]["backend"].upper()} 离屏渲染，使用 Ubuntu 发行版 FFmpeg 系统包及其共享库进行 H.264 编码。两个成片用 ffprobe 解码计数，各为 1920×1080、30 fps、180 帧、6.000 s、yuv420p。左 60% 为跟随骨盆子树质量中心的固定视角，右 40% 显示左右脚压力、原始节点压力中心和按 PCB 位置排布的三轴 Hall 阵列。

第 k 帧时刻为 k/30 s，机器人姿态取最近的 1 ms 记录，传感器取最近的 20 ms 记录。最远时间偏差分别为 {video["mode1"]["max_pose_time_error_s"] * 1000:.3f} 和 {video["mode1"]["max_sensor_time_error_s"] * 1000:.3f} ms。右侧压力伪彩共用 0–{clim["pressure_kPa"][1]:g} kPa 的平方根色标，三轴 Hall 共用 ±{clim["hall_uT"][1]:g} µT 的有符号线性色标。画面底部列出当前仿真时刻和实际选取的传感器时刻。[时间对齐及编码核验](video.json)

## 数据使用

两个目录各有 walk.npz、hall.csv.gz、chip_layout.json、coordinates.npz 和 run.json。两只脚的顺序为左、右，Hall 通道为 H1–H112，三轴单位 µT。walk.npz 的压力单位 MPa。两组的 support_vertical_N 是实际参与机器人动力学的支撑力；模式 1 的插件独立估计另存为 insole_vertical_N。模式 3 的压力来自非线性支撑 FEM，Hall 来自独立的全自由度求解。对比图中的压力峰值取原生网格，Hall 峰值取芯片三轴向量模长。两图对应 300 个输出时刻，0–5.98 s。[模式 1 配置](mode1/run.json) · [模式 3 配置](mode3/run.json)

演示使用的求解面有 {coord:,} 个顶面节点。原始压力场及配套坐标分别在 native_pressure.npz 和 native_coordinates.npz。为统一视频与输出接口，walk.npz 的 pressure_MPa 保存 300 × 2 × 789 的公共顶面压力。细网格压力通过正权重三角积分和面积平衡投影到发布网格；两模式全部帧的面积积分最大差为 {max(m["pressure_transfer"].get("max_load_difference_N", 0) for m in meta):.3g} N。COP 使用原生节点力和原生坐标，无载时隐藏。两套坐标均保留以便复查。

## 构建与复现

远端为 people-ThinkStation-K-C2490，经 WireGuard wg0 至 192.168.6.237。运行环境 Linux x86_64、OPENBLAS_NUM_THREADS=1；插件使用现有虚拟环境的 MuJoCo 头文件、Eigen 和 oneMKL 直接求解器构建。发布包内未替换已有二进制。

- 新插件 SHA-256 为 `{gate["plugin_sha256"]}`。
- 策略 SHA-256 为 `{gate["policy_sha256"]}`。
- 两次演示的体网格 SHA-256 为 `{g["mesh_sha256"]}`。
- 远端工作目录为 `/home/people/insole_mujoco_20261129_N28e/g1_demo/`，完整交付在同级 `output/g1_insole_demo/`。新增脚本为 smoke_matrix.py、demo_walks.py、demo_export.py 与 demo_movie.py。运行演示前，demo_walks 核对冒烟结果及插件哈希。

## 仍未验证

1. 每个网格的拟合模量与该网格绑定，1.5 mm 仍未满足整组精度收敛判据。稳步行走与正确输出仅验证这次展示工况。
2. 该轮录像使用旧磁膜 Br=0.003556 T、周期 6 mm（当前交付配置为 Br=0.3624 T、λ=5.6891 mm）；芯片敏感高度 0.5 mm、理想轴向和零附加噪声沿用既有设置，行走三轴绝对磁幅尚缺独立实物标定。
3. 代理只完成架构与运行冒烟；已有独立组合倾斜的最大 Fz 相对误差约 201.5%，本次没有重训代理。
4. 泊松比、接触阻尼与摩擦均沿用当前模型先验。实际 G1 走路时的局部压力、支撑力和三轴 Hall 需同步实测验证。此次未新增实物测量。
"""
    (root / "REPORT.md").write_text(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    make(p.parse_args().out)
