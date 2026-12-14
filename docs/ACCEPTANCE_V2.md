# 全阶力磁验收 V2

P0 只验证判定函数和重复性。执行 `pytest -q tests/test_acceptance_v2.py`。
实物精度在 V01–V04 完成前为**未定**。未经 P1、P2 验证的参照不得用于性能排序。

## D5 联合门

每侧、每帧对齐芯片、坐标系、单位与空载基线，使用三轴 ΔB。
A 为参考形变与参考磁算子，B 为工作形变与参考磁算子，C 为参考形变与工作磁算子，
D 为工作形变与工作磁算子。先做向量差，对全组展平后取 L2 范数。
以下条件须同时成立。

- ‖D−A‖ / ‖A‖ ≤ 3%。
- ‖D−B−C+A‖ / ‖A‖ ≤ 2%。
- 强芯片逐芯片三轴相对误差的 P95 ≤ 5%。参考幅值至少为该侧该帧最大值的 10%，
  且超过事前给定的绝对底线。无强芯片时标为不适用，不能记通过，另报绝对差。

## D6 确定性硬门 R2

固定同一二进制、资产、绑定、控制输入和完整帧序。逐项比较 qpos、两侧六维力与力矩、
Hall 全部通道（含保持值）的形状、数据类型及 C 序原始字节。须全部有限且三项最大绝对差
均为零。正负零的字节差也算失败。任何加速引入差异，立即撤回。
时间和元数据另报。稀疏视频帧不能替代全轨迹。

## 单环境速度三层门

单次完整轨迹的有效步数除以总墙钟秒数 ≥ 20，逐步 P99 ≤ 200 ms，单帧 ≤ 2 s。
完整墙钟包含到期 Hall、重试、同步、控制及约定输出。独立离线核验和渲染另计。
按 NumPy 线性分位计算。必须给全程 P50、P99、均值、最慢帧号与耗时、源 JSON 及 git SHA。
超过 2 s 逐帧标记 failure_class=budget 并留存原始状态，分类不能豁免超时。
传入 elapsed_s 时按全窗与逐步总和中较长者计，只有局部 wall_ms 时只作诊断。
速度目标不作为 P0 物理重复性的替代判据。

## D1 预置

max_J 为当步所有四面体体积比的最大值。P0 仅透传报告，缺失记 null，
不推断、不判负。现有 min_J、间隙、力容差和 dh 不变。P0 不改 ABI、GPU 归约或求解路径。

## v1.0-rc1 验收签核索引

实物精度 **未定**。签核对象为本地候选版本及列明的可复现实验。原始记录均相对 linux-mesh 仓库根目录，历史数据另行提供。

| 波次 | 验收范围 | 依据 |
|---|---|---|
| A | P1-R 结局 3，生产网保持不变，D2 回退、P3-0 速度上界 | `runs/WAVE4_V2_P1R_ALPHA10_20261214/SUMMARY.md`、`runs/WAVE4_V2_P30_20261213/SUMMARY.md`、`runs/WAVE4_V2_P2_20261213/SUMMARY.md` |
| B | 保留 P3-1，P3-2 两平台倍数门失败，保留两条 CUDA 故障 | `runs/WAVE4_V2_WAVEB_P31_P32_20261214/SUMMARY.md`，同目录 p31_ab.json、p32_scaling.json |
| C | 盲测 13/25，坡面分臂裁决，绕柱失败和修复前 R2 记录 | `runs/WAVE4_V2_WAVEC_P4_20261214/SUMMARY.md`，同目录 p41_blind_ycb.json、p42_slopes.json、p43_cable.json |
| D | P3-1 前后 A/A、线缆终态、独立编译、合并与标签核验 | `runs/WAVE4_V2_WAVED_P6_RC1_20261214/SUMMARY.md`，同目录 cable_det_audit.json、reproduce_manifest.json、integrity.json、git_merge_verify.txt |

### 复现条件

使用带 Wave4 基线历史的干净 Git 仓库、CUDA 12.x 工具链（≥12.3）、可见 NVIDIA GPU、CMake ≥3.24 和项目依赖环境。可用 `PY` 指定已安装 requirements、开发及网格依赖的 Python。默认读取相邻 `tactile_delivery_check_20261210/venv/bin/python`，缺省时使用 PATH 中的 python3。将 nvcc 放入 PATH 或仓库的 toolchain/bin。新检出需通过 `TACTILE_RUNS_ROOT` 指向配套只读 runs 根目录。四份封存清单及其原件、V2 静态夹具、Wave 3B 下坡冲击记录及地形、香蕉与 Pure OFF 探针、Pure OFF 参考数组均在其中。脚本不下载历史数据。

```sh
repo=/mnt/hand-magnet-data/hand-magnet-force-data/tactile_sim
export PY=/mnt/hand-magnet-data/hand-magnet-force-data/tactile_delivery_check_20261210/venv/bin/python
export TACTILE_RUNS_ROOT="$repo/runs"
"$repo/tools/reproduce_delivery.sh" --out-dir "$(mktemp -d /tmp/tactile_rc1.XXXXXX)"
```

省略 --out-dir 时自动创建临时目录。输出首行给出位置。在该目录执行 `sha256sum -c SHA256SUMS`。以 reproduce_manifest.json 的 passed 与各步骤结果为准。独立导出的源码和构建保留在 source 中，历史 XML 仅在副本中重定位。复现入口和 Python 实现分别记录摘要。每趟的 wall_ms 分布不含 CPU 离线复算与归档耗时。

### release_ready 判据

仅在下列条件同时成立时写入 true。

1. 干净分支保留 P3-1。发布树不跟踪 runs 或 deliverables。相对旧 main 只允许删除旧归档索引。封存文件 5/5、四份历史清单 1,848/1,848、编译零 fast math、相对 Wave4 基线热路径零新增指定网格字面量。
2. 独立编译三个目标，CTest 16/16、pytest 全绿且不跳过归档冲击用例，Pure OFF 四数组与冻结参照逐字节一致。
3. 香蕉 Pure IPC、G1 平地 Plane 和 +1° 解析面各 64 步双跑，双侧 CPU 独立复算力差 ≤1e-9 N，D2 状态与采样节拍匹配。短窗只检查数值完成、R2 与抽样复算。未到持握或绕柱任务终点时 CLI 可返回 2，数值拒步、缺帧或错误不能通过。
4. 线缆以 Wave D 专项报告和[能力矩阵](CAPABILITY_MATRIX_V1.md)的终态为准。仅已修通版本要求 600 步短窗及 11,600 步 dual0 全段 R2，绕柱失败独立保留。
5. 本地 main 合并后再核验测试、封存、工作树及 tracking refs。附注标签的 `v1.0-rc1^{commit}` 必须等于 main，标签对象单独记账。禁止推送。

通过签核不代表盲测全过、台阶或陡坡可用、P3-2 达标、满足单环境速度承诺或实物标定完成。以[外部导入指南](EXTERNAL_IMPORT_GUIDE.md)限定部署域。
