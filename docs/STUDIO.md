# FR3 三维抓取与 GPU 调优

基于公开版 v0.3.1。Linux x86-64、CUDA 12.x、Python 3.12。保持原 FEM 网格、材料、接触、时间步、磁学、物理验收门和独立 CPU 审核。请按 README 安装主依赖，再额外安装网格工具。仅在受信任的单机环境使用。

## 启动

在仓库根目录执行。换 GPU 时先确认新卡和驱动受所装 CUDA 工具链支持，重新编译。原生架构由 CMake 选择。

```bash
source .venv/bin/activate
python -m pip install -r requirements-mesh.txt
bash apps/build.sh
bash tools/studio.sh
```

在 Linux 图形桌面的 WebGL2 浏览器中打开 http://127.0.0.1:8765/ 。可以指定 `bash tools/studio.sh --port 8766`。服务只监听本机，网页和 Three.js 均离线提供。远程桌面也可经 SSH 端口转发。端口没有身份认证，不要公开到网络。仅加载可信文件。退出服务用 Ctrl+C，任务进程组也会被终止。

## 从 STL 到抓取

1. 先点“示例”试用 50 g 圆柱，再导入自己的封闭 STL。文件上限 20 MiB、30 万面，最长边范围 1–500 mm。指定文件坐标单位和实际质量。先检查预览中的尺寸。绑定时会复核拓扑、自相交等。凹形物体须确认桌面接触采用凸包近似，指垫接触仍走原始三角面 Pure IPC。桌面支承对空腔敏感或质量分布不均时应单独建立含惯量和凸分解的物体 manifest。
2. “在模型上选取两个夹持点”后依次点选相对的面。可在两次选取之间拖动旋转相机。两点中点为原始模型坐标系下的抓取中心，连线对齐世界 Y 轴。也可以修改中心和 XYZ 欧拉角。变换为 `world_mm = R @ (stl_mm - center_mm)`，世界原点在初始夹爪中心。换抓取方向会旋转工件相对于重力及桌面的姿态。系统用变换后全物体包围范围设置夹爪初始开度和桌高，半宽不超过 32.6 mm。两点是意向位置，实际接触由 FEM 决定。
3. 输入每指目标夹持力，范围 (0,70] N。生成 2–64 个时间与 XYZ 位移节点。第一点是夹紧结束时间，至少 100 ms，位移为零。拖动紫点可在当前视平面修改后续路点，也可直接编辑数值。直线段限 350 mm/s，相邻时间至少 10 ms，X/Y 限 ±100 mm，Z 范围 0–100 mm。首段移动期间渐进补偿载荷重力，末点后保持。此入口采用 FR3 固定初姿和末端定向平移，未实现任意六轴接近、绕障、动态旋腕或松手。
4. “预演”只显示目标。点击“运行仿真”后，界面发起 GPU 作业，同一服务一次只执行一个作业。停止会终止当前组，重跑生成新目录。默认 1 ms 步长，至少运行 1650 ms。既有 smoke 验收从 650 ms 开始，要求保持至少 1 秒，全部样本抬升 ≥30 mm、物体离桌、两指承载且竖直相对滑移 <1 mm。自定义轨迹未达到此任务标准时，即便求解完整也会显示抓取未通过。
5. 结果回放按约 10 ms 抽帧展示自由物体位姿、双指中点、开度和力，指垫是简化刚性外形。完整力、Hall、残差、时间见结果 JSON。浏览器“导出方案”含原 STL 和参数，可重新载入。作业地址含 ID，刷新复查原任务。结果存于 `runs/studio/<id>/`，config.json 保存原始 SHA256、拓扑检查和命令参数，另存原文件、变换后的 object_mm.stl、trajectory.json、求解报告、replay.json 和日志。原始文件不覆盖。

## 性能与显存

```bash
source tools/env.sh
"$PY" apps/autotune.py info
"$PY" apps/autotune.py all --force --steps 80 --repeat 2
```

- 三维界面默认开启。FR3 外部 STL 和 G1 行走命令行会在无匹配缓存时首次测量。库调用不隐式启动长基准。调优使用默认圆柱和 G1 平地作为代表短窗。每档在独立子进程进行，相邻轮次倒序。FR3 比较原诊断、合并诊断及双垫串行，G1 比较两种诊断。未改网格、步长、力学求解器精度或 Hall 频率。参考失败、参考两轮数值不一致、GPU 预算不足时停止。其他配置若进程失败、拒步或校验哈希不一致则剔除。
- 选择分数取每轮去掉预热后的 65% 步均时加 35% P95 的中位数，包含控制、诊断和落盘。短窗仅校验数值与耗时，不声称满足完整抬升或行走任务。接近的配置可能互换排名。结果是候选集内实测选择，不保证对所有 STL 或 GPU 全局最优。
- 缓存按 GPU UUID、驱动、运行时、CuPy、架构、任务族、原生二进制与关键源码配置摘要隔离。硬件报告包括显存、SM、实测 FP64 GEMM 和设备内复制带宽。缓存见 `cache/autotune/`，每轮记录见 `runs/autotune/`。调优时避免其他占卡任务。通过 CUDA_VISIBLE_DEVICES 选择单卡，未实现跨卡拆分求解。
- 默认预留总显存 12% 且至少 768 MiB。可用 TACTILE_RESERVE_MIB、TACTILE_BUDGET_MIB 调整。紧张时回收空闲 CuPy 内存。每指/足 cuDSS 主工作区按预算选 128、256 或 512 MiB 上限，按需申请，辅助池上限为一半。内存采样按 20 步进行，短时峰值可能漏计。预算对基准和配置筛选生效，不构成全进程显存硬隔离。默认窗口不能担保大网格内存足够。
- TACTILE_AUTOTUNE=0 可禁用自动调优与缓存。TACTILE_PAIRED_METRICS=0 和 TACTILE_STREAM_CHECKPOINT=0 分别回退逐垫诊断、每 20 步全量写盘。合并路径由 C++/CUDA 在两个已有流执行雅可比诊断，经事件汇合后单次拷回六个标量，复用锁页缓冲。增量模式每 20 步追加 progress.jsonl，500 步间隔和退出时保存主 JSON，正常结束后的主报告含全部帧。时间统计区分求解步 wall_ms、包含诊断和周期写盘的 performance.loop_ms、以及外部测量的完整进程时间。

## 前端依赖

`studio/three.js` 使用 three 0.174.0 的模块、OrbitControls 和 STLLoader，通过 esbuild 0.25.1 构建。见同目录 THREE-LICENSE.txt。浏览器测试脚本在 `studio/check.cjs`，安装 Playwright 及 Chromium 后，在本机空闲服务上从仓库根目录运行。Linux 发布记录见 [验证结果](STUDIO_CHECKS.md)。

### 重新构建前端依赖和运行界面测试

正常使用无需安装 Node.js。修改 Three.js 入口时可以在仓库根目录按以下步骤重新生成，测试前请启动空闲的默认端口服务。

```bash
npm install --prefix tmp/ui three@0.174.0 esbuild@0.25.1 playwright
export NODE_PATH="$PWD/tmp/ui/node_modules"
tmp/ui/node_modules/.bin/esbuild studio/vendor.js --bundle --format=esm --minify --outfile=studio/three.js
tmp/ui/node_modules/.bin/playwright install chromium
node studio/check.cjs
```

调优的所有候选默认使用相同的增量写盘策略。选择 reference 仅表示使用原先逐垫诊断。三维界面的“重新调优”会按当前预算重新测试 FR3。性能与显存设置随方案保存。
