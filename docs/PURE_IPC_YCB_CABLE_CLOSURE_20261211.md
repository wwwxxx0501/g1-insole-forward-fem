# Pure IPC / YCB / 电线闭环复测（2026-12-11）

**判定：指定3件YCB均完成1700步、动作与CPU8/8通过；阶段A速度前置门通过；阶段C松爪后≥90°保角仍UNPASSED，整项任务不能称全绿。**

仓库 `/mnt/hand-magnet-data/hand-magnet-force-data/tactile_sim`；分支 `codex/pure-ipc-speed-20261210`。起点9295ed4；实现提交9146ae5（A1）、c4b0aba（初值）、c7488c7（初值可行性/2段连续化）、e0a7c88（显式材料候选）。代码终点 `d2ab2404c9681d554c43c9ae777241486b55fe61`。本报告另提交；不push，不改V1/V2，不开WaveF。

## A｜同配置增量A/B

所有数值为毫秒，统一P50 / P99 / Mean。mustard10同一冻结pre135起步连续10步、同45mm命令；圆柱同1700步/1ms/原参数。记录的是应用计时块（含控制、mj_step；保存/部分诊断按原协议在块外），不是把全过程日志/离线CPU/渲染相加的吞吐。离线50FPS不代表求解FPS。RTX3060 12GB单计算作业串行，允许空闲图形上下文；采样见gpu_during_ycb.csv。

|阶段|工况|P50 / P99 / Mean ms|CPU|来源JSON|
|---|---|---|---|---|
|baseline9295|C1_33|140.13 / 371.69 / 137.99|True / 8|`runs/PURE_IPC_CLOSURE_20261210/after/C1_33/mesh_static.json`|
|baseline9295|C1_full|163.94 / 331.42 / 152.62|True / 10|`runs/PURE_IPC_CLOSURE_20261210/after/C1_full/mesh_static.json`|
|baseline9295|C2_full|157.82 / 413.16 / 172.52|True / 10|`runs/PURE_IPC_CLOSURE_20261210/after/C2_full/mesh_static.json`|
|baseline9295|C3_full|187.81 / 514.07 / 184.03|True / 10|`runs/PURE_IPC_CLOSURE_20261210/after/C3_full/mesh_static.json`|
|baseline9295|cylinder1700|104.24 / 269.83 / 99.51|True / 8|`runs/PURE_IPC_CLOSURE_20261210/after/cylinder1700/smoke_1700_closure.json`|
|baseline9295|mustard10|2568.57 / 2895.99 / 2494.01|True / 2|`runs/PURE_IPC_CLOSURE_20261210/after/final_mustard10/smoke_145_final.json`|
|A1|C1_33|136.59 / 363.14 / 135.89|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A1/C1_33/mesh_static.json`|
|A1|C1_full|158.23 / 330.81 / 150.15|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A1/C1_full/mesh_static.json`|
|A1|cylinder1700|95.82 / 255.13 / 92.99|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A1/cylinder1700/smoke_1700_A1.json`|
|A1|mustard10|2409.21 / 2915.21 / 2390.46|True / 2|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A1/mustard10/smoke_145_A1.json`|
|A2|C1_33|137.91 / 363.26 / 135.51|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/C1_33/mesh_static.json`|
|A2|C1_full|160.97 / 331.46 / 149.99|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/C1_full/mesh_static.json`|
|A2|C2_full|162.98 / 394.54 / 171.20|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/C2_full/mesh_static.json`|
|A2|C3_full|186.05 / 507.44 / 181.51|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/C3_full/mesh_static.json`|
|A2|cylinder1700|98.36 / 246.12 / 95.23|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/cylinder1700/smoke_1700_A2.json`|
|A2|mustard10|2423.62 / 2876.51 / 2373.24|True / 2|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/mustard10/smoke_145_A2.json`|
|A3_pose|C1_33|139.45 / 379.46 / 138.08|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/C1_33/mesh_static.json`|
|A3_pose|C1_full|161.97 / 330.93 / 153.03|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/C1_full/mesh_static.json`|
|A3_pose|C2_full|171.33 / 389.92 / 168.11|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/C2_full/mesh_static.json`|
|A3_pose|C3_full|178.37 / 511.80 / 185.32|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/C3_full/mesh_static.json`|
|A3_pose|cylinder1700|47.27 / 99.51 / 47.03|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/cylinder1700/smoke_1700_A3_pose.json`|
|A3_pose|mustard10|171.49 / 291.35 / 189.77|True / 2|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/mustard10/smoke_145_A3_pose.json`|
|A_final|C1_33|137.61 / 381.79 / 137.35|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/C1_33/mesh_static.json`|
|A_final|C1_full|163.95 / 334.76 / 153.21|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/C1_full/mesh_static.json`|
|A_final|C2_full|172.83 / 392.48 / 169.29|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/C2_full/mesh_static.json`|
|A_final|C3_full|182.52 / 521.59 / 189.18|True / 10|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/C3_full/mesh_static.json`|
|A_final|cylinder1700|47.41 / 101.97 / 47.21|True / 8|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/cylinder1700/smoke_1700_A_final.json`|
|A_final|mustard10|172.02 / 286.31 / 189.29|True / 2|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/mustard10/smoke_145_A_final.json`|

基线归档原日志运行时HEAD记作967bc67+当时待提交源码，后封板9295ed4；不是重写旧日志的SHA。A1/A2/A3试验也有提交前运行：原运行SHA、二进制SHA、源码快照保留；A_final已在c7488c7实现上复测。完整源SHA/输入见原JSON及provenance。C1/C3几乎没有提速（最终C1_full均值较归档+0.39%，C3+2.80%），不能把圆柱收益泛化给所有静态曲线。

保留A1小网Cholesky优先及有界512槽扫描。A2相对对角CCD Trust约2373ms/步、圆柱约95ms，不能带来稳定收益，已撤销；局部压力坐标初值试验也撤销。胜出的是完整刚体坐标传输初值：保持已提交位移/摩擦历史不变，严格CCD与原始FP64残差择优；非法初值修复必须重新认证整个面凸包。新f245/f247边界采用一次有界2段位姿连续化，未增大12×96上限；中间位姿不提交历史，只有原始终点的精确未滞后FP64残差通过才发布。未改变r、E、摩擦、dh、max_N，也没有保留A2的对角移位。

### 同窗口逐段账

GPU两垫事件累计均值；它们可重叠且部分包含宿主封装区间，不能直接相加当端到端Wall。CCD三列为CCD GPU事件/host提交/Cholesky host等待；宿主等待可能涵盖已列GPU工作，不能再加一次。完整每帧/每轮trace见各profile.json。

|阶段|native P50/P99/Mean|每垫总轮数均值|Geometry/Residual/Tangent/Analysis/Factor/Backsolve/Witness/Transfer（ms）|CCD三列（ms）|来源|
|---|---|---|---|---|---|
|baseline9295|2566.12 / 2893.92 / 2491.54|60.1/64.7|647.93 / 498.56 / 40.75 / 6.77 / 34.87 / 397.73 / 2.62 / 10.04|804.97 / 0.88 / 34.95|`runs/PURE_IPC_CLOSURE_20261210/after/final_mustard10/profile.json`|
|A1|2406.20 / 2912.13 / 2387.39|65.2/66.4|668.68 / 507.85 / 42.29 / 7.03 / 238.62 / 35.69 / 3.03 / 11.47|832.17 / 1.06 / 279.19|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A1/mustard10/profile.json`|
|A2|2420.95 / 2873.84 / 2370.58|79.6/69.2|729.15 / 592.18 / 47.97 / 6.23 / 293.29 / 43.37 / 2.95 / 11.15|590.29 / 0.90 / 344.25|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A2/mustard10/profile.json`|
|A3_pose|170.95 / 290.90 / 189.17|6.9/9.3|59.87 / 59.55 / 4.84 / 6.53 / 26.86 / 3.97 / 0.59 / 1.14|17.48 / 0.12 / 30.32|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A3_pose/mustard10/profile.json`|
|A_final|171.51 / 285.86 / 188.74|6.9/9.3|59.07 / 60.14 / 4.92 / 6.34 / 26.58 / 3.88 / 0.52 / 1.10|17.58 / 0.10 / 30.61|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/A_final/mustard10/profile.json`|

### 最终静态曲线与独立CPU

|曲线|全部58状态最大力误差 / F_1mm|CPU保存态|最差CPU节点残差N|最差力差N / 力矩差Nm|
|---|---|---|---|---|
|C1_full|0.038734% (<1%)|10/10|7.58e-07|2.15e-12 / 1.69e-14|
|C2_full|0.016258% (<1%)|10/10|8.92e-07|4.05e-13 / 5.2e-15|
|C3_full|0.673490% (<1%)|10/10|5.81e-07|1.02e-13 / 2.58e-16|

解析参考为原始dh=.005mm的同深度归档全曲线，路径见metrics；未改参考网/接触厚度来凑数。静态max_N=1e-6N、在线max_N=1e-3N，L2/正间隙/正J与未滞后终判均保持。

## B｜3件完整自由抓取

|物体|步数 / 动作 / CPU|P50 / P99 / Mean ms|最大抬升 / 末态 mm|稳持s / 稳持相对移位mm|最大每指夹力N|运行SHA|
|---|---|---|---|---|---|
|golf|1700 / True / 8/8|34.09 / 68.32 / 34.03|47.88 / 44.22|1.051 / 0.036|3.00|`c4b0ababa3f1ffaf2b9fb5b63d5858f8be2d5f2a`|
|sugar|1700 / True / 8/8|36.06 / 164.98 / 46.10|38.06 / 34.98|1.051 / 0.142|14.06|`c4b0ababa3f1ffaf2b9fb5b63d5858f8be2d5f2a`|
|mustard|1700 / True / 8/8|50.36 / 1023.65 / 120.06|34.16 / 30.72|1.051 / 0.665|18.14|`c7488c7e0af2201552cf7458b7fec5406185bc3a`|

芥末瓶45mm原轨迹已数值完成1700步、CPU8/8且稳持通过，但最大抬升26.60mm，动作明确失败。仅把手爪抬升命令45→55mm后通过≥30mm门，质量603g、材料、接触/摩擦、残差/评分不变。55mm是**动作控制补测，不能混称与45mm同轨迹速度A/B**；原失败结果与f245/status2、f247/status7全部保留在YCB_attempts。没有只抬迭代上限。芥末瓶P99仍约1秒，不能宣称全场景实时或完全消除尾延迟。

|物体|CPU最大残差N / 力差N / 力矩差Nm|min_J / min_d mm|原生指垫力 / 悬空末1s桌面力N|全窗桌面原生力峰值N|overflow|原JSON|
|---|---|---|---|---|---|---|
|golf|0.000875 / 2.74e-12 / 1.25e-14|0.867908 / 1.97e-05|0 / 0|0.5121|0|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/golf/smoke_1700_rigid_seed_golf.json`|
|sugar|0.000385 / 5.08e-12 / 5.42e-14|0.654236 / 0.00274|0 / 0|6.1199|0|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/sugar/smoke_1700_rigid_seed_sugar.json`|
|mustard|0.000858 / 6.79e-12 / 8.26e-14|0.688938 / 0.00254|0 / 0|8.0595|0|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/mustard_lift55/smoke_1700_lift55.json`|

**桌面口径不隐瞒**：初始真实桌面承重必为非零，物体抓起后的悬空末1s为0。未删除CoACD4/8与桌面8/4、未关闭桌面。若将“native_table_N=0”理解为包括拾取前的**全窗**硬门，该字面门仍UNPASSED；本报告没有把全窗非零改写成0。触觉始终使用原三角形，visual0/0，不做静默凸包替代；环境代理与来源见object_manifest/mesh_geometry。overflow是持久致命锁，保存审计行均0，未以溢出降级继续。

原始独立CPU复核是保存状态上用NumPy重装配材料/接触力与力矩，不是第二条独立动力学轨迹；24个YCB保存态全部通过，不冒称1700×3帧逐帧CPU。

## C｜材料候选：数值完成，保角未通过

legacy默认质量/刚度/阻尼/原V形弹簧参考保留，旧新legacy生成XML逐字节一致（C/preflight/result.json）。新--cable-material real_copper_pvc显式选择候选：自然球关节参考为直态，初始qpos仅作V形摆放；按线密度重设质量并等比例缩放原几何转动惯量，新模式端部人为拉力全程0。只保留原有世界固定link_0，未增加锚点/挡柱、未关重力、未改软垫或门槛。

下面都是参数先验，不是对目标实物完成辨识：MuJoCo每DOF frictionloss为关节干摩擦，能提供有效弯曲内耗/滞回近似，**不能当作完整铜塑性本构**。没有目标线材称重/弯矩–曲率卸载环，不能声称选到了唯一真实参数。依据与官方文档链接见C/MATERIAL_BASIS.md。

|组|总质量g|K Nm/rad / frictionloss Nm / damping Nms/rad|腕轨迹角度/半径倍率|最大/末态接触角°|CPU|指垫–柱最小间隙mm|末1s保角|
|---|---|---|---|---|---|---|---|
|原弹簧基线|6.774|.006 / 0 / .00018|175° / 原门控|115.19 / 8.94|10/10|见旧JSON|未通过（旧5.3s仅约.5s松手观察）|
|mid_zero|15.0|0.0006 / 0.003 / 0.00045|175° /None|119.27 / 0.00|10/10|14.935|False|
|low146|13.5|0.0008 / 0.002 / 0.0003|146° /1.03（撤回的控制试验）|120.94 / 0.00|10/10|16.179|False|
|midradius|15.0|0.0006 / 0.003 / 0.00045|175° /1.25|51.89 / 0.00|10/10|16.180|False|
|high146|16.5|0.0004 / 0.004 / 0.0006|146° /1.03（撤回的控制试验）|124.22 / 0.00|10/10|16.173|False|

三个材料组均完成11600半毫秒步（5.8s）、CPU10/10、拾起抬升>30mm、落台松手、native_finger_N=0、J/d>0、无出口挡柱；但末态接触角均0°，未达到≥90°，不得称“电线闭环已完成”。原10600步5.3s在约4.8s才松开，仅有.5s观察；显式延长到5.8s是补足松爪后1.0s，不是偷偷减门。中间试验mid保留过.6N初始端拖拽，不符合本轮无额外力要求，单列保留、不列为合格候选。

high/low使用同一146°/1.03路径，可作两材料组对照；mid原路径与它们不是材料单因对照。额外半径1.25试验峰值降至51.89°，修改角度也未保住末角；这些控制开关已撤出生产脚本。快照/命令/失败视频可复现诊断，不混入正式默认。mid原路径另有指垫–柱14.935mm<15mm的未过项；high/low为16.17mm，但仍保角失败。独立全接受帧几何检查见high146_clearance_audit.json，材料本身仍需实物加载/卸载数据与合适迟滞/塑性模型，不以改评分或夹具强行凑通过。

## 回归、封存与视频

CTest14/14；Env默认/Pure各4/4；FR3 STL与G1示例CPU通过（G1仅2步接口例程，非本轮新增完整行走）。OFF冻结4数组逐位一致。旧3组证据687+252+327个文件均0变化，V1/V2 SHA相同，正式configs/profiles未改；详见readonly_verify.json、regression/jobs.json、OFF/final.json。Pure IPC仍显式开关，未冒然升全局默认。

运行示例：
```bash
source tools/env.sh
TACTILE_MESH_PURE_IPC=1 TACTILE_PURE_RIGID_SEED=1 "$PY" apps/fr3_grasp.py smoke 1700 \
  --object-manifest assets/ycb/reduced_006_mustard_bottle_6k/manifest.json \
  --mesh-subdiv 12 --mesh-lift-mm 55 --clean64 --output runs/my_new_case
```

视频为离线1920×1080/50FPS/H264/yuv420p，真实皮肤载荷/压力中心/18芯Hall/受力曲线，无载荷箭头；全部帧解码及抽帧检查见video_qa.json、qa/，不计入仿真计时。

|类别|视频路径|动作|
|---|---|---|
|正式动作|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/videos/smoke_1700_rigid_seed_golf_c4b0aba.mp4`|True|
|正式动作|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/videos/smoke_1700_rigid_seed_sugar_c4b0aba.mp4`|True|
|正式动作|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/videos/smoke_1700_lift55_c7488c7.mp4`|True|
|失败诊断（非成功交付）|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/videos/diagnostics/high146_24_dual1_c4b0aba.mp4`|False|

附：发现旧电线记录器先hash初始ET XML、再用MuJoCo规范XML覆盖同一路径的顺序缺陷。未来记录已修复为先规范化再hash；原始日志未篡改，source/precanonical/重建三份初始XML、与五个原始记录全部哈希匹配，scene_hash_audit.json同时给出交付XML哈希。新的40步半毫秒记录器冒烟仅验证哈希/CPU2/2，不当作绕线成功；详见recorder_smoke/audit.json。


失败电线视频的短SHA是运行时基线HEAD+cand源码，精确脚本见C/high146/tested_script.py及原JSON inputs SHA；不是把撤回控制试验冒充干净提交。其余每条视频关联自身运行SHA和JSON，不能把旧运行统一改写成最后报告提交。

所有本轮原始结果、失败快照、撤销源码、命令/JSON/视频保存在本独立目录；SUMMARY/metrics、provenance及SHA256SUMS提供入口。尚未完成的是“无挡柱松手后≥90°稳定保持1s”，以及芥末瓶秒级P99优化；本轮没有声称任意STL均实时、没有新封V3包、没有自动推进WaveF。
