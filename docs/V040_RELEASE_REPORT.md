# v0.4.0 正向物理模型发布评估

## 2026-12-12 · Wave 3D 最终认证

正式轨迹在门槛和两条 3° 斜坡发生拒步。按条件发版规则，工作保留在开发分支，main 保持 0956980，v0.4.0 未打标，未推送。YCB 累计 7/7，其中本轮重跑三件官方留出扫描。证据快照的提交与文档归档提交分别见 metrics.json 的 head 和 documentation_commit。

证据快照时间 2026-12-12T13:31:20.333043+08:00。工作分支 HEAD `9de8806400278b3edbe634d3f9a152ca828ee54b`，主分支 `09569804eaae5e5d75ffc5262b740e53cd87450a`。

**发布门尚未全部通过。**

|门禁|结果|证据摘要|
|---|---|---|
|G1 历史端点|通过|5/5 个端点，CPU 10/10|
|threshold|未通过|955/1500 步，CPU 4/4 已抽检，目标 8 项，StepRejected('endpoint continuation failed, status 8')，双脚过远边 False|
|strict_threshold|通过|64/64 步，CPU 4/4 已抽检，目标 4 项|
|gentle_up|通过|1500/1500 步，CPU 8/8 已抽检，目标 8 项，前进 0.2353 m，换板 18 次，换板当步力 0.0 N|
|gentle_down|通过|1500/1500 步，CPU 8/8 已抽检，目标 8 项，前进 0.3467 m，换板 26 次，换板当步力 0.0 N|
|up|未通过|930/1500 步，CPU 4/4 已抽检，目标 8 项，StepRejected('endpoint continuation failed, status 7')|
|down|未通过|984/1500 步，CPU 4/4 已抽检，目标 8 项，StepRejected('endpoint continuation failed, status 6')|
|010_potted_meat_can|通过|1700/1700 步，目标夹力 9.07425 N，末帧抬升 34.220 mm，CPU 8/8，终止 None|
|011_banana|通过|1700/1700 步，目标夹力 4.00000 N，末帧抬升 34.301 mm，CPU 8/8，终止 None|
|061_foam_brick|通过|1700/1700 步，目标夹力 4.00000 N，末帧抬升 35.206 mm，CPU 8/8，终止 None|
|058_golf_ball 历史认证|通过|原工况 1700 步，CPU 8/8，运行 SHA c4b0ababa3|
|004_sugar_box 历史认证|通过|原工况 1700 步，CPU 8/8，运行 SHA c4b0ababa3|
|006_mustard_bottle 历史认证|通过|原工况 1700 步，CPU 8/8，运行 SHA c7488c7e0a|
|025_mug_handle_up_equivalent 历史认证|通过|原工况 1700 步，CPU 8/8，运行 SHA 3ca3867a36|
|12 N 杯侧握|通过|{'kind': 'slip', 'status': None, 'side': None, 'frame': 457, 'detail': 'Observed payload drop beyond the existing 25 mm jaw-relative gate.', 'committed': True, 'policy': 'structured_stop'}|
|ctest|通过|16/16 Test #16: g1_pure_static_binding ...........   Passed    3.96 sec  100% tests passed, 0 tests failed out of 16  Total Test time (real) =  10.51 sec|
|pytest|通过|  /mnt/hand-magnet-data/hand-magnet-force-data/tactile_sim/adapters/python/g1_mg/binding.py:89: RuntimeWarning: MG history reuse is qualified for Plane only; using fresh factors for mesh     warnings.warn("MG history reuse is qualified for Plane only; using fresh factors for "+kind,RuntimeWarning)  -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html 38 passed, 1 warning in 43.17s|
|flat1|未通过|5000/5000，CPU 8/8，相对同序 Wave 3A 三项耗时变化 % {'p50_ms': 2.038616383431857, 'p99_ms': 0.5217899284658323, 'mean_ms': 3.787458961176915}|
|flat2|未通过|5000/5000，CPU 8/8，相对同序 Wave 3A 三项耗时变化 % {'p50_ms': 1.9223240547723286, 'p99_ms': 0.5853819539425764, 'mean_ms': 3.833996861882838}|
|flat3|未通过|5000/5000，CPU 8/8，相对同序 Wave 3A 三项耗时变化 % {'p50_ms': 1.955284464760343, 'p99_ms': 0.683930627320728, 'mean_ms': 3.7957503636471435}|
|Pure OFF、封存与编译选项|通过|逐项证据 regression/integrity.json|
|视频画面与仓库卫生|通过|逐项证据 runs/WAVE3D_G1_PURE_IPC_V040_20261212/final_visual_and_repository_audit.json|

## Wave 3D 验收记录

快照 2026-12-12T13:31:20.333043+08:00。工作分支 `codex/pure-ipc-speed-20261210`，HEAD `9de8806400278b3edbe634d3f9a152ca828ee54b`，main `09569804eaae5e5d75ffc5262b740e53cd87450a`。

## 同窗计时与独立复核

单位为毫秒。单帧回放统计单次从保存态发起的双脚求解。轨迹统计已接受步的在线计时。最后一列给出原始记录。

|工况|状态或接受/请求|P50|P99|全窗均值|最慢接受帧 / ms|CPU|运行 SHA|源 JSON|
|---|---|---:|---:|---:|---|---|---|---|
|down|f993 status 0|19376.527|19376.527|19376.527|f993 / 19376.527|2/2|794f24d9d5|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/projected_down/endpoint.json`|
|down_upright|f822 status 0|26652.457|26652.457|26652.457|f822 / 26652.457|2/2|794f24d9d5|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/projected_down_upright/endpoint.json`|
|threshold|f950 status 0|20106.337|20106.337|20106.337|f950 / 20106.337|2/2|326bff3765|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/projected_threshold/endpoint.json`|
|up|f739 status 0|1038.131|1038.131|1038.131|f739 / 1038.131|2/2|794f24d9d5|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/projected_up/endpoint.json`|
|up_upright|f873 status 0|455.431|455.431|455.431|f873 / 455.431|2/2|794f24d9d5|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/projected_up_upright/endpoint.json`|
|down|984/1500|296.795|3577.550|522.763|f980 / 16160.056|4/4|9ae157d4b3|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/terrain/down/walk_mode3_Z4B_calibrated_1500.json`|
|gentle_down|1500/1500|385.391|7018.598|698.441|f974 / 22658.423|8/8|31682f0cf1|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/terrain/gentle_down/walk_mode3_Z4B_calibrated_1500.json`|
|gentle_up|1500/1500|276.776|2990.386|556.707|f985 / 56801.484|8/8|7080e6a4d2|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/terrain/gentle_up/walk_mode3_Z4B_calibrated_1500.json`|
|strict_threshold|64/64|1486.233|8060.091|1824.983|f5 / 8686.460|4/4|7080e6a4d2|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/terrain/strict_threshold/walk_mode3_Z4B_calibrated_64.json`|
|threshold|955/1500|463.719|4144.019|948.768|f953 / 133475.503|4/4|794f24d9d5|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/terrain/threshold/walk_mode3_Z4B_calibrated_1500.json`|
|up|930/1500|143.858|2088.291|364.048|f854 / 44796.933|4/4|31682f0cf1|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/terrain/up/walk_mode3_Z4B_calibrated_1500.json`|
|010_potted_meat_can|1700/1700|38.435|190.080|45.216|f32 / 335.505|8/8|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/ycb/010_potted_meat_can/run/smoke_1700_010_potted_meat_can.json`|
|011_banana|1700/1700|35.803|129.373|39.641|f223 / 199.974|8/8|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/ycb/011_banana/run/smoke_1700_011_banana.json`|
|061_foam_brick|1700/1700|61.292|111.433|58.828|f42 / 168.045|8/8|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/ycb/061_foam_brick/run/smoke_1700_061_foam_brick.json`|
|mug_f457|1/1700|580.903|580.903|580.903|f457 / 580.903|0/0|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/ycb/mug_f457/smoke_1700_mug_f457.json`|
|flat1|5000/5000|45.109|851.003|91.296|f954 / 25977.219|8/8|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/regression/flat1/walk_mode3_Z4B_calibrated_5000.json`|
|flat2|5000/5000|45.099|851.563|91.337|f954 / 26020.616|8/8|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/regression/flat2/walk_mode3_Z4B_calibrated_5000.json`|
|flat3|5000/5000|45.081|851.381|91.323|f954 / 26006.886|8/8|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/regression/flat3/walk_mode3_Z4B_calibrated_5000.json`|
|058_golf_ball|1700/1700|34.085|68.323|34.030|f201 / 101.196|8/8|c4b0ababa3|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/golf/smoke_1700_rigid_seed_golf.json`|
|004_sugar_box|1700/1700|36.064|164.981|46.100|f15 / 196.368|8/8|c4b0ababa3|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/sugar/smoke_1700_rigid_seed_sugar.json`|
|006_mustard_bottle|1700/1700|50.357|1023.648|120.064|f301 / 1388.251|8/8|c7488c7e0a|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/mustard_lift55/smoke_1700_lift55.json`|
|025_mug_handle_up_equivalent|1700/1700|88.025|271.917|97.999|f376 / 503.694|8/8|3ca3867a36|`runs/WAVE2_V040_CLOSURE_20261211/mug_handle_up/smoke_1700_mug.json`|
|肉罐头 4 N 历史滑脱|476/1700|191.321|1441.385|472.032|f428 / 1575.507|2/2|e8f07b55d1|`runs/WAVE3C_STABILITY_V040_20261212/ycb/010_potted_meat_can/run/smoke_1700_010_potted_meat_can.json`|
|肉罐头仅按重加力|1700/1700|38.533|191.230|45.046|f32 / 322.347|8/8|1e06a91c6f|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/clamp_only/ycb/010_potted_meat_can/run/smoke_1700_010_potted_meat_can.json`|
|杯侧握 f457 末步另存态核验|1/458|579.924|579.924|579.924|f457 / 579.924|2/2|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/mug_f457_cpu/smoke_458_mug_cpu.json`|

## 工况边界

生产 Mesh 容差 0.003 N，严格窗和 Plane 容差 0.001 N。激活距离 0.005 mm。独立复核从保存态重装配，力与力矩差分别以 1e-9 N 和 1e-9 Nm 为门限。

G1 固定网格每脚 7,424 个表面三角形。每面 FaceCandidates 上限 256，Pure 哈希键上限 512，冻结摩擦列表上限 256。使用 64 槽快速核和 512 槽回退核，每块声明的静态共享存储分别约 2 KiB 和 16 KiB。溢出中止。单物理板认证尺度为 1..500 mm。

官方扫描件按原始锐棱 r=0 校验。3° 坡使用原始平地盲走策略，稳定前进需要地形感知控制的独立验证。逆向 Hall 控制保持冻结。

4 N 肉罐头滑脱历史 `runs/WAVE3C_STABILITY_V040_20261212/ycb/010_potted_meat_can/run/smoke_1700_010_potted_meat_can.json`。


## 与 Wave 3C 的同工况比较

表中 P50 / P99 / 均值 / 最慢接受帧均为毫秒。对比两次运行相同长度的已提交前缀。历史 CPU 数是整次保存态抽检数。Mesh 接触律和肉罐头的目标夹力分别见运行 provenance。

|工况|共同接受步|Wave 3D 四项|Wave 3C 四项|3C CPU|3C SHA|3C 源 JSON|
|---|---:|---|---|---|---|---|
|down|984|296.79 / 3577.55 / 522.76 / f980 16160.06|174.13 / 6250.29 / 757.33 / f983 82552.39|4/4|abef067d19|`runs/WAVE3C_STABILITY_V040_20261212/terrain/down/walk_mode3_Z4B_calibrated_1500.json`|
|gentle_down|1500|385.39 / 7018.60 / 698.44 / f974 22658.42|345.33 / 14677.45 / 1118.14 / f888 69974.42|8/8|abef067d19|`runs/WAVE3C_STABILITY_V040_20261212/terrain/gentle_down/walk_mode3_Z4B_calibrated_1500.json`|
|gentle_up|1500|276.78 / 2990.39 / 556.71 / f985 56801.48|217.60 / 14934.48 / 932.58 / f986 89290.77|8/8|abef067d19|`runs/WAVE3C_STABILITY_V040_20261212/terrain/gentle_up/walk_mode3_Z4B_calibrated_1500.json`|
|strict_threshold|64|1486.23 / 8060.09 / 1824.98 / f5 8686.46|1558.29 / 15466.89 / 2723.37 / f5 16678.58|4/4|abef067d19|`runs/WAVE3C_STABILITY_V040_20261212/terrain/strict_threshold/walk_mode3_Z4B_calibrated_64.json`|
|threshold|950|463.28 / 3271.09 / 635.44 / f5 8180.83|298.91 / 7151.98 / 720.57 / f948 19514.83|4/4|abef067d19|`runs/WAVE3C_STABILITY_V040_20261212/terrain/threshold/walk_mode3_Z4B_calibrated_1500.json`|
|up|930|143.86 / 2088.29 / 364.05 / f854 44796.93|98.61 / 6395.12 / 594.86 / f739 76219.84|6/6|abef067d19|`runs/WAVE3C_STABILITY_V040_20261212/terrain/up/walk_mode3_Z4B_calibrated_1500.json`|
|010_potted_meat_can|476|58.02 / 244.92 / 69.04 / f32 335.51|191.32 / 1441.38 / 472.03 / f428 1575.51|2/2|e8f07b55d1|`runs/WAVE3C_STABILITY_V040_20261212/ycb/010_potted_meat_can/run/smoke_1700_010_potted_meat_can.json`|
|011_banana|1700|35.80 / 129.37 / 39.64 / f223 199.97|35.78 / 125.67 / 39.78 / f231 210.08|8/8|e8f07b55d1|`runs/WAVE3C_STABILITY_V040_20261212/ycb/011_banana/run/smoke_1700_011_banana.json`|
|061_foam_brick|1700|61.29 / 111.43 / 58.83 / f42 168.05|61.37 / 112.34 / 58.71 / f42 168.49|8/8|e8f07b55d1|`runs/WAVE3C_STABILITY_V040_20261212/ycb/061_foam_brick/run/smoke_1700_061_foam_brick.json`|

## 地形终点与接受帧的区别

生产容差 0.003 N，严格窗 0.001 N。以下坐标来自最后接受步。拒绝步单列耗时，未计入接受窗的四项计时。

- down 在 f984 的右脚返回 status 6，拒绝步耗时 25.315 s。最后接受 f983 的骨盆高度 0.7706 m，两脚 Fz 为 146.8、249.4 N。

- threshold 在 f955 的右脚返回 status 8，拒绝步耗时 170.314 s。最后接受 f954 的骨盆高度 0.7859 m，两脚 Fz 为 161.7、840.3 N。

- up 在 f930 的左脚返回 status 7，拒绝步耗时 111.847 s。最后接受 f929 的骨盆高度 0.7948 m，两脚 Fz 为 318.9、0.0 N。

门槛在 x=0.172…0.208 m。50 Hz 鞋底见证的末次左右脚后缘/前缘分别为 −0.0955/0.1129 m 和 0.0373/0.2452 m。右脚前缘已越过远边，两脚后缘均未越过。f955 列输运初值的独立重装配有 6/9668/2651 个 VF/FV/EE 项，J=0.008814、d=0.000928 mm、最大残差 3.2542 N。详情见 diagnostics/current_geometry/threshold_seed.json。

3° 下坡 f984 的已提交变形直接放到请求姿态时，带符号间隙为 −0.5210 mm。把上表面随靶输运可得正间隙 0.00371 mm，但该初值最小 J=−2.53。最近固定节点距靶仍有 2.844 mm。几何初值的失败和物理摔倒分别记录。

3° 上坡 f930 的生产二进制冷启动单帧复算通过双脚复核。回放从归档 XML、位姿和变形恢复，重新绑定线性工作区；冷启结果不能补入原始连续轨迹。斜坡的 1080p 终止视频标出接受区间和末帧定格，解码帧数含定格。

## 可重现的附加实验

下表计时为双脚单帧回放。每个通过的单帧只有一个样本，P50、P99、均值和最慢接受帧耗时相同。拒步没有接受帧。实验库作为单独的二进制保存，源提交标识基线。

|试验|状态|P50 / P99 / 均值 / 最慢接受帧 ms|拒绝耗时 ms|CPU 通过/抽查|基线 SHA|源 JSON|
|---|---|---|---:|---|---|---|
|basal_down|0|164035.2 / 164035.2 / 164035.2 / f984 164035.2|—|2/2|8b6dd0f073|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/basal_down/endpoint.json`|
|basal_threshold|11|—|18028.0|0/0|1e06a91c6f|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/basal_threshold/endpoint.json`|
|colored_load_threshold955|8|—|170359.0|0/0|9ae157d4b3|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/colored_load_threshold955/endpoint.json`|
|colored_threshold955|8|—|170396.2|0/0|31682f0cf1|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/colored_threshold955/endpoint.json`|
|colored_up930|0|119340.9 / 119340.9 / 119340.9 / f930 119340.9|—|2/2|9ae157d4b3|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/colored_up930/endpoint.json`|
|control_down|6|—|25148.4|0/0|1e06a91c6f|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/control_down/endpoint.json`|
|control_threshold|8|—|170322.0|0/0|9ee48761d9|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/control_threshold/endpoint.json`|
|control_up930|0|89213.7 / 89213.7 / 89213.7 / f930 89213.7|—|2/2|9ae157d4b3|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/control_up930/endpoint.json`|
|final_basal_down|8|—|170373.3|0/0|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/final_basal_down/endpoint.json`|
|friction_threshold955|8|—|170360.2|0/0|7080e6a4d2|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/friction_threshold955/endpoint.json`|
|gated_basal_down|0|160572.6 / 160572.6 / 160572.6 / f984 160572.6|—|2/2|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/gated_basal_down/endpoint.json`|
|load_threshold955|8|—|170302.4|0/0|7080e6a4d2|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/load_threshold955/endpoint.json`|
|native_basal2_down|0|130486.0 / 130486.0 / 130486.0 / f984 130486.0|—|2/2|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/native_basal2_down/endpoint.json`|
|native_basal_down|8|—|170283.5|0/0|80c90198e4|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/native_basal_down/endpoint.json`|
|native_basal_threshold|8|—|170429.4|0/0|9de8806400|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/native_basal_threshold/endpoint.json`|
|warm_threshold955|8|—|170340.7|0/0|31682f0cf1|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/warm_threshold955/endpoint.json`|
|witness_up930|7|—|120365.5|0/0|9ae157d4b3|`runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/witness_up930/endpoint.json`|

门槛 f955 的 CPU 基底种子试验在恢复中触发 FaceCandidates=256 容量错误，返回 status 11，无力发布。运行证据保留在 diagnostics/basal_threshold/endpoint.json。正式轨迹的 overflow 字段与该额外诊断分别统计。

## 外部抓取与基线

370 g 肉罐头的三次对照采用同一官方扫描。4 N 的 Wave 3C 在 f475 发生已提交滑脱。仅改夹力到 9.07425 N 时稳持 1.051 s、CPU 8/8，末帧仅抬升 28.63 mm。保留 35 mm 指令，并给腕部加上按声明质量计算的重力补偿后，同一物体末帧抬升 34.22 mm，持有窗最低 34.21 mm，末秒桌面力为零。香蕉、泡沫砖用相同控制公式，目标夹力均为 4 N。三件均按原 STL 验证。历史四例保持各自已验证的几何、方向及行程，包括杯把向上的既有等效模型。12 N 杯侧握从 f457 提交前的检查点复现已提交滑脱。再将同一 f457 设为保存末帧，独立 CPU 2/2；两次回放的数值差记在 diagnostics/mug_f457_cpu/audit.json。

## 显存、算法和冻结边界

每脚 7,424 个表面三角形。普通 / 溢出重试核的每块静态共享内存分别是 2,064 / 16,400 字节，设备上限 49,152 字节。上限分别为每面 256 个候选、512 个 Pure 键、256 个冻结摩擦项。越界一律致命。两脚绑定到设置完成的设备内存差额约为门槛 1.44 GiB、斜板 1.38 GiB。接触搜索走 host 驱动的 Pure 路径。大自由度模型的冻结摩擦子问题优先使用 MG，计算实际线性残差，缺陷超过 0.005 时进入后备线性求解。源码分支可核验，逐步因子回退次数未记录。

已认证单靶跨度 1–500 mm。扫描锐棱采用 r=0。平地盲走策略在 3° 陡坡的稳定前进需要地形感知控制器另行验证。两份 Hall 逆映射脚本维持冻结。

## 平地逐字节与计时

下表对比各自同序参考轨迹。时间变化为百分数。原始四项时间和路径另见 SUMMARY.md。

|运行|Δqpos / ΔF / ΔHall|与 Wave 3A 比 P50 / P99 / 均值 %|与 Wave 3C 比 P50 / P99 / 均值 %|
|---|---|---|---|
|flat1|0.0 / 0.0 / 0.0|+2.04 / +0.52 / +3.79|+0.24 / +0.03 / +0.14|
|flat2|0.0 / 0.0 / 0.0|+1.92 / +0.59 / +3.83|+0.15 / +0.02 / +0.12|
|flat3|0.0 / 0.0 / 0.0|+1.96 / +0.68 / +3.80|+0.08 / -0.05 / +0.14|

## 下坡恢复候选的连续复验

候选从相同 ONNX 初态开始，接受 985/1500，在 f985 返回 status 6。P50/P99/均值 296.933/3692.226/743.122 ms，最慢接受帧 f984 163265.647 ms。CPU 4/4，原生足力 0.0 N，溢出 0。基线 9de8806400，候选二进制见 diagnostics/fresh_basal_down/candidate.json，源 JSON 为 runs/WAVE3D_G1_PURE_IPC_V040_20261212/diagnostics/fresh_basal_down/walk_mode3_Z4B_calibrated_1500.json。

f985 固定材料点距板仍有 2.523 mm，刚体列输运给出 J=−14.87。该候选的固定层初值让 f984 通过，连续复验仍有拒步。候选保留在运行目录。

## 正式接受窗的物理量

原生列给出两侧全窗可见的最大合力和最大绝对 Fz。Mesh 溢出发生即中止，表中为正式轨迹记录。CPU 误差列取保存态最大力和力矩差。

|工况|最大残差 N|min J|min d mm|原生合力 / 原生绝对 Fz N|溢出|CPU 力差 N / 力矩差 Nm|
|---|---:|---:|---:|---|---:|---|
|down|0.002969298|0.005962515|0.001675854|0 / 0|0|7.4e-13 / 4.45e-14|
|gentle_down|0.002998687|0.007983426|0.0002744242|0 / 0|0|6.16e-12 / 3.17e-13|
|gentle_up|0.002965257|0.005952793|0.0002166129|0 / 0|0|8.36e-13 / 8.22e-14|
|strict_threshold|0.000980018|0.6524013|0.003050294|0 / 0|0|7.03e-12 / 7.96e-13|
|threshold|0.002995084|0.007045406|0.000715767|0 / 0|0|5.57e-12 / 7.58e-13|
|up|0.002966577|0.003370547|0.000171498|0 / 0|0|1.99e-13 / 1.61e-14|
|010_potted_meat_can|0.0009860488|0.8169252|0.002973431|0 / 0|0|4.22e-12 / 4.53e-14|
|011_banana|0.000999027|0.8311915|9.162865e-05|0 / 0|0|3.98e-12 / 2.2e-14|
|061_foam_brick|0.0009994082|0.9056419|0.003035474|0 / 0|0|3.01e-12 / 1.35e-14|

## 2026-12-12 · Wave 3B 发布决定

远端工作分支为 `codex/pure-ipc-speed-20261210`。下列案例按运行记录内的源码提交和源文件哈希逐项识别。本轮数字、独立复核和原始解算记录的权威目录为 `runs/WAVE3B_CLOSURE_V040_20261211/`。

**v0.4.0 发布门未通过。** 远端仓库的本地 main 保持 0956980，未创建 v0.4.0 标签。首批三件官方扫描中，肉罐头在 f254 右垫拒步。香蕉与泡沫砖完成整段抓持。两件成功抓持的物体初始有台面支撑，均单列全窗和悬空窗读数。

## 分窗实测

### G1 静态 Mesh 生产窗，0.003 N

|工况|容差 N|接受 / 请求|P50 ms|P99 ms|Mean ms|最慢接受帧 / ms|CPU 通过 / 抽查|求解时 SHA|
|---|---:|---:|---:|---:|---:|---|---:|---|
|down|0.003|993 / 1500|167.61|11535.83|963.12|f983 / 79742.83|4 / 4|3268dadfee|
|down_upright|0.003|822 / 1500|191.05|6695.55|442.70|f806 / 13714.77|4 / 4|3b52de2ccf|
|threshold|0.003|950 / 1500|263.84|6459.09|653.32|f949 / 18439.44|4 / 4|3b52de2ccf|
|up|0.003|739 / 1500|87.03|2523.19|245.78|f5 / 10669.61|4 / 4|3268dadfee|
|up_upright|0.003|873 / 1500|104.74|9692.44|700.18|f793 / 28300.28|4 / 4|3b52de2ccf|

### G1 严格短窗，0.001 N

|工况|容差 N|接受 / 请求|P50 ms|P99 ms|Mean ms|最慢接受帧 / ms|CPU 通过 / 抽查|求解时 SHA|
|---|---:|---:|---:|---:|---:|---|---:|---|
|strict_down|0.001|64 / 64|985.52|9389.94|1808.13|f5 / 9542.36|4 / 4|3b52de2ccf|
|strict_threshold|0.001|64 / 64|1385.12|12813.17|2442.67|f5 / 14288.01|4 / 4|3b52de2ccf|
|strict_up|0.001|64 / 64|623.04|9466.37|1368.11|f5 / 10715.63|4 / 4|3b52de2ccf|

### FR3 官方留出扫描，默认 Pure IPC，0.001 N

|工况|容差 N|接受 / 请求|P50 ms|P99 ms|Mean ms|最慢接受帧 / ms|CPU 通过 / 抽查|求解时 SHA|
|---|---:|---:|---:|---:|---:|---|---:|---|
|010_potted_meat_can|0.001|254 / 1700|79.53|712.24|157.18|f244 / 761.76|2 / 2|cdaf574ed6|
|011_banana|0.001|1700 / 1700|69.73|428.82|91.25|f234 / 520.54|8 / 8|cdaf574ed6|
|061_foam_brick|0.001|1700 / 1700|151.24|303.72|159.40|f1647 / 368.42|8 / 8|3268dadfee|

统计采用源 JSON 内已接受物理步的 wall_ms。分位数、最长接受步与未提交失败尝试的耗时分别保存。CPU 数量按时刻 × 左右脚或指垫计数。失败轨迹的已保存快照可以通过复核。

## G1 地形、恢复与停步现场

- down · f993，右脚，状态 2，额外 54717.73 ms。最小 J 0.0014768239，最小 d 0.0022951692 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 1 次。

- down_upright · f822，左脚，状态 7，额外 49486.80 ms。最小 J 0.16364316，最小 d 0.00065290285 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 0 次。

- strict_down · 已完成。最小 J 0.67444033，最小 d 0.0030109871 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 0 次。

- strict_threshold · 已完成。最小 J 0.65257296，最小 d 0.0031013433 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 0 次。

  门槛远边 x = 0.208 m。50 Hz 轨迹中未观测到双脚完全越过远边，左右足尖最远分别到达 117.28、116.95 mm。

- strict_up · 已完成。最小 J 0.63328128，最小 d 0.0030233718 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 0 次。

- threshold · f950，右脚，状态 6，额外 61109.88 ms。最小 J 0.046241297，最小 d 0.0026661827 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 0 次。

  门槛远边 x = 0.208 m。50 Hz 轨迹中未观测到双脚完全越过远边，左右足尖最远分别到达 117.46、245.18 mm。

- up · f739，右脚，状态 7，额外 62817.88 ms。最小 J 0.01286182，最小 d 0.00049992357 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 0 次。

- up_upright · f873，左脚，状态 7，额外 45883.22 ms。最小 J 0.0055952279，最小 d 0.00051169668 mm，原生力范数 / Fz 0 / 0 N，溢出 0，实际换板 1 次。

单独的 460 mm 腾空移板试验中，历史重置后的位姿分量最大误差为 1.42e-14，下一步平移增量 0.56839 mm。另一只脚的历史逐字节一致。该试验独立于 ONNX 步态。

up XML 重载测得物理板顶面水平基准法向偏差最高 1.85e-05 mm，长视觉板上表面偏差 3.27e-06 mm。

down XML 重载测得物理板顶面水平基准法向偏差最高 1.85e-05 mm，长视觉板上表面偏差 3.27e-06 mm。

- down 的 f885，右脚连续 9 步零载，离地 2.04 mm，世界坐标位移 [47.32, 0.00, -2.48] mm。

up_upright XML 重载测得物理板顶面水平基准法向偏差最高 1.85e-05 mm，长视觉板上表面偏差 3.27e-06 mm。

- up_upright 的 f843，右脚连续 12 步零载，离地 2.04 mm，世界坐标位移 [65.17, 0.00, 3.42] mm。

down_upright XML 重载测得物理板顶面水平基准法向偏差最高 1.85e-05 mm，长视觉板上表面偏差 3.27e-06 mm。

- 单端点复现 column_up，状态 6，历时 71.36 s。使用失败帧的保存态和独立冷启动线性工作区，候选库 SHA-256 及各迭代残差在 metrics.json 的 endpoint_replays 中。

- 单端点复现 column_down，状态 6，历时 39.48 s。使用失败帧的保存态和独立冷启动线性工作区，候选库 SHA-256 及各迭代残差在 metrics.json 的 endpoint_replays 中。

- 单端点复现 candidate_up，状态 6，历时 64.79 s。使用失败帧的保存态和独立冷启动线性工作区，候选库 SHA-256 及各迭代残差在 metrics.json 的 endpoint_replays 中。

- 单端点复现 baseline_up，状态 7，历时 61.41 s。使用失败帧的保存态和独立冷启动线性工作区，候选库 SHA-256 及各迭代残差在 metrics.json 的 endpoint_replays 中。

- 独立 CPU down · 最大残差 0.002839611 N，发布反力差范数最高 8.56e-14 N，力矩差范数最高 1.14e-14 N·m。

  最后接受步骨盆高度 0.7692 m。整机跌倒的运行判据为骨盆低于 0.48 m。

  拒步脚真实有限网格距离在上一提交态为 0.004553826 mm，在保存的试算位姿为 8.102619e-07 mm，将同一位移场放到请求端点得到 -0.3346069 mm。后两项为失败现场的几何重放。

- 独立 CPU down_upright · 最大残差 0.0008735901 N，发布反力差范数最高 5.7e-14 N，力矩差范数最高 1.99e-14 N·m。

  最后接受步骨盆高度 0.7745 m。整机跌倒的运行判据为骨盆低于 0.48 m。

  拒步脚真实有限网格距离在上一提交态为 0.0007967902 mm，在保存的试算位姿为 0.0007458096 mm，将同一位移场放到请求端点得到 -0.01419058 mm。后两项为失败现场的几何重放。

- 独立 CPU strict_down · 最大残差 0.0006254647 N，发布反力差范数最高 1.14e-13 N，力矩差范数最高 7.33e-15 N·m。

- 独立 CPU strict_threshold · 最大残差 0.0004575368 N，发布反力差范数最高 3.58e-12 N，力矩差范数最高 3.84e-13 N·m。

- 独立 CPU strict_up · 最大残差 0.0009231993 N，发布反力差范数最高 8.55e-14 N，力矩差范数最高 1.48e-14 N·m。

- 独立 CPU threshold · 最大残差 0.00149556 N，发布反力差范数最高 2.48e-12 N，力矩差范数最高 2.68e-13 N·m。

  最后接受步骨盆高度 0.7866 m。整机跌倒的运行判据为骨盆低于 0.48 m。

  拒步脚真实有限网格距离在上一提交态为 0.003614101 mm，在保存的试算位姿为 1.959986e-08 mm，将同一位移场放到请求端点得到 -0.2990996 mm。后两项为失败现场的几何重放。

- 独立 CPU up · 最大残差 0.0009125522 N，发布反力差范数最高 2.28e-13 N，力矩差范数最高 1.73e-14 N·m。

  最后接受步骨盆高度 0.7995 m。整机跌倒的运行判据为骨盆低于 0.48 m。

  拒步脚真实有限网格距离在上一提交态为 0.001618898 mm，在保存的试算位姿为 0.001617925 mm，将同一位移场放到请求端点得到 -0.01272146 mm。后两项为失败现场的几何重放。

- 独立 CPU up_upright · 最大残差 0.0006208258 N，发布反力差范数最高 1.42e-13 N，力矩差范数最高 7.34e-15 N·m。

  最后接受步骨盆高度 0.7946 m。整机跌倒的运行判据为骨盆低于 0.48 m。

  拒步脚真实有限网格距离在上一提交态为 0.002359612 mm，在保存的试算位姿为 0.002173203 mm，将同一位移场放到请求端点得到 -0.002485801 mm。后两项为失败现场的几何重放。

周期斜坡每脚首次绑定一块 460 mm 闭合物理板，长视觉板固定且关闭原生碰撞。资产坐标无附加偏移。主机采用已有 Fz 连续至少五步为零及运动学离地高度判断换板，更新该脚 m->geom_pos 后调用 mj_kinematics，沿用同一目标绑定。当步把 previous_pose 设为当前 pose，下一步恢复历史。数学证书保留 1..500 mm 的范围。失败后最多 18 次有界恢复使用静态三角网最近特征作初猜，保留原始端点、接触和材料方程，每次求解检查容量。

## FR3 抓取动作与原生力

- 010_potted_meat_can · 抓宽 50.52 mm，质量 370 g，动作通过 False。末帧抬升 -0.03 mm，峰值 -0.01 mm，计分稳持 0.000 s。全窗原生指力 / 台面力 0 / 4.07341 N，末一秒台面力 无完整窗口。最小 J / d 为 0.89667014 / 0.0030108516 mm，溢出 0。

- 011_banana · 抓宽 39.29 mm，质量 66 g，动作通过 True。末帧抬升 33.30 mm，峰值 35.85 mm，计分稳持 1.051 s。全窗原生指力 / 台面力 0 / 0.979611 N，末一秒台面力 0.0。最小 J / d 为 0.83073929 / 9.8019704e-05 mm，溢出 0。

- 061_foam_brick · 抓宽 51.20 mm，质量 28 g，动作通过 True。末帧抬升 34.78 mm，峰值 37.41 mm，计分稳持 1.051 s。全窗原生指力 / 台面力 0 / 0.441261 N，末一秒台面力 0.0。最小 J / d 为 0.90703723 / 0.0029974321 mm，溢出 0。

按 1,700 步加动作判据为 2/3，通过全窗台面力等全部硬门为 0/3。肉罐头 f254 的右指垫 Pure IPC 求解返回状态 2，试算未提交。该件仅有 f0 双垫可做保存态复核。

三件均从官方 Google 16k 归档下载。统一按水平主轴作刚体配准，源面保留几何误差证书，CoACD 仅用于原生台面碰撞。三件都使用默认 4 N 初始夹持。质量采用 Calli 等人 YCB 原始对象集表 II 的名义值。所有候选、输入和输出摘要、加载耗时、拒绝原因见 ycb/sources.json。桃与壁球的自交已保留证据。

YCB 来源 https://ycb-benchmarks.s3.amazonaws.com/ ，质量表 https://publications.ri.cmu.edu/storage/publications/pub_files/2015/8/ycb_journal_v26.pdf 。

## 回归与证据

- CTest、pytest 原始输出在 regression/ctest.log、regression/pytest_final.log。Pure OFF 四数组、1,848 项冻结清单、两份封存包与两份 Hall 脚本在 regression/integrity.json。编译命令 fast-math 命中数和 Git 跟踪审查分别见 regression/integrity.json 与 regression/git_hygiene.json。

- 所有视频的尺寸、帧数、数据源和中断定格时长在各自的 videos 子目录中。源 JSON、CPU 结果与运行 SHA 逐项列于 metrics.json。

## 正向模型四项能力与当前边界

- 历史 YCB 记录包含三个真实扫描与一个等效杯，原扫描杯曾因自交被拒。本轮三件留出测试的动作通过数为 2/3，全窗台面力硬门仍有非零记录。

- Wave 3A 的 0.001 N 平地 G1 三轮各 5,000 步、CPU 各 8/8。qpos、六维力矩与前向 Hall 逐字节相同。0.003 N 默认入口单列为 5,000 步、CPU 8/8，P50/P99/Mean 44.07/824.90/81.83 ms。RTX 3060 单卡的全窗 30 FPS 尚未认证。源为 runs/WAVE3A_FOUNDATION_20261211/metrics.json，求解版本 5822ed6。

- 周期斜坡与 3 mm 外露微倒角门槛以本报告的实际端点及双脚见证为准。独立 Heightfield、动态 MultiPrimitive、大台阶和 15° 陡坡待验证。

- 导入工具区分直接接收、有界修补和拒绝。0.15 mm 扫描修补上界与 CoACD 代理保守上界分别记录。只有参数化规则几何使用解析圆角。历史绕线试验的松爪保角、20 点标定覆盖范围和暂停态逆向 Hall 仍是各自能力边界。

最终回归通过 CTest 14/14、pytest 26/26。

## 原始记录

- down · runs/WAVE3B_CLOSURE_V040_20261211/terrain/down/walk_mode3_Z4B_calibrated_1500.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/down/independent_g1_mesh_cpu.json

- down_upright · runs/WAVE3B_CLOSURE_V040_20261211/terrain/down_upright/walk_mode3_Z4B_calibrated_1500.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/down_upright/independent_g1_mesh_cpu.json

- strict_down · runs/WAVE3B_CLOSURE_V040_20261211/terrain/strict_down/walk_mode3_Z4B_calibrated_64.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/strict_down/independent_g1_mesh_cpu.json

- strict_threshold · runs/WAVE3B_CLOSURE_V040_20261211/terrain/strict_threshold/walk_mode3_Z4B_calibrated_64.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/strict_threshold/independent_g1_mesh_cpu.json

- strict_up · runs/WAVE3B_CLOSURE_V040_20261211/terrain/strict_up/walk_mode3_Z4B_calibrated_64.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/strict_up/independent_g1_mesh_cpu.json

- threshold · runs/WAVE3B_CLOSURE_V040_20261211/terrain/threshold/walk_mode3_Z4B_calibrated_1500.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/threshold/independent_g1_mesh_cpu.json

- up · runs/WAVE3B_CLOSURE_V040_20261211/terrain/up/walk_mode3_Z4B_calibrated_1500.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/up/independent_g1_mesh_cpu.json

- up_upright · runs/WAVE3B_CLOSURE_V040_20261211/terrain/up_upright/walk_mode3_Z4B_calibrated_1500.json · runs/WAVE3B_CLOSURE_V040_20261211/terrain/up_upright/independent_g1_mesh_cpu.json

- 010_potted_meat_can · runs/WAVE3B_CLOSURE_V040_20261211/ycb/010_potted_meat_can/run/smoke_1700_010_potted_meat_can.json · runs/WAVE3B_CLOSURE_V040_20261211/ycb/010_potted_meat_can/run/independent_mesh_cpu.json

- 011_banana · runs/WAVE3B_CLOSURE_V040_20261211/ycb/011_banana/run/smoke_1700_011_banana.json · runs/WAVE3B_CLOSURE_V040_20261211/ycb/011_banana/run/independent_mesh_cpu.json

- 061_foam_brick · runs/WAVE3B_CLOSURE_V040_20261211/ycb/061_foam_brick/run/smoke_1700_061_foam_brick.json · runs/WAVE3B_CLOSURE_V040_20261211/ycb/061_foam_brick/run/independent_mesh_cpu.json

## Wave 2C 与 Wave 3A 历史记录

2026-12-11，linux-mesh，单卡 RTX 3060 12 GiB。保留实现 `0f5477b51764f0e830105abdd991ec0e535e0ba4`。**v0.4.0 暂缓，30 FPS 未认证。**

## 稳定性与计时

默认网格为原始 compact_Z4B，两个生产入口均默认 5,000 个 1 ms 物理步。失败后按有界位姿路径重试，步间摩擦和黏弹历史固定，到达终点并通过相同平衡见证后才接受。生产配置原有容差为 0.003 N。以下严格对照固定为 0.001 N，激活距离均为 0.005 mm。

单帧 wall_ms 包含正常步态策略调用、MuJoCo 步进、双脚 FEM 和到期的 Hall 输出。CPU 抽查、落盘和视频编码在计时之外。每 20 个物理步交付一次新 Hall，5,000 步中共有 250 次。双脚 CPU 8/8 表示四个独立抽查时刻。

本轮正式 Before 取 Before_repeat。它完成 5,000 步，与 2A 对比的 Mean 为 90.263 → 90.271 ms，P99 为 1,112.89 → 743.82 ms。历史 Before 单列为参考。

|方案|完整步数|P50 ms|P99 ms|Mean ms|>60 / >80 ms|最慢帧 ms|CPU|
|---|---:|---:|---:|---:|---:|---:|---:|
|Before_repeat|5000 / 5000|44.13|1112.89|90.26|1768 / 1362|f954 27916.13|8/8|
|2A|5000 / 5000|44.03|743.82|90.27|1770 / 1344|f954 29231.79|8/8|
|2B|5000 / 5000|48.68|792.60|97.07|1840 / 1446|f958 20604.43|8/8|
|seed8|5000 / 5000|31.31|525.90|71.67|1223 / 621|f959 19051.21|8/8|
|deformed|5000 / 5000|50.28|725.43|95.34|1853 / 1540|f954 42480.94|8/8|
|light_sweep|5000 / 5000|44.40|681.60|83.04|1779 / 1330|f954 10299.24|8/8|
|combined|5000 / 5000|31.04|440.08|62.37|1100 / 555|f3760 9742.29|8/8|
|Before_inherited|5000 / 5000|44.98|1063.08|100.97|1779 / 1382|f958 35772.10|8/8|

### 0.003 N 独立读数（两次原始配置与一次候选设置）

|方案|完整步数|P50 ms|P99 ms|Mean ms|>60 / >80 ms|最慢帧 ms|CPU|
|---|---:|---:|---:|---:|---:|---:|---:|
|production|5000 / 5000|47.59|757.77|95.27|1810 / 1418|f954 29741.44|8/8|
|final_default|5000 / 5000|44.97|930.66|84.72|1765 / 1202|f954 21604.33|8/8|
|combined_default|5000 / 5000|30.46|428.43|70.81|884 / 487|f954 33918.49|8/8|

production 为 2B 实验内核配原始 runtime.json；final_default 为保留代码从交付 demo 启动的原始配置；combined_default 为组合实验代码及其 MG、初值选项切换到 0.003 N，仅供参照。

### 未走完全窗的严格试跑

以下分位数只覆盖已接受步。失败帧及其额外耗时另列。

|方案|完整步数|P50 ms|P99 ms|Mean ms|>60 / >80 ms|最慢帧 ms|CPU|
|---|---:|---:|---:|---:|---:|---:|---:|
|Before|958 / 5000|40.20|211.89|60.27|92 / 35|f954 11825.72|4/4|

### 每组最慢五帧与原始证据

路径相对远端仓库。运行时 git SHA 与原始 JSON 同列，隔离构建的实际动态库和增量补丁 SHA-256 在 metrics.json 的 actual_loaded_dso_sha256、patch_sha256。

|方案|慢帧，从慢到快（帧号 / ms）|失败步 / 额外 ms|运行时 git SHA|源 JSON|
|---|---|---|---|---|
|Before_inherited|f958 / 35772.1, f954 / 34887.4, f1537 / 14668.1, f959 / 11166.5, f2097 / 4464.5|—|`04239e7348b429a0fae362936895b15d716ee7a3`|`runs/WAVE2B_FORWARD_CLOSURE_20261211/stage1/native_adaptive/walk_mode3_Z4B_calibrated_5000.json`|
|Before|f954 / 11825.7, f950 / 2184.3, f952 / 1278.6, f953 / 563.5, f949 / 473.6|f958 / 69479.31209299713|`643c9f50642d6b8bf9570a74bdd7b9a97607ed7e`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/Before/walk_mode3_Z4B_calibrated_5000.json`|
|Before_repeat|f954 / 27916.1, f958 / 7157.1, f4869 / 6016.5, f1543 / 5737.4, f3205 / 5508.6|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/Before_repeat/walk_mode3_Z4B_calibrated_5000.json`|
|2A|f954 / 29231.8, f958 / 18753.3, f1543 / 8726.9, f3205 / 7641.5, f4314 / 6516.4|—|`643c9f50642d6b8bf9570a74bdd7b9a97607ed7e`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/2A/walk_mode3_Z4B_calibrated_5000.json`|
|2B|f958 / 20604.4, f1536 / 16765.1, f1543 / 15044.4, f954 / 10169.1, f2097 / 7281.9|—|`643c9f50642d6b8bf9570a74bdd7b9a97607ed7e`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/2B/walk_mode3_Z4B_calibrated_5000.json`|
|seed8|f959 / 19051.2, f3760 / 13555.9, f954 / 6994.6, f4869 / 6681.2, f2097 / 6159.7|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/seed8/walk_mode3_Z4B_calibrated_5000.json`|
|deformed|f954 / 42480.9, f959 / 7185.5, f952 / 5551.8, f2104 / 5545.5, f3760 / 4697.7|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/deformed/walk_mode3_Z4B_calibrated_5000.json`|
|light_sweep|f954 / 10299.2, f3760 / 7238.6, f3212 / 6129.2, f2097 / 5611.0, f3205 / 5349.2|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/light_sweep/walk_mode3_Z4B_calibrated_5000.json`|
|combined|f3760 / 9742.3, f955 / 8982.5, f4869 / 7165.0, f954 / 6557.6, f2651 / 4936.7|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/combined/walk_mode3_Z4B_calibrated_5000.json`|
|production|f954 / 29741.4, f2097 / 12523.7, f1543 / 10795.1, f959 / 9791.5, f4869 / 6849.3|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/production/walk_mode3_Z4B_calibrated_5000.json`|
|final_default|f954 / 21604.3, f1543 / 5841.1, f3477 / 4546.4, f2651 / 3373.2, f3760 / 3295.7|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/final_default/walk_mode3_Z4B_calibrated_5000.json`|
|combined_default|f954 / 33918.5, f952 / 16943.7, f2097 / 10963.4, f2651 / 10352.7, f1537 / 8362.4|—|`0f5477b51764f0e830105abdd991ec0e535e0ba4`|`runs/WAVE2C_G1_SPEED_V040_20261211/stage2/combined_default/walk_mode3_Z4B_calibrated_5000.json`|

历史 Before 与本轮首套适配器二进制不完全相同。本轮首跑在 f958 拒绝继续。同二进制的急刹 A/A 已显示后续迭代轮数分岔。原生 FP64 残差使用并行原子累加，非确定累加顺序是可检验的解释。各方案只有一次完整计时，收益按实际记录的整窗分布解释。

## 准确性

急刹两组 compact_Z4B 都固定 0.001 N，材料与刚体姿态序列相同。F10 仅作两组共同的高分辨率参考。原生独立运行的 30 个 F10 误差分量中，18 个未增大，0 个逐值相等。左脚同一二进制的 A/A 也在 preload 期开始分岔。急刹基准调用 prescribed_plane_budget，其平衡、反力与 Hall 入口在两份源码中逐字相同；有界恢复挂在整机步进的 evaluate_one。原生独立运行未满足字节一致门槛。

固定顺序装配的独立诊断覆盖 10/10 个急刹快照，所有快照逐字节一致为 False。两侧共享同一诊断核心，未经修改与已合入恢复的适配器分别编译。该结果单列于原生生产对照之外。原始帧及法向、切向、Hall 差异见 metrics.json 的 brake 和 f10_same_tolerance。

固定顺序装配后，10/10 个机械状态和六维反力完全逐字节一致。仍用生产 Hall 并行归约时，最大整脚场差为 0.00117227 µT。用各自保存的位移、同一 40 mm 源集和相同 warp 局部求和，仅将磁场 tile 的提交顺序固定，10 个前向场全部逐字节相等为 True。同容差两侧与 F10 对照的 30 个误差分量中，30/30 逐值相等。该受控对照定位了求和顺序的影响，未替换生产热路径。

下表逐时刻对齐世界坐标系每只脚的三轴反力及 224 芯三轴 Hall。完整窗口有 5,000 个力记录，保持发布时序的 Hall 记录包含采样间保持值。

|方案 vs 历史 Before|对齐步数|Fz 最大 / RMS N|切向向量最大 N|Hall 分量最大 / RMS µT|最小 J|最小 d mm|
|---|---:|---:|---:|---:|---:|---:|
|Before_repeat|5000|0.206196 / 0.00915956|0.241012|4.50754 / 0.0244387|0.00590173|0.000895691|
|2A|5000|0.124535 / 0.00519226|0.0919041|7.25174 / 0.0318508|0.00590175|0.00089608|
|2B|5000|0.175547 / 0.00576805|0.0918997|7.23253 / 0.0311356|0.00590115|0.000919536|
|seed8|5000|1.82506 / 0.102736|0.383241|13.7528 / 0.143305|0.00590183|0.00089595|
|deformed|5000|0.402383 / 0.0110631|0.109851|45.2872 / 0.131249|0.00590158|0.000919533|
|light_sweep|5000|0.284409 / 0.013193|0.345006|45.2969 / 0.132075|0.00590125|0.00091982|
|combined|5000|2.12215 / 0.109605|0.394479|13.7037 / 0.146509|0.00590089|0.00089924|
|Before|958|0.0180399 / 0.000631561|0.0100381|0.0014843 / 0.00013114|0.00666535|0.00132045|

同构建复测 Before 为参考，逐个独立进程的轨迹差依次如下。

|严格全窗 vs 复测 Before|法向最大 / RMS N|Hall 分量最大 / RMS µT|
|---|---:|---:|
|Before_repeat|0 / 0|0 / 0|
|2A|0.206342 / 0.00992239|7.39156 / 0.0384851|
|2B|0.205218 / 0.0116197|7.37235 / 0.0397486|
|seed8|1.70135 / 0.0978225|13.7684 / 0.139431|
|deformed|0.433635 / 0.0128362|45.2723 / 0.131429|
|light_sweep|0.339381 / 0.0193529|45.2819 / 0.132992|
|combined|1.99844 / 0.104562|13.7193 / 0.142817|

各组最大节点残差、原生接触竖向力及完整力范数的实测或碰撞掩码审计，见 metrics.json。Plane 不分配静态网格候选表。CPU 见证验证数值平衡，实验力和 Hall 真值误差仍以标定报告为准。历史 20 点实验测得固定单谐波整组误差 27.898%，按其余 19 点重估增益与相位的留一点误差 28.200%（9/20 点改善）。

## 速度瓶颈

在同构型的独立剖析运行中，f954 的主图返回 2，冻结初值有一个四面体 J<0。按当前变形列高度改变初值后，该帧初值的最小 J 由 −0.001374 变为 +0.007559；f958 原初值已经可行。

|探针帧|host 非线性调用数|其总耗时 ms|其中线性回代 / MG ms|其中数值分解 ms|
|---:|---:|---:|---:|---:|
|954|7|7436.80|3248.45|371.64|
|958|2|9524.96|3913.16|2381.96|
|1537|7|6498.40|2454.15|968.21|

独立 CUDA event 剖析（ms）。左右流的求解计时窗口重叠。Hall 列包括到期场读出、复制与发布阶段；非交付步仍含提交尾部。未分解的 host 差包含 MuJoCo 其余工作、看门狗及末端同步。

|帧|左右图求解|左右 Hall / 回传|双脚 host 汇合|整步 host|牛顿轮数 左 / 右|线性阶段 左 / 右|
|---:|---:|---:|---:|---:|---:|---:|
|f400|40.29 / 35.45|0.42 / 0.44|40.74|—|—|—|
|f479|22.31 / 28.77|0.01 / 0.01|28.82|28.96|2 / 3|11.20 / 15.02|
|f780|54.63 / 75.00|0.49 / 0.42|75.46|75.63|4 / 5|29.60 / 45.92|
|f980|78.05 / 92.20|0.85 / 0.46|92.74|92.96|5 / 6|49.50 / 55.79|
|f1300|95.19 / 86.51|0.42 / 0.52|95.65|95.81|6 / 5|54.93 / 54.78|

另一次带探针的 f954 在 59.48 s 后未收敛。主图汇合仅约 25 ms，随后 28 次 host 非线性调用（含 13 次有界位姿续算）共 59.46 s，其中线性回代 / MG 31.47 s、数值分解 1.58 s。该次慢帧揭示了秒级长尾的组成，历史 35 s 记录未插桩。f780 的左右 MG 在不同 SM 上实测有 286 对采样线程块重叠。

用正式 Before 的 f999 状态重新绑定双脚，逐步重放记录的刚体姿态和控制量。在 f1804 观察到主图退出 [[5, 35], [0, 0]]，整步 1320.85 ms；回退共 587.54 ms，含线性回代 340.44 ms、数值分解 0.00 ms。此处用于归因，计时表只用从初始状态完整行走的轨迹。


|5,000 步严格运行|双脚图内总秒 / >80 ms 帧|图外总秒 / 帧|
|---|---:|---:|
|Before_repeat|297.94 / 1280|153.38 / 82|
|2A|293.10 / 1259|158.26 / 85|
|2B|319.96 / 1359|165.40 / 87|
|seed8|244.21 / 559|114.14 / 62|
|deformed|336.74 / 1470|139.97 / 70|
|light_sweep|298.45 / 1260|116.75 / 70|
|combined|232.69 / 508|79.19 / 47|
|Before_inherited|300.93 / 1298|203.93 / 84|

历史 Before 的 84 个图外帧合计 203.93 s。即便把这些帧的时间理想化为零，剩余图内帧仍占每步 60.19 ms（300.93 s / 5,000）。因此单靠修复失败回退无法达到 33.3 ms。

孤立 MG 内核在相同输入下的输出逐字节相同。
144-DOF coarse backsolve 原版 46.85 µs，候选 118.62 µs。
staged original insole column correction 原版 33.79 µs，候选 33.79 µs。

两个非阻塞流在 f780 相隔 0.0021 ms 启动，左右求解分别约 54.6、75.0 ms，host 汇合约 75.5 ms。左、右脚线性求解各占 29.6、45.9 ms。典型慢帧的主成本是非线性轮数、MG 线性求解及失败后的多次重试。2A 尝试复用已有图和层级；2B 将同色列合批并改粗层回代，在完整窗口相对 2A 变慢，已撤回。每阶段 CUDA event 与 host 明细见 metrics.json 的 profile。

## 泛化性

3° 固定世界三角网格沿用 460 mm 斜板。原上坡 f888 左脚约 357 N，所有表面顶点在板内，最近承载顶点距边 13.42 mm。原下坡 f921 左脚约 217 N，最近承载顶点距边 0.021 mm。两者骨盆法向高度分别为 0.798 和 0.782 m，右脚均已卸载。上坡目标姿态的失败迭代存在负间隙。已有数据不足以将两次中止归因为盲走跌倒或整脚走离板面。

|本轮 3° 运行|步数|CPU 抽查|最小 J / d mm|原生力范数 N|失败面数最大值|末态|
|---|---:|---:|---:|---:|---:|---|
|down_center|983/1500|8/8|0.00800104 / 0.00233532|0|0|FatalError('v11 pilot: native continuation failed, status 6')|
|down_chart|984/1500|8/8|0.00576628 / 0.00233682|0|0|FatalError('v11 pilot: native continuation failed, status 6')|
|down_checked|984/1500|8/8|0.00576691 / 0.00233684|0|0|FatalError('v11 pilot: native continuation failed, status 6')|
|down_vertical|984/1500|8/8|0.00576709 / 0.00233683|0|0|FatalError('v11 pilot: native continuation failed, status 6')|
|up_center|889/1500|8/8|0.00483498 / 0.000500036|0|0|FatalError('v11 pilot: native continuation failed, status 7')|
|up_chart|878/1500|8/8|0.00556318 / 0.00046346|0|0|FatalError('v11 pilot: native continuation failed, status 6')|

两次 center 布置横向移动 8 mm。上坡 f889 左脚承载区距板边 21.42 mm，最后 96 轮中的末次残差 0.001074 N；下坡通过旧失败帧 f922，在 f983 的位姿恢复走到 90.625% 后用完 18 次尝试。chart 实验保持原始网格与接触残差、使用有限面片距离生成试探方向，在恢复时按当前列高度运输，并在连续通过后增大续算步长，保持原 18 次上限；下坡另沿板前移 60 mm。每步均核验已接受状态的网格诊断。down_vertical 的节点数量守卫误读为宏单元计数，新增端点分支没有执行；chart 的列基底索引也使用了该错误计数。down_checked 修正为实际总节点数 23,850、自由节点数 19,875，使用正确的 3,975 列映射，并从运行日志核对端点分支。有限三角面平衡方程、CCD 和 CPU 检查始终相同。持久溢出标志开始于 up_center，down_center 的较早构建仅记录步末诊断。编译后的原板有 12 个三角形，每个采样点在激活距离内至多遇到 6 个三角形，低于 8 个固定配对槽。候选容量为实际的 12 片，遍历栈容量为 64，完整二叉树至多 23 个节点。详见 metrics.json 的 slab_overflow_bound、轨迹与失败记录。

FR3 既有四个 Pure IPC 场景只读继承，均完成 1,700 步、独立 CPU 8/8。

|FR3 场景|P50 / P99 / Mean ms|>60 / >80 ms|git SHA|原始 JSON|
|---|---:|---:|---|---|
|golf|34.09 / 68.32 / 34.03|43 / 4|`c4b0ababa3f1ffaf2b9fb5b63d5858f8be2d5f2a`|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/golf/smoke_1700_rigid_seed_golf.json`|
|sugar|36.06 / 164.98 / 46.10|290 / 152|`c4b0ababa3f1ffaf2b9fb5b63d5858f8be2d5f2a`|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/sugar/smoke_1700_rigid_seed_sugar.json`|
|mustard|50.36 / 1023.65 / 120.06|662 / 435|`c7488c7e0af2201552cf7458b7fec5406185bc3a`|`runs/PURE_IPC_YCB_CABLE_CLOSURE_20261211/B/mustard_lift55/smoke_1700_lift55.json`|
|mug_handle_up|88.02 / 271.92 / 98.00|1547 / 1057|`3ca3867a36407e04f5f8ce772245b79a47890caa`|`runs/WAVE2_V040_CLOSURE_20261211/mug_handle_up/smoke_1700_mug.json`|

只读继承的 15° 试验为平移夹具 300 步。末步摩擦预算 99.423 N，35 kg 沿坡重力 88.866 N。3° 的 29,696 次候选预检均获得有效证书，单面候选峰值 12，溢出 0。研究范围为接触反力与正向 Hall。

## 回归与发布

CTest 14/14，pytest 10 通过、0 跳过。Pure IPC OFF 的四个数组形状、类型及字节一致。V1/V2 封存包与 1,848 个历史绑定项通过哈希复核。两个冻结 Hall 入口与 04239e7 逐字节一致。编译命令 fast-math 命中数为 0。详见 regression/suite.json、seals.json 和 tracked.json。

main 保持在 `09569804eaae5e5d75ffc5262b740e53cd87450a`。速度门未通过，未创建 v0.4.0 附注标签，未推送。保留原网、默认步数、有界恢复、固定世界 Mesh 白名单及致命溢出保护。速度试验的补丁、输入和原始计时留在本轮 runs 目录。


组合候选相对本轮正式 Before 的全窗均值降低 30.9%，但 P99 仍达 440.08 ms，最慢帧 9.74 s。其 47 个图外帧合计 79.19 s，图内还有 508 个超过 80 ms 的帧。

缓坡 down_center 最后接受 f982，失败 f983，失败步耗时 43.344 s，原始结果 `runs/WAVE2C_G1_SPEED_V040_20261211/terrain/down_center/walk_mode3_Z4B_calibrated_1500.json`。
缓坡 down_chart 最后接受 f983，失败 f984，失败步耗时 6.847 s，原始结果 `runs/WAVE2C_G1_SPEED_V040_20261211/terrain/down_chart/walk_mode3_Z4B_calibrated_1500.json`。
缓坡 down_checked 最后接受 f983，失败 f984，失败步耗时 13.108 s，原始结果 `runs/WAVE2C_G1_SPEED_V040_20261211/terrain/down_checked/walk_mode3_Z4B_calibrated_1500.json`。
缓坡 down_vertical 最后接受 f983，失败 f984，失败步耗时 7.173 s，原始结果 `runs/WAVE2C_G1_SPEED_V040_20261211/terrain/down_vertical/walk_mode3_Z4B_calibrated_1500.json`。
缓坡 up_center 最后接受 f888，失败 f889，失败步耗时 53.667 s，原始结果 `runs/WAVE2C_G1_SPEED_V040_20261211/terrain/up_center/walk_mode3_Z4B_calibrated_1500.json`。
缓坡 up_chart 最后接受 f877，失败 f878，失败步耗时 56.674 s，原始结果 `runs/WAVE2C_G1_SPEED_V040_20261211/terrain/up_chart/walk_mode3_Z4B_calibrated_1500.json`。

### 双脚设备侧并发证据

在 f33–35，按每只脚实际 MG 矩阵设备地址识别左右脚。在同色平滑核的首、中、末线程块读取 GPU 全局时钟及 SM 编号，左右各采得 3168 / 3024 个块。异侧且不同 SM 的块有 1346 对在时间上相交，最长一对重叠 10.240 µs。这项短窗插桩只用于核验执行调度；全窗速度使用无插桩记录。

CUPTI 成功识别两只脚的流，但在该条件图窗口没有返回内核活动记录。上述重叠计数来自设备线程块探针。

原生独立急刹 A/B 的最大法向差 0.111673 N，最大整脚 Hall 场差 9.3133 µT。同一补丁二进制 A/A 的对应差为 0.190705 N 和 8.1663 µT。

修正列索引的缓坡端点分支实际进入 13 次，成功 2 次；返回码计数 {'7': 4, '5': 7, '0': 2}。记录在 runs/WAVE2C_G1_SPEED_V040_20261211/terrain/down_checked/terrain_down_checked_1796966027837367087.log。

针对修正后下坡 f984，单独读取右脚上一步位移与实际目标位姿做割线预测：用相邻两个已收敛的中间位移外推，仍使用原容差、同一有限面方程与原有 18 次尝试。该单步回放返回 6，未恢复完整端点。最后接受状态的承载顶点至板边最小距离为左脚 8.88 mm、右脚 36.71 mm。

上、下坡均未完成 1,500 步，本轮没有满足验收要求的 1080p 轨迹视频。最后已接受步的运动学与接触证据不足以确认盲走策略跌倒。

G1 缓坡使用固定世界三角网格的有限面接触求解。FR3 四场景使用既有 Pure IPC 路径，两者的接触离散与验收记录分别保存。

[Wave 2C 指标与原始路径](../runs/WAVE2C_G1_SPEED_V040_20261211/metrics.json) · [Wave 2B 历史验收](../runs/WAVE2B_FORWARD_CLOSURE_20261211/SUMMARY.md)

## Wave 3A external geometry policy

Only parametric boxes, 3° ramps and low thresholds permit explicitly certified analytic microfillets. Scanned objects retain their geometry. Bounded topology repairs require a 0.15 mm bidirectional surface certificate. See `docs/EXTERNAL_IMPORT_GUIDE.md` for unit confirmation, mesh selection, geometry certificates and solver failure records. The historical v2-bound `docs/mesh_target.md` is preserved.

### Wave 3A 验收记录（2026-12-11）

本轮正向求解源码为 `5822ed674fb084dbabfad6773fd75fa829ed173d`。0.001 N 三次 5,000 步均完成，双脚 CPU 各轮 8/8。qpos、六维反力与 Hall 三组全窗数组逐字节一致。同容差急刹 30/30 项误差与固定顺序参考相等。0.003 N 原始交付入口独立完成 5,000 步。侧握预算拒步与 f457 物理滑脱回放的输入来源、完整分位数、最慢帧和原始 JSON 见 [Wave 3A 验收报告](../runs/WAVE3A_FOUNDATION_20261211/SUMMARY.md)。
