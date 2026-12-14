# 2026-12-10 overnight delivery progress
- S7 safe baseline source5403888; server archive receipt runs/S7/baseline_receipt.json.
- T1 bounded hull changes source0b0903a: 1700/1700 cylinder free lift/action PASS; independent CPU8/8, force difference<=3.67e-12N.
- Full wall P50/P99/mean99.868/424.991/112.462 ->67.301/252.258/73.614ms. Speed target25–35ms UNPASSED.
- Frozen cylinder certificate Event mean9.847 ->3.038ms; no old-nonpositive->new-positive faces and no new positive lower above old upper.
- Per-contact force/Hessian bytes exact in frozen C2. Legacy atomic nodal scatter is not repeat bit deterministic (~1e-17N); not claimed whole-array byte exact.
- Rejected: official fast-zero signed-zero difference; candidate sort/FP32filter rollout launch exception(causality unproven, reverted); six-point feature initialization dense-mesh regression(reverted).
- T2 priority resumes after T1 closure (absolute cutoff05:15).
- T2 early Box binding precheck: base quadrature area1.0 but all97 nonzero surface/feature slot ratio30.333; no loaded Box run permitted by failed gate.
- T2 early15/17deg Plane fixtures600 steps complete, both slide; static15deg gate not passed. Need20deg and CPU checks.
- T3 four YCB objects or clearly named synthetic equivalents; each20min cap;06:00 separate clean prebuild is armed.
- T4:06:35 Python-only S6 rescue15min cap;06:55 C3subdiv12 8min cap;07:30 unconditional server package.
- No Mac delivery synchronization authorized this round.


## 05:04 T2 controlled terrain
Completed 600-step slopes 15/17/20deg and 300-step rounded Box 2/5/10mm. All 12 final foot states independently CPU-reassembled and passed configured residual/force agreement, J/d positive, native=0. 15deg STATIC NO-SLIP UNPASSED (27.55mm creep/0.3s), unchanged regularized friction. Step tests lock ankle/tangent motion; NOT robot stair walking. Earlier 100mm-thick Box input error preserved as invalid input. Heightfield explicit unsupported. Raw: runs/T2_terrain/summary.json and report.md; pressure/Hall PNGs.

## 05:29 T3 sugar scan
Official original closed16384-face sugar scan admitted; explicit inertia/CoACD environment masks; 8k reduction certificate unresolved so original retained. Corrected footprint L2 stopped f13/status2; initial global-bbox L1 remained noncontact and is NOT a contact pass. Loaded L1 prefix stopped at0.08077mm. Complete-grasp gate UNPASSED, no extra retries. Raw runs/T3_ycb/sugar/.

## 05:30 T3 golf
Raw16k scan free L2 failed at f21/status6(dt1ms), f42/status2(dt0.5ms). No raw-scan success. Separate R21.35mm procedural ico4 (5120 faces) passed all three0.1/0.3/0.5mm prescribed depths and CPU6/6; analytic F1mm normalization, local-force error and delta-Hall error explicitly separated in runs/T3_ycb/golf/same_sphere_comparison.json. Not raw-YCB fidelity or a1mm mesh-completion claim.

## 05:30 T3 mustard
Selected original-surface grip footprint58.85mm<=62mm; actual global bbox66.62mm disclosed. 16k originals retained (reduction certificate unresolved). Free L2 q3 and q7 failed initial touch; strict L1 failed before0.1mm. CPU audits cover valid prefixes only, not full grasp success. Raw runs/T3_ycb/mustard/.

## 05:30 T3 mug
Official scan self-intersections fail closed; Boolean repair became nonmanifold after compiled import. Explicit5088-face synthetic_equivalent (not raw scan), matched overall bbox/published nominal mass, open cavity and handle. L2 stopped f11/status2; L1 valid prefix CPU14/14 but not full-depth success. Native L0 soft-contact table intrusion is numerically reported; no zero-penetration claim.

## 05:47 T2 visual/geometry audit
Correct toe footprint is71.6954% supported,58.8031mm overhang with ankle projection inside. Independent final CPU6/6 toe +6/6 slope. Unsmoothed face-load cross-sections distinguish the nominal side edge from the inboard rounded-top pressure band; all prescribed inboard lines covered, nominal side boundary is partly unloaded (reported). Pressure uses current deformed area; Hall maps use112+112 actual chip coordinates.

## 2026-12-10 06:39:23.188999+08:00 T4
S6: UNPASSED_RESTORED_EXACT_BASELINE_DRIVER; no C++ changes; strict safety thresholds retained.

## 2026-12-10 06:55:22.442861+08:00 T4
C3 subdiv12 one bounded test completed; see raw records and comparison, no changes to default7/physics/caps. rc=0

## 2026-12-10 06:56:20.775898+08:00 T4
Fast regressions and clean validation completed; no further simulation branches queued.

Delayed extension 058_golf_ball: {"manifest": "assets/ycb/reduced_058_golf_ball_6k/manifest.json", "L1_complete": false, "L2_complete": false, "L2_action_pass": false, "CPU_pass": false, "L2_error": "FatalError('v11 pilot: native continuation failed, status 6')"}

Delayed extension 004_sugar_box: {"manifest": "assets/ycb/reduced_004_sugar_box_6k/manifest.json", "L1_complete": false, "L2_complete": false, "L2_action_pass": false, "CPU_pass": false, "L2_error": null}

Delayed extension 006_mustard_bottle: {"manifest": "assets/ycb/reduced_006_mustard_bottle_6k/manifest.json", "L1_complete": false, "L2_complete": false, "L2_action_pass": false, "CPU_pass": false, "L2_error": "FatalError('v11 pilot: native continuation failed, status 6')"}

Delayed extension 025_mug: {"manifest": "assets/ycb/025_mug/manifest.json", "L1_complete": false, "L2_complete": false, "L2_action_pass": false, "CPU_pass": false, "L2_error": "FatalError('v11 pilot: native continuation failed, status 6')"}

## 2026-12-10 07:57 延期至08:20（用户新指令替代07:30/08:00）
- 旧07:30队列与08:00闹钟已停，唯一封包队列runs/T5_extension/seal_0800.py现等08:20。
- 三件官方扫描减面6000已双向连续Hausdorff<=.15mm；q12自由抓取仍未闭合。规则球控制3400半毫秒步抬升/稳持/CPU通过，非官方扫描；切平面三量滑移未审计。
- 通用66方向与空槽/空面跳过通过CTest11/11和所测严格证书/接触等价；圆柱新Wall18.87/163.38/25.82ms，CPU8/8，均值25ms门仍未过；C3q12完整精度/CPU通过。非凸杯微证书略慢不隐瞒。
- S6仅去掉Python额外间隙停手机制，核心正间隙/J/残差不变；5s真实抬升34.89mm、柱接触7500、实测8.30度后稳持，CPU10/10。非整圈/放下，视频盖章说明。
- Env源树API tactile_env/1：FR3解析/STL/G1各5步与Hall链/显式mesh开关/快照重置通过。不是任务控制器。
- 最终新源码目录+空build全量重编、CTest11/11、两示例+FR3CPU及Env复测PASS，源c253f2e；原旧目录未挂载。仅复用独立06:00干净依赖venv。
- 后续不追加仿真，不做A0a/Heightfield/P6/WaveF；保留08:20最终校验与封包。

## V2 B1 — automatic backend defaults (2026-12-10)
NativePair applies backend_environment with setdefault before native binding. Explicit user overrides remain authoritative. CTest 11/11 and pytest 3/3 passed; strict C2 curve and independent CPU passed after making clean64's empty backend defaults explicit. Initial C2 run changed solver graph type and failed its audit (all recorded physics/CPU rows passed); retained in runs/V2/B1/C2, not counted as acceptance. Five-step G1 example/CPU completed. Evidence: runs/V2/B1.

## V2 B2 — Mesh graph activity mask rejected
Tested a conservative cache-derived Mesh mask on the same build, seed and 1700-frame cylinder. Wall P50/P99/mean: OFF 18.679/164.907/25.810ms; ON 18.741/163.866/25.835ms. CPU8/8 each, maximum published force differences below 3.5e-12N. No measurable benefit: reverted candidate (V1 derived-cache reduction stays). Strict C2 and CTest11/11 passed. C3 q12 completed all physical states but final graph audit was unavailable with supplied backend flags; retained as an audit failure, not a successful whole test. No unsafe skip_air_writes or analytic-only physical_contact_sites was enabled for Mesh. Evidence runs/V2/B2.

## V2 B3 — certified no-contact first-round exit
Same-build diagfix-candidate 1500-step ONNX A/B completed, CPU8/8 each, native support0, J/d positive. OFF→ON Wall P50/P99/mean: 41.248/223.477/68.922→38.635/284.166/57.241ms. One-loaded-foot mean48.421→39.385ms. Final FP64 confirm remains mandatory. Mean improves16.95%; P99 worsens27.15%, graph exits5→6, so NOT a tail-latency fix or 30FPS pass. Loaded-foot f950–959 line-search recovery remains an explicit boundary; no tolerance/fallback relaxation. Evidence runs/V2/B3/summary.json. Candidate diagfix is not promoted to default.

## V2 strict reference harness correction
The dispatcher's online optional polish floor1e-4 N was invalid for strict1e-6 N validation. Explicit clean64 reference now removes only the optional polish controls/default backend injection; physical stopping tolerance unchanged. Full strict C3 q12 and independent CPU passed, CTest11/11 and pytest3/3 passed. Earlier failed graph audits remain in B1/B2 logs. Evidence runs/V2/B4/strict_C3.

## V2 B4 — compact G1 Box features qualified, unsupported reuse kept off
Three300-step Box heights2/5/10mm completed with independent CPU6/6 for compact OFF and6/6 ON; ON improves mean about20%. Config default compact_features=1 (Plane unaffected). MG reuse1 initially hit the existing native Plane-only guard before stepping; no guard removed. Python binding now passes target kind, explicitly warns and records requested/enabled while choosing fresh factors for non-Plane.300-step requested-reuse Box fallback and CPU2/2 pass. Three600-step15/17/20degree fixtures and CPU6/6 pass equilibrium; 15degree static no-slip remains UNPASSED (27.55mm drift in latter half), no friction/model adjustment. CTest11/11, pytest3/3. Evidence runs/V2/B4/summary.json.

## V2 C — true-scan diagnosis, bounded refinements and rejected adaptive candidate
Fresh q12 L2: sugar f246/status6, mustard f100/status2, golf f28/status6. Full pre-failure integration/plugin state and actual post-recovery face-context readouts saved; context is explicitly NOT called first-rejected-trial evidence. Saved-state independent geometry shows severe local under-resolution for mustard/golf (vertex/skin gap~5e-9mm vs sampled gaps.0027–.0034mm), not an entirely unloaded face. MG-off replay still fails. Static q24 same pre-step recovery passes with CPU; whole tasks still fail golf f47 and mustard f146. No full YCB L2 success claimed.
A0a experimental local area-conserving extra sample failed strict baseline C2 first contact, so ALL associated C++/CUDA/Python binding/CPU changes were reverted. Rejected source and logs preserved only under runs/V2/C/A0a. Rollback CTest11/11 and C2/CPU pass.
Raw mug still self-intersects370/1209.6k decimation fails watertight and .15mm Hausdorff (observed~.35mm); infinitesimal union also fails watertight. Neither adopted, no synthetic swap. Existing cavity source preserved.
Diagnostic-only material-pair tangent decomposition (controller never reads truth) tested on complete1700-frame original cylinder: actionPASS, CPU8/8,2102 loaded material-pair samples, closure1.15e-15mm; max tracked interface.01067mm, skin shear.08256mm (fixed reference tangent, NOT Eulerian contact-patch migration). CTest11/11. Four official scans overall UNPASSED; data in runs/V2/C/summary.json.

## V2 D — isolated rebuild and release preparation
Fresh source and empty build verified from6869b69: build+CTest11/11,FR3 33-frame example and CPU,G1five-step example and CPU,Env unittest/pytest3/3 PASS in63.31s. Independently installed dependency venv reused; not a second machine/Docker claim. No subsequent runtime/core changes. V1 immutable snapshot preserved. V2 authoritative report regenerated with tools/v2_report.py; four official scans remain0/4 fullL2. Packaging writes separate package_v2 staging and separate receipt, never overwrites V1 staging/receipt. Server-only delivery; no Mac sync.
