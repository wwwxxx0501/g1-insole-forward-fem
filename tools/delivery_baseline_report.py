"""Produce a compact evidence-backed baseline; never a pass-all certificate."""
from pathlib import Path
import json,subprocess
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads((R/p).read_text())
def trip(t):return '/'.join(f'{t[k]:.2f}' for k in ('p50','p99','avg'))
C=read('runs/S7/conformance_final/summary.json');F=read('runs/S4/summary.json');G=read('runs/S5/summary.json');W=read('runs/S6/summary.json')
src=R.parent/'tactile_delivery_check_20261210/final_source'
clean=dict(source_commit=(src/'SOURCE_COMMIT').read_text().strip(),build=True,CTest='11/11',
 FR3_example=json.loads((src/'runs/example_fr3/mesh_static.json').read_text())['complete'],
 FR3_CPU=json.loads((src/'runs/example_fr3/independent_mesh_cpu.json').read_text())['pass_all'],
 G1_example=json.loads(next((src/'runs/example_g1').glob('*.json')).read_text())['complete'],
 scope='fresh venv + independent source/build; no historical packages; Docker/second physical machine NOT tested')
assert all(clean[k] for k in ['build','FR3_example','FR3_CPU','G1_example'])
M=dict(release='S7 safe baseline; continuation not included',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),conformance=C,FR3=F,G1_candidate=G,S6_boundary=W,clean_build=clean)
(R/'DELIVERY_METRICS.json').write_text(json.dumps(M,ensure_ascii=False,indent=2))
lines=['export TACTILE_EXPERIMENTAL_MESH=1','# S7 第一版保底交付','',
 '已完成：独立源码/新 venv 构建、CTest11/11、两个示例、圆柱自由抓取及候选网5s ONNX行走。',
 '未完成：C3 ico4在0.46mm证书归零；S6绕柱2901步status6。失败不判绿。',
 '先看：基础套件4/5；圆柱CPU8/8；G1候选5000/5000，默认网未替换。','',
 '## 交付',
 '- 源码、CUDA工具链、依赖清单/锁定版本、STL、策略/场景、原始JSON/NPZ、1080p50视频。',
 '- SHA256SUMS在归档内；tar.gz.sha256在归档外；不含deliverables递归与归档自身。',
 '- Python依赖需pip安装；非断网免安装二进制包。测试Linux/NVIDIA/CUDA12.x/Python3.12。',
 '- 新目录/新venv构建与示例已实测；未宣称Docker或第二物理机器已实测。','',
 '## 基础符合性（同构建、dh=.005、fp32=0、max_N=1e-6、subdiv=7）',
 '|例|三角|完成/必过门|CPU力差最大N|Wall P50/P99/均值ms|最大力差/F_1mm %|',
 '|---|---:|---|---:|---|---:|']
for x in C['rows']:
 lines.append(f"|{x['id']}|{x['triangles']}|{x['complete']} / {'PASS' if x['required_pass'] else 'UNPASSED'}|{x.get('cpu_force_diff_max_N')}|{trip(x['timing'])}|{x.get('analytic_normalized_max_pct')}|")
lines += [
 '- C3速度是有效前缀；含失败调用的墙钟见C3/mesh_static.json，不冒充完整任务速度。',
 '- C4按本轮规格未要求CPU重装配，不标CPU PASS。C1/C2/C5为独立CPU全力向量复核。',
 '- 误差三列原值为绝对N、/F_1mm、/F_local，完整曲线在summary.json；门为第二列<1%。',
 '- 旧圆柱1.162%/密球3.20%是旧口径史料，不与新分母数字混算。','',
 '## 任务与视频',
 '|任务|结果|Wall P50/P99/均值ms|物理/CPU|源commit|',
 '|---|---|---|---|---|',
 f"|STL圆柱50g抬升≥30mm稳持1.051s|PASS，滑移{F['task_score']['relative_slip_mm']:.4f}mm|{trip(F['wall_ms'])}|CPU8/8，native0，J/d正|{F['simulation_commit'][:7]}|",
 f"|G1 diagfix候选ONNX5s|5000步/250 Hall帧，前进{G['horizontal_displacement_m']:.3f}m|{trip(G['wall_ms'])}|CPU8/8，native0，minJ{G['min_J']:.4f}|{G['simulation_commit'][:7]}|",
 f"|胶囊链绕柱（非STL）|UNPASSED，1.45s/status6|有效前缀{trip(W['completed_step_wall_ms'])}|CPU8/10，柱接触428，pad native0|{W['simulation_commit'][:7]}|",
 '- 默认G1复现f954/status7；diagfix仅显式候选演示，未替换正式网格。',
 '- S6柱间隙最小0.155mm，线缆抬升34.89mm，接触弧仅8.55°，未完成绕柱/放下。',
 '- S6失败步耗时原驱动未记录，完整任务速度不认证；禁止用前缀13.64ms宣传通过。',
 '- 视频来自离线轨迹，无计时内OpenGL，无载荷箭头；失败视频定格明确标注，非新增仿真。',
 '- 视频目录runs/S4/videos、S5/videos、S6/videos；render_metrics.json绑定源commit与任务。',
 '- Event为跨步span，可含空泡，非逐核计算总和/纯PCIe。Wall计时mj_step，记录/CPU抽检在计时块外。','',
 '## V2.0六项审计',
 '|项|状态|证据/边界|','|---|---|---|',
 '|1 upper初始化|已修|圆柱证书17.10→10.13ms；ico6 338.53→50.25ms；lower差0。仅几何微基准。|',
 '|2 缓存/候选|部分|目标局部Hausdorff位移安全界已修；候选仍nf，密盒双指约1.058GiB。|',
 '|3 M2|已修|共享共面容差、保留近代表、不叠力、不除pair_count；仿射平面距离修复数值噪声。|',
 '|4 曲线/配对数|部分|同1e-6执行、真实pair最大1；圆柱通过，ico4全曲线未闭合。|',
 '|5 锐边/诊断|部分接口|回滚后缓存可读，不保证首错面持久化；A0a补点未做。|',
 '|6 保守推进迁入|未做|helper仅单测；生产保留原扫掠凸包证书/二分拒步，并非取消CCD。|',
 '- 原upper在首个叶后已有更新，不声称原来所有查询都全树遍历；实际计数见runs/S2。',
 '- lower恒等为两组冻结输入的观察，不概括为任意未收敛GJK下界逐位恒等定理。','',
 '## 边界',
 '- Mesh仅FR3 TOP/每垫单目标；无通用抓取规划，不保证任意曲面/薄壁/凹壁任务或实时速度。',
 '- 直角/锐边(r=0)跨棱不支持；平面内部接触与盒体加载另有通过证据。',
 '- 非凸环境碰撞须显式审核CoACD，触觉不静默凸包替代。',
 '- Hall为敏感中心点读出，有限敏感面积未验证；仿真非真机，ONNX只控关节不代算FEM。',
 '- 本保底版未执行：YCB、多目标、地形/高度场、Env类；后续冲刺独立记录。','',
 '## 复现',
 '    python3 -m venv .venv && source .venv/bin/activate',
 '    pip install -r requirements-lock.txt',
 '    bash apps/build.sh && apps/tactile test',
 '    export TACTILE_EXPERIMENTAL_MESH=1',
 '    python examples/fr3_my_stl.py --stl tests/assets/stl/box12.stl --output runs/my_part',
 '    python examples/g1_my_policy.py --steps 2 --output runs/my_policy_smoke',
 '    python apps/stl_conformance.py --output runs/recheck_$(date +%s)',
 '    python apps/run_stl_demo.py --output runs/new_cylinder_demo',
 '    apps/tactile g1 walk 5000 --mode 3 --mesh-override profiles/g1/candidates/compact_Z4B_diagfix.npz --output runs/new_walk']
assert len(lines)<=150
(R/'FINAL_DELIVERY_REPORT.md').write_text('\n'.join(lines)+'\n')
cap=['# 能力矩阵（S7保底版）','','mesh 后端 = 需 TACTILE_EXPERIMENTAL_MESH=1。仅限所测尺寸/工况。','',
 '|形状/地形|加载|能算|任务|精度/证据|','|---|---|---|---|---|',
 '|Box12 62.5×7.8125×62.5mm|已验证|三档+1mm|本轮自由抓取未测|C1 CPU/解析门PASS|',
 '|Cylinder1024 Ø10×62.5mm|已验证|三档+1mm|50g抬升稳持PASS|C2及S4 CPU PASS|',
 '|ico4 Ø10mm|已验证|0.1/0.3过，0.46中断|未验证|C3 UNPASSED|',
 '|dense box196608面|已验证|三档+1mm|未验证|C4解析门PASS，CPU未要求|',
 '|改名用户STL|已验证|三档+1mm|受控压入，非自由抓取|C5 CPU/解析门PASS|',
 '|直角/锐边 (r=0)|能加载|跨棱不支持|不支持|小锐边status6边界|',
 '|任意合格STL|接口已验证|不保证|需自配姿态/控制|未验证；≤200k面不等于实时保证|',
 '|G1 Plane默认|已有|f954中断|5s未通过|S5/default|',
 '|G1 Plane diagfix候选|已有|5000步|ONNX5s PASS|CPU8/8；Hall细网精度本轮未测|',
 '|CapsuleChain绕柱（非STL）|已有|2900步status6|UNPASSED|柱接触428，pad native0|',
 '|斜坡/圆角台阶/高度场|本版未做|未验证|未验证|后续冲刺独立记录|',
 '|YCB/多目标/Env类|本版未做|未验证|未验证|不冒充交付|']
(R/'docs/CAPABILITY_MATRIX.md').write_text('\n'.join(cap)+'\n')
print('report lines',len(lines),clean)

