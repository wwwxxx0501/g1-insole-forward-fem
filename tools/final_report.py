"""Generate a short, evidence-backed final ledger; missing gates remain NOT RUN."""
from pathlib import Path
import json,subprocess,hashlib,datetime
R=Path(__file__).resolve().parents[1]
import argparse
p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');args=p.parse_args()
OUT=R/'runs/S7/report_preview' if args.preview else R
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'docs').mkdir(exist_ok=True)
def read(name,default=None):
 p=R/name
 return json.loads(p.read_text()) if p.exists() else default
def trip(t):
 return '/'.join(f'{t[k]:.2f}' for k in ('p50','p99','avg')) if t else '未测'
old=read('runs/S7/conformance_final/summary.json',{})
fast=read('runs/T4_regression/fast/summary.json',{})
cases={}
for suite in [old,fast,read('runs/T4_regression/C4_report/summary.json',{})]:
 for row in suite.get('rows',[]):cases[row['id']]=dict(row,suite_commit=suite.get('commit'))
T1=read('runs/T1_40fps/summary.json',{});T2=read('runs/T2_terrain/summary.json',{});T3=read('runs/T3_ycb/summary.json',{})
G=read('runs/S5/summary.json',{});S6=read('runs/S6/summary.json',{});S6new=read('runs/T4_regression/S6/summary.json')
C3=read('runs/T4_regression/C3_subdiv12/mesh_static.json')
C3cpu=read('runs/T4_regression/C3_subdiv12/independent_mesh_cpu.json')
C3comparison=read('runs/T4_regression/C3_subdiv12/comparison.json')
clean=read('runs/T4_regression/clean_validation.json',{})
foot=read('runs/T2_terrain/toe_footprint.json',{})
videos=read('runs/final_videos/render_metrics.json',[])
report_base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
M=dict(release='final server-only source/asset delivery',report_content_base_commit=report_base,generated=datetime.datetime.now().isoformat(),physics=dict(dh_mm=.005,fast_math=False,FR3_online_max_N=.001,G1_online_max_N=.003,conformance_max_N=1e-6,native_support_N=0),conformance=cases,fast_regression=fast,C3_subdiv12=dict(run=C3,CPU=C3cpu,comparison=C3comparison),FR3_timing=T1,terrain=T2,YCB=T3,G1_candidate=G,S6_original_boundary=S6,S6_bounded_rescue=S6new,clean_validation=clean,videos=videos,unexecuted=['Heightfield','Multi-target P6','FR3TactileEnv/G1TactileEnv (explicitly outside this night scope)','Wave F','Docker/second physical-machine runtime test'],timing_scope='Wall/GPU spans include mj_step synchronization; recording, offline CPU and OpenGL are outside timed block; failed-call time retained where available')
M['report_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'DELIVERY_METRICS.json').write_text(json.dumps(M,ensure_ascii=False,indent=2))
lines=['export TACTILE_EXPERIMENTAL_MESH=1','# 最终交付：原始 STL 触觉后端（服务器侧）','',
 '已完成：可自包含构建的统一 C++/CUDA 引擎、原始三角面触觉接口、圆柱闭环演示、G1 候选网5秒ONNX行走、受控圆角台阶。','未完成：任意复杂STL抓取保证、默认ico4全曲线、15°静止不滑、YCB完整自由抓取；未过门不包装为成功。','先看：圆柱生产/clean64全窗均值35.41/29.32ms（25ms目标未过）；C3 subdiv12整条精度门通过，默认7与四件YCB仍保留边界。','',
 '## 交付与复现边界',
 '- 最终包：deliverables/tactile_sim_final_delivery_20261210.tar.gz；外部.sha256/.receipt.json给出实际哈希与发布源commit。',
 '- 内含源码、CUDA工具链、配置/网格/策略、原始JSON/NPZ、负例、脚本源码快照与精选1080p50视频；SHA256SUMS不递归打包归档自身。',
 '- Linux/NVIDIA/CUDA12.x/Python3.12已测；Python依赖需pip安装，不是断网免安装二进制包。未声称Docker/第二物理机器已实测。',
 '- SOURCE_COMMIT是包内最终源码commit；各JSON里的模拟commit/脚本哈希是各次测试实际版本，两者不混称同一轮。',
 '',
 '## 基础符合性：同dh=.005，max_N=1e-6，subdiv=7',
 '|例/源SHA|完成/必过门|CPU最大力差N|Wall P50/P99/全窗均值ms|最大ΔF/F1mm %|',
 '|---|---|---:|---|---:|']
for k in ['C1','C2','C3','C4','C5']:
 r=cases.get(k,{})
 lines.append(f"|{k}/{str(r.get('suite_commit',''))[:7]}|{r.get('complete')} / {'PASS' if r.get('required_pass') else 'UNPASSED'}|{r.get('cpu_force_diff_max_N','未测')}|{trip(r.get('timing'))}|{r.get('analytic_normalized_max_pct','未测')}|")
lines+=['- 各行源SHA分列；未复验行保留旧证据，不冒称同版本新测。C3不完整轨迹前缀不作完整任务速度；C4 CPU按规格未要求。',
 '- 误差保留绝对N、/F1mm、/F_local三列，门只看/F1mm；CPU复核是同一解的独立重装配，不是另一个独立求解轨迹。',
 f"- C3 subdiv12：{'完成' if C3 and C3.get('complete') else '未完成/未执行'}；CPU {'PASS' if C3cpu and C3cpu.get('pass_all') else 'UNPASSED/未执行'}，精度ΔF/F1mm最大={(C3comparison or {}).get('max_force_error_over_F1mm_pct','未测')}%，精度门={(C3comparison or {}).get('accuracy_pass','未测')}；原始记录runs/T4_regression/C3_subdiv12；不修改默认subdiv7或残差门。",
 f"- C3 subdiv12 Wall P50/P99/均值={trip((C3 or {}).get('wall_ms'))}ms；GPU span={trip((C3 or {}).get('gpu_event_span_ms'))}ms。完整到1mm的精度/收敛通过不等于实时通过；显式参数复现，不改默认7。",
 '',
 '## 圆柱完整1700步 A/B（同输入、18 Hall、0出图、CPU各8/8）',
 '|档|fp32/cache|Wall P50/P99/均值ms|GPU Event span P50/P99/均值ms|',
 '|---|---|---|---|',
 '|S4基线|0/0|99.87/424.99/112.46|见原始JSON|',
 '|T1 hull安全提速|0/0|67.30/252.26/73.61|见原始JSON|']
for row in T1.get('rows',[]):
 lines.append(f"|{row['mode']}|{row['fp32']}/{row['cached_lu']}|{trip(row['wall_ms'])}|{trip(row['gpu_event_span_ms'])}|")
lines+=['- 两档均完成真实50g自由抓取、抬升≥30mm、悬空稳持≥1s；clean64在本用例更快，不能把P50过线写成均值/P99过线。',
 '- 时间均为每个1ms物理子步墙钟；30/40 FPS指求解子步吞吐，不等于1×实时1kHz。视频按虚拟时间50Hz离线播放。',
 '- clean64指fp32=0/cache=0；既有线性/切线组件仍含FP32，不冒称全引擎纯FP64。独立CPU按在线1e-3N平衡门及发布力差<1e-9N验收。',
 '- 6点缓存Hausdorff免检仅在严格正下界成立时生效，其余原精确认证；mode4/5无符号反转，建缓存开销与完整步均已计入相应口径。',
 '',
 '## G1真实行走与受控地形',
 f"- diagfix显式候选：{G.get('steps')}步/{G.get('simulation_s')}s，Hall{G.get('Hall_frames')}帧、CPU{G.get('CPU_pass')}/{G.get('CPU_checks')}；Wall {trip(G.get('wall_ms'))}ms；minJ={G.get('min_J')}。",
 '- 默认compact_Z4B仍保留，f954中断边界不隐藏；候选未替换正式默认，本轮不补造新的F10精度结论。',
 '|受控地形|步数|Wall P50/P99/均值ms|minJ/min_d mm|',
 '|---|---:|---|---|']
for row in T2.get('rows',[]):
 lines.append(f"|{row['name']}|{row['steps']}|{trip(row['wall_ms'])}|{row['min_J']:.5g}/{row['min_d_mm']:.5g}|")
lines += [f"- 脚板载荷夹具不是整机爬坡/爬台阶：每脚17.5kg、踝/体锁定；台阶前掌探出{foot.get('toe_overhang_mm',0):.3f}mm，支承参考面积{100*foot.get('supported_area_fraction',0):.3f}%。",
 '- 15/17/20°末300ms切向位移约27.55/45.82/87.08mm；15°静止门未过。正则摩擦可能贡献蠕滑，未做单因因果证明，不更改μ凑通过。',
 '- 三档2/5/10mm圆角Box及三斜坡最终双脚CPU共12/12，按G1在线.003N与力差<1e-9N；d/J均正、native0。',
 '- 图像采用真实芯片坐标与面载荷；原100mm厚错误场景/脚跟跨棱控制均保留，只有toe*_correct_geometry为前掌正式夹具。',
 '- 高压带无平滑截线证据另见edge_band_audit.json；名义侧界与圆角顶面附近分开统计，不把黑色非接触区涂成载荷。',
 '',
 '## YCB与线缆（失败原样交付）',
 '- 失败预览在runs/T3_ycb/preview_videos；仅有1–3个已记录帧时明确加2s末态定格，不冒充完整抓取。',
 '- 四件官方Google16k均已下载；8k减面距离证书未闭合时保留原网，面数目标UNPASSED，不静默改凸包。',
 '- 糖盒、瓶子、高尔夫球扫描在初触/认证处停步，未完成自由抓取；杯子原扫描自交被拒，明确synthetic_equivalent空心带柄杯仍未完成抓取。',
 '- 杯口原始面/CoACD独立射线记录在cavity_probe.json；CoACD仅环境碰撞4/8，原始触觉目标0/0，桌面8/4，质量与真体积惯量显式记录。',
 '- Native环境接触是MuJoCo软接触，L0记录约1mm瞬态压陷，严格零穿桌门不冒标PASS；FEM d>0另行认证。',
 '- 独立CPU的无载/有效前缀不当作整项成功。R21.35mm规则三角球三档CPU6/6，但ΔF/F1mm最大1.014%仍未过1%，不代表原始YCB球。',
 f"- S6原边界：CapsuleChain非Mesh，1.45s处status6；本轮15min补救结果见runs/T4_regression/S6/summary.json：{S6new.get('decision') if S6new else '尚未执行/未完成'}。",
 '- 线缆绕柱原生环境接触允许，指垫↔线缆native必须0；未完成绕柱不以“安全停手”冒充完整缠绕。',
 '',
 '## 隔离构建与视频',
 f"- 06:00干净venv预编/最终示例复验：{clean.get('status','未完成')}，细项见runs/T4_regression/clean_validation.json。",
 '- 本地完整CTest结果见runs/T4_regression/ctest.log；不得用旧11/11代替本轮复验。']
if S6new:
 lines += ['','### S6限时补救实际结果（失败保留）','|夹力档N|完成虚拟时间s|绕柱接触/角度|CPU|Wall P50/P99/均值ms|','|---|---:|---|---|---|']
 for a in S6new.get('attempts',[]):
  score=a.get('task_score',{})
  lines.append(f"|{a.get('force_setpoint_N')}|{.0005*a.get('accepted_steps',0):.3f}|{score.get('pillar_contacts_total')}/{score.get('maximum_contact_arc_deg')}°|{a.get('CPU_pass')}/{a.get('CPU_checks')}|{trip(a.get('accepted_step_wall_ms'))}|")
 lines += ['- 0.95s触发min_d<5e-4mm保护：取线/抬升/末1s稳持通过，绕柱未开始，不判绕线成功。原驱动已逐字节恢复；候选代码和全部失败原始数据保留。','','### 视频清单','|视频|模拟源commit|说明|','|---|---|---|']
for v in videos:
 lines.append(f"|{Path(v.get('video','')).name}|{str(v.get('source_commit',''))[:7]}|{v.get('status')}，完成={v.get('complete_simulation')}|")
lines += ['- 所有视频离线渲染、无载荷箭头。G1旧皮肤坐标仅作显示纠偏，原力/压力/Hall/动力学未改；不完整视频的末态定格明确标注。',
 '',
 '## 六项审计与能力边界',
 '- upper初始化/紧化、缓存guard、设备地址<2^53、M2共面特征去重已修；候选容量仍nf，dense双指约1.058GiB；不承诺任意网格实时。',
 '- A0a动态见证补点未做；conservative_advance未迁入生产；生产仍用原扫掠凸包/二分CCD，拒步边界保留。',
 '- 只认证FR3 TOP/单目标刚体，不含任意抓取规划、薄壁凹腔任务保证、多目标P6、Heightfield或Env类；Wave F未启动。',
 '- CPU数学一致性不等于真机准确；有限Hall敏感面积、温漂/迟滞/安装重复性、物体磁扰未验证。ONNX只控关节，不代算FEM。',
 '',
 '## 一键复现',
 '    python3 -m venv .venv && source .venv/bin/activate',
 '    pip install -r requirements-lock.txt',
 '    bash apps/build.sh && apps/tactile test',
 '    export TACTILE_EXPERIMENTAL_MESH=1',
 '    python apps/stl_conformance.py --only C1 C2 C5 --output runs/recheck_fast',
 '    python examples/fr3_my_stl.py --stl tests/assets/stl/box12.stl --output runs/my_part',
 '    python examples/g1_my_policy.py --steps 2 --output runs/my_policy',
 '    python apps/run_stl_demo.py --clean64 --output runs/my_cylinder',
 '    apps/tactile g1 walk 5000 --mode 3 --mesh-override profiles/g1/candidates/compact_Z4B_diagfix.npz --output runs/my_walk']
assert len(lines)<=150, len(lines)
(OUT/'FINAL_DELIVERY_REPORT.md').write_text('\n'.join(lines)+'\n')
cap=['# 原始STL能力矩阵（最终实测）','','mesh 后端 = 需 TACTILE_EXPERIMENTAL_MESH=1；通过项只覆盖所测尺寸/载荷/采样密度。','',
 '|形状/地形|加载|计算/任务|速度与边界|','|---|---|---|---|']
for key in ['C1','C2','C3','C4','C5']:
 row=cases.get(key,{});cap.append(f"|{key}|已有测试|{'PASS' if row.get('required_pass') else 'UNPASSED'}，受控压入|Wall P50/P99/均值 {trip(row.get('timing'))}ms|")
if C3:
 cap.append(f"|C3 subdiv12补救|本轮测试|完成={C3.get('complete')}，CPU={(C3cpu or {}).get('pass_all',False)}，精度门={(C3comparison or {}).get('accuracy_pass',False)}|独立配置；不修改默认7；见C3_subdiv12|")
cap += [
 '|Cylinder1024 Ø10×62.5mm|已验证|50g自由抬升/稳持PASS，CPU8/8|clean64均值29.32ms，P99 176.01ms；非全场景40FPS|',
 '|R21.35mm规则ico4|已验证|三档压入/CPU6/6；未测自由抓取|ΔF/F1mm 1.014%，精度门UNPASSED|',
 '|直角/锐边 (r=0)|可加载|跨棱不支持|小锐边status6边界|',
 '|任意合格STL|有明确校验/拒绝接口|不保证收敛/抓取/实时|原始面，不静默凸包替代；需自配姿态和控制|',
 '|四件YCB/显式杯子等效件|部分加载/原杯自交拒绝|完整自由抓取UNPASSED|详情runs/T3_ycb|',
 '|G1默认Plane|已有|f954边界|未替换默认|',
 '|G1 diagfix候选Plane|已验证|ONNX5000步/5s及CPU8/8|Wall46.12/588.97/77.88ms，本轮不补造F10精度|',
 '|G1旋转Plane15/17/20°|已验证|受控脚板加载，CPU6/6|15°静止不滑UNPASSED，不是整机斜坡行走|',
 '|G1 r=.5mm Box2/5/10mm|已验证|前掌受控跨棱支撑、CPU6/6|非整机爬台阶，非锐边|',
 '|Heightfield/多目标P6/Env类|未实现或未执行|不支持|不将接口预留冒充实现|',
 '|S6 CapsuleChain绕柱|非Mesh|原边界/新补救分列|不得作为STL验证|']
(OUT/'docs/CAPABILITY_MATRIX.md').write_text('\n'.join(cap)+'\n')
print(json.dumps(dict(report_lines=len(lines),report_content_base_commit=report_base,conformance={k:r.get('required_pass') for k,r in cases.items()},speed_goal_pass=T1.get('speed_goal_pass'))))

