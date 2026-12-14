"""Rebuild authoritative V2 tables from immutable raw evidence; no acceptance relaxation."""
from pathlib import Path
import json,hashlib,subprocess,numpy as np
R=Path(__file__).resolve().parents[1];V=R/'runs/V2'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
inputs={}
def read(name):
 p=R/name
 if not p.is_file():return {}
 inputs[str(p.relative_to(R))]=digest(p);return json.loads(p.read_text())
def stat(a):
 a=np.asarray(a,float);return dict(p50=float(np.median(a)),p99=float(np.quantile(a,.99)),avg=float(a.mean())) if len(a) else None
def triple(t):return '/'.join(f'{t[k]:.2f}' for k in ['p50','p99','avg']) if t else '未完成/未测'
def raw_run(name):
 d=read(name);rows=d.get('rows',[]);values=[x['wall_ms'] for x in rows if 'wall_ms' in x];bad=d.get('failed_wall_ms')
 cpu=[c for row in rows for c in row.get('independent_cpu',[])]
 result=dict(raw=name,complete=bool(d.get('complete')),action=d.get('action_pass'),steps=len(rows),wall_ms=stat(values),failed_frame=d.get('failed_frame'),error=d.get('error'),failed_wall_ms=bad,CPU_checks=len(cpu),CPU_pass=bool(cpu) and all(c.get('cpu_pass',c.get('online_pass',False)) for c in cpu),CPU_max_force_diff_N=max((c.get('wrench_delta_N',c.get('published_force_diff_N',0)) for c in cpu),default=None),GPU_event_ms=stat([x.get('event_span_ms',x.get('event_ms',x.get('gpu_event_span_ms'))) for x in rows if any(k in x for k in ['event_span_ms','event_ms','gpu_event_span_ms'])]))
 if not result['complete']:
  result['accepted_prefix_wall_ms']=result.pop('wall_ms')
  result['attempted_window_ms']=stat(values+[bad]) if bad is not None else None
  result['timing_scope']='Incomplete prefix is not completed-task FPS; failed call included only when measured.'
 return d,result
B={}
B['B1']=dict(ctest='11/11',pytest='3/3',strict_C2=read('runs/V2/B1/C2_strict/summary.json'),G1_five_steps=raw_run('runs/V2/B1/G1/walk_mode3_Z4B_calibrated_5.json')[1],decision='setdefault before binding; explicit overrides win; strict reference strips optional online polish floor')
B['B2']={}
for tag in ['mask_off','mask_on']:B['B2'][tag]=raw_run('runs/V2/B2/'+tag+'/smoke_1700_cylinder_STL.json')[1]
B['B2']['decision']='No measured benefit; new graph mask reverted. V1 safe derived-cache empty reductions retained. No unsafe stale write or analytic-only SPD enabling.'
B['B3']={}
for tag in ['air_off','air_on']:
 d,x=raw_run('runs/V2/B3/'+tag+'/walk_mode3_Z4B_calibrated_1500.json');rows=d['rows'];count=np.array([np.count_nonzero(abs(np.asarray(a['wrenches'])[:,2])>1e-9) for a in rows]);times=np.array([a['wall_ms'] for a in rows])
 x['foot_bins']={str(k):dict(n=int(sum(count==k)),wall_ms=stat(times[count==k])) for k in range(3)}
 x['graph_exit_frames']=[a['i'] for a in rows if any(y[0] for y in a['primary_exit_info'])]
 x['native_max_N']=max(max(map(abs,a['native_Fz_N'])) for a in rows);x['min_J']=min(np.asarray(a['check'])[:,1].min() for a in rows);x['min_d_mm']=min(np.asarray(a['check'])[:,2].min() for a in rows);B['B3'][tag]=x
B['B3']['decision']='Retained mean improvement; P99 worsens and loaded-foot exits persist. Explicit diagfix candidate NOT promoted to default. Bins count abs(published Fz)>1e-9 N, not the graph conservative air predicate.'
B['B4']=read('runs/V2/B4/summary.json')
C=read('runs/V2/C/summary.json')
D=read('runs/V2/D/metrics.json')
_,diag=raw_run('runs/V2/C/cylinder_diagnostics/smoke_1700_diagnostics.json')
raw=read('runs/V2/C/cylinder_diagnostics/smoke_1700_diagnostics.json');samples=[p for a in raw['rows'] for p in a.get('tangent_slip_audit',{}).get('pads',[]) if p['valid']]
diag['tangent_material_pairs']=dict(samples=len(samples),max_closure_error_mm=max(p['closure_error_mm'] for p in samples),max_interface_mm=max(float(np.linalg.norm(p['slip_interface_vec_mm'])) for p in samples),max_skin_shear_mm=max(float(np.linalg.norm(p['skin_shear_vec_mm'])) for p in samples),scope='tracked initial material pairs / fixed reference tangent, NOT Eulerian contact migration; scoring only')
v1=read('deliverables/tactile_sim_delivery_v1_20261210.tar.gz.receipt.json')
video=read('runs/final_videos/render_metrics.json')
backup=V/'D/v1_root_metrics.json'
if backup.exists():old=read(str(backup.relative_to(R)))
else:
 old=read('DELIVERY_METRICS.json');backup.write_text(json.dumps(old,ensure_ascii=False,indent=2,allow_nan=False))
cpp_diff=subprocess.check_output(['git','diff','--name-only',D['source_commit'],'HEAD','--','cpp','adapters','apps','configs','CMakeLists.txt'],cwd=R,text=True).splitlines()
M=dict(version='V2',schema='tactile_delivery/2',source_commit_before_report=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),V1=v1,B=B,C=C,clean_validation=D,diagnostic_validation=diag,videos=video,post_clean_runtime_changes=cpp_diff,physics=dict(dh_mm=.005,tolerances_unchanged=True,default_G1='profiles/g1/compact_Z4B.npz',explicit_G1_candidate='profiles/g1/candidates/compact_Z4B_diagfix.npz',FR3='profiles/fr3/h1.4_z4f1.npz',native_pad_support_N=0,adaptive_witness_candidate_retained=False,fast_math=False),V1_evidence=old)
M['producer']=dict(script='tools/v2_report.py',sha256=digest(Path(__file__)),input_sha256=inputs,scope='Re-derived/wrapped report; old raw embedded hashes and dispatch snapshots remain producer authority, never substituted by today source hash')
text=json.dumps(M,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
(R/'metrics.json').write_text(text);(R/'DELIVERY_METRICS.json').write_text(text)
lines=['# tactile_sim V2 最终交付报告','',
'V1 已不可覆盖封存；V2 完成接口默认值、G1 悬空脚认证与 Box 紧凑特征优化，以及真实 YCB 边界诊断。**四件官方扫描完整 L0–L2：0/4，通过不了的门不改判。**','',
'## 验证与交付口径','',
'- 严守 dh=0.005 mm、原收敛容差、J>0/d>0、触觉原生帮托0、overflow0；未引入凸包触觉替代，未启用 fast_math。',
'- 每步保留生产 FP64 终判；独立 CPU 是同一已计算状态的完整残差重装配与发布力核对，非第二条独立 CPU 动力学轨迹；抽检不冒充逐帧 CPU 全检。',
'- 新源码/空 build 的独立依赖环境重编通过：CTest11/11、FR3完整33帧例程+CPU、G1五步例程+CPU、Env unittest/pytest3/3。依赖venv复用，非Docker或第二台物理机器。',
'- 正式入口与示例仅依赖本包相对资源。源码由 SOURCE_COMMIT/归档外 receipt 指定；归档含全部原始负例与源码版本索引。',
'- 速度三列均为 Wall P50/P99/全窗均值ms；CUDA Event跨度在 metrics.json 同列给出，不解释成纯核时长。诊断拷贝/离线CPU不混入物理计时，dispatch总耗时另存。',
'','## B：同输入提速','',
'|用例/开关|改前 P50/P99/均值ms|改后 P50/P99/均值ms|结论|','|---|---|---|---|']
b=B['B2'];lines.append(f"|FR3原圆柱1700步/图掩码|{triple(b['mask_off']['wall_ms'])}|{triple(b['mask_on']['wall_ms'])}|CPU8/8各组；无收益，撤回|")
b=B['B3'];lines.append(f"|G1 diagfix候选1500步/悬空认证|{triple(b['air_off']['wall_ms'])}|{triple(b['air_on']['wall_ms'])}|CPU8/8各组；均值改善，P99未改善|")
for h in [2,5,10]:
 rr=B['B4']['rows'];off=next(x for x in rr if x['case']=='compact_off/'+str(h));on=next(x for x in rr if x['case']=='compact_on/'+str(h))
 lines.append(f"|G1 Box {h}mm/紧凑特征|{triple(off['timing']['wall_ms'])}|{triple(on['timing']['wall_ms'])}|CPU各2/2；采用，仍非实时|")
lines+=['','- G1一脚承重均值48.42→39.39ms；全局主图退出5→6，仍在f950–959恢复。没有将均值改善宣称P99改善或30FPS通过。',
'- G1 Box MG复用请求被已有Plane专用门拒绝；Python显式警告并记录实际fresh-factor路径，未绕过C++保护。Plane原复用保留。',
'- 原始默认Z4B不改；diagfix仅显式候选。15°斜坡受控脚板仍滑27.55mm（后半窗），不宣称整机陡坡行走。',
'- B1缺省环境应用与用户显式覆盖均经测试；环境调优是进程级，跨家族对拍需明确设置或独立进程。','',
'## C：四件真实扫描与根因','',
'|物体|L0静置完成|严格L1完整/CPU|q12自由抓取|q24自由抓取|总门|','|---|---|---|---|---|---|']
for x in C['rows']:
 a=x['L2_q12'];b=x['L2_q24'];q12=f"f{a['failed_frame']} / {a['error']}" if a['accepted_steps'] else '未启动：几何拒绝';q24=f"f{b['failed_frame']} / {b['error']}" if b['accepted_steps'] else '未执行'
 lines.append(f"|{x['case']}|{x['L0_complete']}|{x['L1_complete']} / CPU前缀{x['L1_CPU_checks']}次|{q12}|{q24}|UNPASSED|")
lines+=['','- 瓶/球保存状态中，连续局部间隙~5e-9mm，而同面已有采样最近距~.0027–.0034mm，属于严重局部欠分辨；不是整面无力。MG-off同状态重放仍失败。',
'- 静态q24能恢复两件的原失败单步并CPU通过，但全轨迹仍失败，单步不冒充完整任务。所有未完成速度只标前缀/含已测失败调用，见metrics，不报成功FPS。',
'- 实验A0a局部面积守恒补点未过原C2首接触，全部生产改动已撤回；拒绝源码仅保留runs/V2/C/A0a。恢复后CTest11/11及严格C2/CPU通过。',
'- 原杯自交370/1209仍拒绝；6k减面不水密且Hausdorff约.35mm>.15mm，微小并集也不水密，两者均未采用。未用合成杯冒充真实扫描。',
'- L0桌面使用显式CoACD4/8对桌面8/4软接触，可有原表面轻微软穿透，单列原始间隙；FEM原三角目标0/0，原生指垫帮托为0。未宣称原表面桌面严格零穿透。',
'- 新诊断圆柱完整1700步动作PASS/CPU8/8；2102个固定材料点对切平面三量闭合1.15e-15mm。该量区分皮肤剪切和界面相对运动，非欧拉接触斑迁移，也不供控制器使用。','',
'## 保留能力与未闭合边界','',
'- 已验证STL圆柱抬升/稳持、受控Plane/Box/凹角组件及C3 q12曲线不替代任意形状抓取保证；小锐边块/default C3 q7仍有边界。',
'- G1候选旧5000步真ONNX行走及本轮1500步均保留；默认网f954旧边界、急刹独立细网未闭合，不强行转正。',
'- S6为真实取线/碰柱后实测8.30°限角稳持，非完整缠绕/放下；10N皮肤剪切2.90mm和20N38.9N停滞保留，Wave F未启动。',
'- 222点实物标定参数与名义/FR3隔离不重拟合；数值复核不等于对实物磁场标定全精度通过。',
'- Heightfield、多目标同触、任意STL稳定抓取/实时保证均不作为已完成能力。','',
'## 归档与视频','',
f"- V1：{v1.get('archive')}；{v1.get('archive_bytes')} bytes；SHA256 {v1.get('archive_sha256')}。",
'- V2：deliverables/tactile_sim_delivery_v2_20261210.tar.gz；归档外.sha256/.receipt.json绑定最终SOURCE_COMMIT。canonical final包在V2校验后原子更新，V1快照不动。',
'- runs/V2/D/provenance_index.json逐份绑定JSON内容与已记录的生成脚本/输入；未记录原始生成器的历史中间聚合明确标注，不伪补当前脚本哈希。',
'- 精选1080p视频保留5条既有证据：原圆柱、diagfix候选G1、规则球控制、S6限角稳持、早期S6失败（明确未完成）。四件真实YCB成功视频0条；不渲染伪成功。',
'- 完整指标：metrics.json（DELIVERY_METRICS.json同内容别名）；原始证据runs/V2；来源索引runs/source_snapshots；SHA256SUMS在独立staging生成并逐项验证。','']
(R/'FINAL_DELIVERY_REPORT.md').write_text('\n'.join(lines))
caps=['# V2 能力矩阵','', '|模块|实测状态|边界|','|---|---|---|',
'|跨机源码构建|新源树/空build、CTest11/11及示例/Env通过|同一RTX3060独立依赖环境；非第二台机器|',
'|原三角STL接入|显式experimental开关、拓扑/自交/溢出fail-closed|不静默换凸包；不保证任意件收敛|',
'|原STL圆柱50g|1700步抬升/稳持与CPU8/8通过|均值25ms门仍未过；P99单列|',
'|C3 ico4|q12至1mm及独立CPU通过|默认q7边界保留；A0a试验撤回|',
'|真实YCB四件|0/4完整L0–L2|糖盒246、瓶q24 146、球q24 47；原杯自交拒绝|',
'|G1默认Z4B|源码/网格保留|f954旧边界，不强行替换|',
'|G1 diagfix候选|旧5000步+本轮1500步及CPU通过|本轮P50/P99/均值38.63/284.17/57.24ms；非30FPS|',
'|G1受控Box2/5/10mm|紧凑特征+CPU6/6通过|非整机台阶行走；MG复用Plane专用|',
'|15/17/20°受控脚板|平衡与CPU6/6通过|15°静止不滑UNPASSED|',
'|标准Env|3×5步契约冒烟通过|不是抓取规划器/步态保证；环境默认进程级|',
'|切平面三量|固定材料点对诊断/圆柱验证|不是欧拉接触斑迁移；严禁喂控制器|',
'|S6线缆|5s限角稳持、真实碰柱、CPU10/10|8.30°；非完整绕柱/放下|',
'|10N/20N防滑|保持真实边界|2.90mm皮肤剪切 /38.9N停滞|',
'|Heightfield/多目标/Wave F|未完成/暂停|不把预留接口当完成|','']
(R/'docs/CAPABILITY_MATRIX.md').write_text('\n'.join(caps))
print(json.dumps(dict(status='REPORTS_WRITTEN',clean=D['status'],YCB=0,report_lines=len(lines),runtime_changes_after_clean=cpp_diff)))

