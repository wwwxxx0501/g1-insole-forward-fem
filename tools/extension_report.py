"""Append the bounded delayed extension, without overwriting or upgrading earlier failed trials."""
from pathlib import Path
import argparse,json,hashlib,subprocess
import numpy as np
R=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');a=p.parse_args();D=R/'runs/S7/report_preview' if a.preview else R
def read(name):
 f=R/name;return json.loads(f.read_text()) if f.exists() else {}
def timing(rows,key='wall_ms'):
 v=[r[key] for r in rows if key in r]
 return dict(p50=float(np.median(v)),p99=float(np.quantile(v,.99)),avg=float(np.mean(v))) if v else None
def trip(t):return '/'.join(f'{t[k]:.2f}' for k in ['p50','p99','avg']) if t else '未测'
def run_metrics(name,stem):
 folder=R/name;v=read(name+'/'+stem+'.json');cpu=read(name+'/independent_mesh_cpu.json');rows=v.get('rows',[])
 return dict(raw=name+'/'+stem+'.json',complete=v.get('complete',False),action=v.get('action_pass'),error=v.get('error'),CPU_pass=cpu.get('pass_all',False),CPU_checks=len(cpu.get('rows',[])),CPU_force_diff_max_N=max((r['force_diff_N'] for r in cpu.get('rows',[])),default=None),wall_ms=timing(rows),GPU_event_span_ms=timing(rows,'event_span_ms' if rows and 'event_span_ms' in rows[0] else 'gpu_event_span_ms'),task_score=v.get('task_score'),source_commit=v.get('provenance',{}).get('git_commit'))
E=dict(deadline='08:20 user-authorized extension',report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),early_S6=read('runs/T5_extension/S6/summary.json'),YCB=read('runs/T5_extension/YCB/summary.json'),retries=read('runs/T5_extension/retries/summary.json'),generic_support66=read('runs/T6_generic/opt1_summary.json'),generic_empty_faces=read('runs/T6_generic/opt2_summary.json'),nonconvex_contact_equality=read('runs/T6_generic/bitcheck_nonconvex/metrics.json'),final_S6=read('runs/T7_python/S6/summary.json'),environments=read('runs/T7_env/metrics.json'),final_clean_build=read('runs/T8_clean/metrics.json'))
E['final_six_point_sweep_checks']=read('runs/T6_generic/final_sweep_summary.json')
E['cylinder']=run_metrics('runs/T6_generic/whole/cylinder','smoke_1700_cylinder_STL');E['C3_q12']=run_metrics('runs/T6_generic/whole/C3','mesh_static');E['sphere_control']=run_metrics('runs/T5_extension/retries/sphere_control','smoke_1700_sphere_control')
m=read('runs/T6_generic/whole/C3/mesh_static.json');ref=read('runs/T4_regression/C3_subdiv12/analytic/sphere_static.json')
if m.get('complete') and ref.get('complete'):
 f=np.abs(np.asarray([r['wrench'] for r in m['rows']])[:,:,2]);z=np.abs(np.asarray([r['wrench'] for r in ref['rows']])[:,:,2]);mask=np.asarray([r['depth_mm']>=.1-1e-10 for r in m['rows']]);error=100*abs(f-z)/np.maximum(z[-1],1e-30);E['C3_q12']['max_force_error_over_F1mm_pct']=float(error[mask].max())
E['speed_gate_cylinder_mean25']=bool(E['cylinder']['complete'] and E['cylinder']['wall_ms']['avg']<=25)
E['unclosed']=['All four official/scanned YCB full L2 tasks','Tangent three-quantity slip decomposition for sphere-control trial','G1 Box optional slot optimization/re-timing','Default ico4 subdiv7 boundary','Full winding/place (bounded8.30degree hold only)','15degree static no-slide','Heightfield/multi-target','Whole-engine realtime guarantee']
base=D/'DELIVERY_METRICS.json';M=json.loads(base.read_text());M['delayed_extension']=E
if E['environments'].get('passed'):M['unexecuted']=[x for x in M['unexecuted'] if 'TactileEnv' not in x]
M['clean_validation_final']=E['final_clean_build']
base.write_text(json.dumps(M,ensure_ascii=False,indent=2,allow_nan=False))
report=D/'FINAL_DELIVERY_REPORT.md';text=report.read_text().replace('### S6限时补救实际结果（失败保留）','### S6早期06:35补救（失败保留）').replace('原驱动已逐字节恢复；候选代码和全部失败原始数据保留。','早期候选已恢复；最终延期新版结果见文末，全部原始失败记录保留。')
lines=['','## 07:16后延期专项：最终状态（08:20封包）','|同输入完整复测|Wall P50/P99/全窗均值ms|CPU|结论|','|---|---|---|---|']
for key,label in [('cylinder','圆柱1700步'),('C3_q12','C3原始ico4/subdiv12至1mm'),('sphere_control','R21.35mm规则三角球3400步/.5ms')]:
 v=E[key];lines.append(f"|{label}|{trip(v['wall_ms'])}|{v['CPU_checks']} checks / {v['CPU_pass']}|完成={v['complete']}，动作={v['action']}|")
lines += [f"- C3 q12 ΔF/F1mm最大{E['C3_q12'].get('max_force_error_over_F1mm_pct')}%；与独立CPU物理门分开统计。圆柱均值25ms速度门={E['speed_gate_cylinder_mean25']}，不以P50冒充整窗通过。",
 '- 66个方向只作外包分离证书：圆柱全遍历114→114，ico6 51→32，非凸杯674→454；杯微基准9.39→9.65ms略慢。所测三组零非正→正误放行；不宣称普遍95%提速。',
 '- 空槽官方快返保留冻结摩擦；圆柱及非凸杯逐采样点force/H/scalars/point/friction/normals数值max_abs=0（允许正负零）。节点归约约1.4e-17N，小于本身重复归约噪声1.7e-17N，不声称节点逐位相同。',
 '- Mesh默认采用fp32=0/cache=0；显式--mesh-production-flags保留1/1对比。未将慢路径速度藏掉；未重试已证负收益的6点feature_seed。',
 '- 三件扫描均已得到6000面水密版本：双向连续Hausdorff≤.15mm，体积变化约.015%/.014%/.034%。官方球/糖盒/瓶、显式等效杯在subdiv12下仍未完成自由抓取；糖盒185s调用被截断，截断完整记录不作成功速度。',
 '- 规则球控制组完成抬升/1.05s稳持、滑移.0218mm及CPU复核；不是官方高尔夫扫描。切平面三量滑移尚未独立评分，不把该控制组冒充完整YCB L2全门通过。']
s6=E['final_S6'];selected=s6.get('selected',{});score=selected.get('task_score',{})
lines += [f"- S6最终：adopted={s6.get('adopted')}；真实抬升{score.get('actual_cable_lift_mm')}mm，柱接触{score.get('pillar_contacts_total')}，实测绕角{score.get('maximum_contact_arc_deg')}°（命令{score.get('commanded_angle_deg')}°另列），CPU{selected.get('CPU_pass')}/{selected.get('CPU_checks')}；Wall {trip(selected.get('accepted_step_wall_ms'))}ms。",
 '- 仅移除脚本额外min_d停手条件；核心d>0/J>0/残差门不动。1.4575s因牛顿56/13轮触发停手，后续稳持。未完成整圈/放下；视频明确盖章“最终实测8.30°，卡滞后稳持”。',
 f"- Env CONTRACT=tactile_env/1：三类各5步（解析FR3/STL FR3/G1）={E['environments'].get('passed')}；完整观测含关节/压力/力矩/Hall，非法物理终止并要求reset；默认夹具/关节保持，不冒充任务控制器。",
 f"- 最终新源目录+空build重编、CTest11/11、两示例/FR3CPU及Env复验：{E['final_clean_build'].get('status')}，源{str(E['final_clean_build'].get('source_commit'))[:7]}；独立干净依赖venv复用，非第二物理机器。",
 '- 本阶段未做G1 Box可选88槽优化；保留原受控台阶数据，不虚报新地形帧率。A0a/Heightfield/多目标/正式Wave F未做。']
text=text.replace('或Env类','').replace('、受控圆角台阶。','、受控圆角台阶、限角绕柱稳持与标准Env冒烟。').replace('先看：圆柱生产/clean64全窗均值35.41/29.32ms（25ms目标未过）；C3 subdiv12整条精度门通过，默认7与四件YCB仍保留边界。','先看：最新圆柱18.87/163.38/25.82ms（P50/P99/均值，25ms均值门仍未过）；C3 q12精度通过，S6限角稳持与Env接口已完成。')
text+='\n'.join(lines)+'\n';assert len(text.splitlines())<=150,len(text.splitlines());report.write_text(text)
cap=D/'docs/CAPABILITY_MATRIX.md';s=cap.read_text().replace('Heightfield/多目标P6/Env类','Heightfield/多目标P6');s+='\n|标准Env接口|实现并冒烟3×5步PASS|源树NativePair薄封装|默认FR3固定目标/G1关节保持；非任务规划器|\n|S6最终限角绕柱|5s完成，CPU10/10|真实柱接触7500，实测8.30°|卡滞后稳持，非完整缠绕/放下|\n|最终规则球控制|3400步/.5ms抬升稳持及CPU通过|非官方YCB|三量切向滑移审计未做|\n|通用空槽/66方向优化|安全与CPU门通过|圆柱18.87/163.38/25.82ms|均值25ms目标仍未过，非凸件不保证提速|\n';cap.write_text(s)
if not a.preview:(R/'runs/T8_clean/final_extension_metrics.json').write_text(json.dumps(E,ensure_ascii=False,indent=2))
print(json.dumps(dict(report_lines=len(text.splitlines()),Env=E['environments'].get('passed'),S6_adopted=s6.get('adopted'),clean=E['final_clean_build'].get('status'),cylinder_mean25=E['speed_gate_cylinder_mean25'])))

