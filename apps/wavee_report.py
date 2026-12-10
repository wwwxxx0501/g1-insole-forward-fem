"""Authoritative Wave E report. Simulation completion, actions and speed are distinct."""
from pathlib import Path
import json,numpy as np,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1];F=ROOT/'deliverables/final_release';E=F/'waveE';V=F/'videos'
def stats(a):
 a=np.array(a,float)
 return dict(avg_ms=float(a.mean()),p50_ms=float(np.percentile(a,50)),p99_ms=float(np.percentile(a,99)),fps=float(1000/a.mean())) if len(a) else None
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
runs=[]
for p in sorted(E.rglob('*.json')):
 try:d=json.loads(p.read_text())
 except Exception:continue
 if not isinstance(d,dict) or not d.get('rows') or 'wall_ms' not in d['rows'][0]:continue
 rows=d['rows'];name=p.stem
 native=[max(np.atleast_1d(r.get('native_finger_N',r.get('native_N',r.get('native_Fz_N',0))))) for r in rows]
 item=dict(name=name,file=str(p.relative_to(F)),complete=d.get('complete',False),recorded_steps=len(rows),simulation_s=len(rows)*.001,requested_steps=d.get('steps_requested',d.get('requested')),
   wall=stats([r['wall_ms'] for r in rows]),gpu_event_span=stats([r.get('event_span_ms',r.get('event_ms',0)) for r in rows]),
   graph_exit_frames=sum(any(v[0]!=0 for v in r.get('primary_exit_info',[])) for r in rows),native_max_N=float(max(native)),error=d.get('error'))
 checks=[]
 if 'check' in rows[0]:checks=[np.array(r['check']) for r in rows]
 else:checks=[np.c_[r.get('max_N',[np.nan]*2),r.get('min_J',[np.nan]*2),r.get('min_d_mm',[np.nan]*2)] for r in rows] if 'max_N' in rows[0] and isinstance(rows[0]['max_N'],list) else []
 if checks:
  z=np.stack(checks);item.update(max_node_N=float(z[:,:,0].max()),min_J=float(z[:,:,1].min()),min_d_mm=float(z[:,:,2].min()))
 else:item.update(max_node_N=max(r['max_N'] for r in rows),min_J=min(r['min_J'] for r in rows),min_d_mm=min(r['min_d_mm'] for r in rows))
 if name.startswith('hold'):
  stable=[r for r in rows if r['frame']>=850];item['steady_hold_steps']=len(stable);item['steady_hold_wall']=stats([r['wall_ms'] for r in stable])
  slip=max(abs(r['relative_mm'][2]-stable[0]['relative_mm'][2]) for r in stable) if stable else None
  item.update(min_lift_during_hold_mm=min(r['payload_motion_mm'][2] for r in stable) if stable else None,max_hold_slip_mm=slip,max_clamp_N=d.get('max_actual_clamp_N'),native_table_during_hold_N=max((r['native_table_N'] for r in stable),default=None),
     action_pass=bool(d['complete'] and len(stable)>=2000 and slip<1 and all(r['native_table_N']==0 for r in stable) and min(r['payload_motion_mm'][2] for r in stable)>0))
 elif name.startswith('pull'):
  failed=d.get('action_failures',[]);contact=[r for r in rows if max(abs(np.array(r['wrench'])[:,2]))>.05]
  item.update(action_pass=bool(d['complete'] and not failed),dropped=bool(failed),first_drop_frame=failed[0]['frame'] if failed else None,
     max_downward_slip_mm=max(rows[850]['relative_mm'][2]-r['relative_mm'][2] for r in rows[850:]),max_clamp_N=d.get('max_actual_clamp_N'),alarm_frames=d.get('alarm_frames'),contact_active_wall=stats([r['wall_ms'] for r in contact]))
 elif name.startswith('walk'):
  item.update(action_pass=bool(d['complete'] and len(rows)>=1500),material=d['physics'],Hall_frames=len(d.get('delivered_frames',[])),Hall_expected_for_recorded_steps=(len(rows)+19)//20)
 else:
  item.update(action_pass=False if not d['complete'] else None,scope='occupancy/smoke; a completed simulation alone is not a full task pass')
  if name.startswith('cylinder'):
   item['final_payload_delta_mm']=rows[-1]['payload_motion_mm']
 cpu=[c for r in rows for c in r.get('independent_cpu',[])]
 if name.startswith(('sphere','cylinder')):
  cpu=[c for c in json.loads((E/'primitive_cpu.json').read_text()) if c['task']==name.split('_')[0]]
 if 'nominal_fallback' in str(p):
  cpu=json.loads((E/'nominal_fallback/cpu_correct_material.json').read_text())['rows']
  item['cpu_audit_note']='Offline correction uses nominal E/nu; supersedes mismatched in-run auditor. No mechanics rerun.'
 item['cpu_witnesses']=len(cpu);item['cpu_pass']=sum(c.get('online_pass',c.get('cpu_pass',False)) for c in cpu)
 item['cpu_max_published_force_diff_N']=max((c.get('published_force_diff_N',c.get('wrench_delta_N',0)) for c in cpu),default=None)
 item['physical_successful_prefix_valid']=bool(item['native_max_N']==0 and item['min_J']>0 and item['min_d_mm']>0 and item['max_node_N']<=(.003 if name.startswith('walk') else .001))
 runs.append(item)
videos=json.loads((V/'render_metrics.json').read_text());comparisons=json.loads((V/'comparison_metrics.json').read_text()) if (V/'comparison_metrics.json').exists() else []
metrics=dict(stage='Wave E',status='UNPASSED',WaveF='NOT_STARTED_USER_DEFERRED',hardware='single RTX 3060 12GB',dh_mm=.005,online_tol_N=dict(fr3=.001,g1=.003),
 runs=runs,videos=videos,comparisons=comparisons,notes=[
 'Offline rendering only; no OpenGL in simulation step timers.',
 'Wall and CUDA event span are both reported; an event span includes queue idle time and is not pure summed GPU busy time.',
 'Failed actions remain in complete physical trajectories; those timings are not successful-grasp speed claims.',
 'Sphere and both G1 walks stopped on solver failure; no state reset or fabricated continuation.',
 'Nominal fallback is separately labelled and does not replace the calibrated failure.',
 'CPU residual/material reassembly and GPU continuous CCD are separate certificates.',
 'Prior Wave D strict drift gate was not all green; it is not promoted to an E acceptance pass.',
 'Stage 1/2 simulation benchmarks were not rerun following the video request.'])
(E/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
(F/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
L=['# Wave E 真实闭环与离线视频交付','','**整体：UNPASSED。Wave F 按用户最新要求未启动。**','',
'150 g / 500 g 完成抓取抬升后的 2,000 步悬空稳持；外拉固定/自适应均掉落。球体与两种材料 G1 行走发生求解失败，保留全部成功前缀和错误。','','| 工况 | 完成步数 | Wall Avg / P50 / P99 ms | GPU Event跨度 Avg / P99 ms | 出图帧 | 动作结论 |','|---|---:|---|---|---:|---|']
for r in runs:
 w=r['wall'];g=r['gpu_event_span'];action='PASS' if r['action_pass'] is True else 'UNPASSED' if r['action_pass'] is False else '冒烟完成；动作未充分判定'
 L.append(f"| {r['name']} | {r['recorded_steps']} | {w['avg_ms']:.2f} / {w['p50_ms']:.2f} / {w['p99_ms']:.2f} | {g['avg_ms']:.2f} / {g['p99_ms']:.2f} | {r['graph_exit_frames']} | {action} |")
L+=['','## 稳持与外拉','',
'稳持总轨迹 2,850 步包含抓取/抬升；第 850–2849 步另算 2.0 秒悬空保持。两档保持期原生桌面支撑也为 0 N。']
for r in runs:
 if 'max_hold_slip_mm' in r:
  a=r['steady_hold_wall'];L.append(f"- {r['name']}：最大竖向相对滑移 {r['max_hold_slip_mm']:.6f} mm；保持期 Avg/P99 {a['avg_ms']:.2f}/{a['p99_ms']:.2f} ms；实际峰值夹力 {r['max_clamp_N']:.3f} N/指。")
for r in runs:
 if r.get('dropped'):
  L.append(f"- {r['name']}：第 {r['first_drop_frame']} 步掉落；最大相对下移 {r['max_downward_slip_mm']:.3f} mm，峰值实际夹力 {r['max_clamp_N']:.3f} N/指。")
L+=['','外拉掉落后仍继续物理积分，故全段均值包含失载空跑；不能用这些低耗时宣称防滑成功。触觉报警来自合力，真实物体滑移仅作评分。控制器没有及时形成所需夹力，当前仅能判本控制配置失败，不能据此声称 FEM 或硬件不可行。','','## 数值复核与证据边界','',
f"- 独立 CPU FP64 抽检通过 {sum(r['cpu_pass'] for r in runs)}/{sum(r['cpu_witnesses'] for r in runs)}。",
'- 成功记录步均满足各自在线残差、J>0、间隙>0，指尖/足底原生帮托 0 N。失败步不包含在成功步性能统计中，错误与请求/完成步数分列。',
'- 球体在施加横向脉冲后第 606 步失败（status 2）；未完成整项 1.0 s。',
'- 标定材料 G1 完成 954 步，名义材料补测完成 952 步，均 status 6，均未达到 1.5 s。两条各交付 48 个有效 224 芯片 Hall 帧，不伪报 75 帧。',
'- 名义材料在线审计原先误用了标定 E/nu；保留原记录，由 cpu_correct_material.json 的同材料离线重装配替代该审计结论，未重解力学。',
'- USB/线束是明确的占位接口与原生球铰胶囊链冒烟，不宣称真实 USB 工业插拔或整机长期任务通过。',
'- Wave D 的 0.2% 严格解漂移并未全部通过。其既有报告保留，不把在线残差通过等同于严格解漂移通过。','','## 视频','',
'全部为保存 qpos 的离线 1× 回放，1280×720 / 50 FPS / H.264 / yuv420p。左侧为 MuJoCo 刚体/装配场景，右侧为对应保存时刻的真实 FEM 合力和 Hall；没有重算 FEM 或改写失败轨迹。磁图明确为相对首个保存帧的 ΔB，G1 分轴采用帧内标注范围。',
'原始 *_video_traj.npz 保存 qpos、时间戳、双指/双脚力矩及 Hall。G1/球体失败片段明确标 PARTIAL RUN；外拉片段标 ACTION FAILED。视频帧率不表示求解器实时速度。','']
for v in videos:L.append(f"- [{Path(v.get('video','')).name}](../videos/{Path(v.get('video','')).name}) — {v.get('frames',0)} 帧；完整仿真={v.get('complete_simulation')}。")
for v in comparisons:L.append(f"- [{Path(v['video']).name}](../videos/{Path(v['video']).name}) — 同载荷固定/自适应并排对照。")
(E/'report.md').write_text('\n'.join(L)+'\n');(F/'FINAL_REPORT.md').write_text('\n'.join(L)+'\n')
(F/'PROGRESS.md').write_text('# 当前状态\n- 配置/结构已冻结，CTest 8/8。\n- 阶段2六项实测已保留，未全过门。\n- Wave E 主队列14项与名义材料补测均已尝试并落盘；整体UNPASSED。\n- 仅完成Wave E视频；Wave F依用户最新要求未启动。\n- 正在核验视频编码与同步Mac。\n')
print([(r['name'],r['cpu_pass'],r['cpu_witnesses']) for r in runs])
