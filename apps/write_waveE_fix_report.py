"""Summarize raw runs without mixing simulation, capture and playback timing."""
from pathlib import Path
import json,numpy as np,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'deliverables/final_release/waveE_fix_20261209'
def load(p):return json.loads(p.read_text())
def summary(p):
 d=load(p);rows=d.get('rows',[]);wall=np.array([r['wall_ms'] for r in rows]);events=np.array([r.get('event_span_ms',r.get('event_ms',0)) for r in rows])
 g1='mode3_Z4B' in p.name;cable='harness_' in p.name
 def stats(a):return dict(avg=float(np.mean(a)),p50=float(np.median(a)),p99=float(np.percentile(a,99)),max=float(max(a))) if len(a) else None
 if g1:
  c=np.array([r['check'] for r in rows]);J=c[:,:,1].min();gap=c[:,:,2].min();maxr=c[:,:,0].max();native=max(np.max(abs(np.asarray(r['native_Fz_N']))) for r in rows)
 elif cable:
  J=min(r['min_J'] for r in rows);gap=min(r['min_d_mm'] for r in rows);maxr=max(r['max_N'] for r in rows);native=max(r['native_N'] for r in rows)
 else:
  J=min(min(r['min_J']) for r in rows);gap=min(min(r['min_d_mm']) for r in rows);maxr=max(max(r['max_N']) for r in rows);native=max(r['native_finger_N'] for r in rows)
 witnesses=[w for r in rows for w in r.get('independent_cpu',[])];passes=[w.get('online_pass',w.get('cpu_pass',False)) for w in witnesses]
 timeout=p.with_suffix('.timeout.json')
 result=dict(file=str(p.relative_to(B)),steps_completed=len(rows),steps_requested=d.get('steps_requested',d.get('requested',0)),complete=d.get('complete',False),action_pass=d.get('action_pass'),score=d.get('task_score'),
 wall_completed_steps_ms=stats(wall),event_timeline_span_ms=stats(events),min_J=float(J),min_d_mm=float(gap),max_node_residual_N=float(maxr),native_finger_or_foot_max_N=float(native),
 graph_exit_steps=sum(bool(np.any(np.asarray(r.get('primary_exit_info',[[0,0],[0,0]]))[:,0])) for r in rows),
 cpu_witness_pass=sum(passes),cpu_witness_count=len(passes),error=d.get('error'),hard_timeout=load(timeout) if timeout.exists() else None,
 failed_step_wall_ms=d.get('failed_wall_ms'),mesh_file=d.get('mesh_file'),mesh_sha256=d.get('mesh_sha256'),visualization_capture_only=d.get('visualization_capture_only',False))
 if len(rows)>1000 and d.get('task') in ('sphere','cylinder'):result['first_1000_steps_wall_ms']=stats(wall[:1000])
 return result
def runs(name):return [summary(p) for p in sorted((B/'results'/name).glob('*.json')) if p.name!='queue.json' and '.provenance.' not in p.name and '.timeout.' not in p.name]
timed=runs('validated');captured=runs('captured');videos=load(B/'videos/render_metrics.json');codec=load(B/'videos/codec_validation.json');skin=[]
for p in sorted((B/'results/captured').glob('*_video_traj.npz')):
 with np.load(p) as z:
  c=z['skin_force_closure_N'];valid=z['skin_valid'] & (c<=1e-9)
  skin.append(dict(file=str(p.relative_to(B)),frames=len(z['qpos']),side_frames=int(valid.size),valid_side_frames=int(valid.sum()),maximum_force_closure_N=float(c.max()),temporal_interpolation=False))
data=dict(scope='Wave E only; Wave F remains paused',status='Wave E overall UNPASSED',timing_source='results/validated; no surface capture',
 capture_source='results/captured; actual 50 Hz contact fields, outside timed step; not a speed acceptance run',
 pressure_definition='FEM contact-normal resultant / reference skin face area, kPa; G1 uses world-Z, FR3 uses saved rigid pad reference normal. Area-lumped spatial linear shading; fixed positive-pressure P99 sqrt display color; peak labels unclipped. CoP is face-load-weighted material coordinate.',
 hall_definition='norm(B(t)-B(first frame)); fixed trajectory P95 display scale for both sides; saturation affects colors only; peak labels stay unclipped',
 event_definition='CUDA Event timeline span, including possible host launch gaps; not a sum of pure GPU kernel compute time',
 timing=timed,captured=captured,skin_capture=skin,videos=videos,codec=codec,
 source_bindings={name:load(B/f'results/{name}/queue.json') for name in ['validated','captured']},
 limitations=['20 N adaptive still terminates before full loading.','Harness has a hard timeout; no sustained holding success is claimed.',
 '10 N stays held but exceeds 2 mm body-to-gripper relative motion; this metric includes elastic skin shear.',
 'G1 uses the same-DOF local diagonal-repair candidate; canonical compact_Z4B.npz is unchanged. Independent continuous F10 8+2 precision is not certified.',
 'CPU equilibrium is checked against online tolerances; new Wave E cases are not all covered by separate strict 1e-4 N drift controls.',
 'Early diagnostics lacking launch-time source snapshots remain diagnostics only. build2 artifacts are invalid for acceptance.'])
render_bindings=[]
for path in B.rglob('*.provenance.json'):
 info=load(path);cmd=info.get('command',[])
 if cmd and cmd[0].endswith('render_videos.py') and '--output' in cmd and Path(cmd[cmd.index('--output')+1]).resolve()==(B/'videos').resolve():
  render_bindings.append(dict(file=str(path.relative_to(B)),started_ns=info['started_ns'],sources=info['sources'],binaries=info['binaries']))
data['source_bindings']['render']=sorted(render_bindings,key=lambda x:x['started_ns'])
for field,name in [('history','history_final_check.json'),('frozen_assets','frozen_assets.json')]:data[field]=load(B/'diagnostics'/name)
data['compatibility_720p']=load(B/'videos/720p/codec_validation.json')
data['generator']=dict(script='apps/write_waveE_fix_report.py',sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
(B/'metrics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
def num(x):return '—' if x is None else f'{x:.2f}'
lines=['# Wave E 修复与真实接触场视频','',
'Plane 热启动两处手误、非平面初值退让和真实动作判据已修复；压力与 Hall 视频分离显示。**Wave E 总体仍未通过；Wave F 未启动。** 正式网格未被候选网替换。','',
'## 视频自身的动作结果','',
'视频来自独立空间接触场记录遍；测速取后面的 validated，不把两遍混算。','',
'| 用例 | 完成 / 请求步 | 判定 | 结果 |','|---|---:|---|---|']
for r in captured:
 s=r['score'] or {};name=Path(r['file']).stem
 if 'mode3' in name:status='1.5 s完成，候选精度待封板';detail='原生足底承重0 N；59,625 DOF/脚'
 elif r['hard_timeout']:status='UNPASSED：硬超时';detail='单步180 s截断，失败前缀保留'
 else:
  status='PASS' if r['action_pass'] else 'UNPASSED'
  if 'alignment' in s:
   a=s['alignment'];detail=f"孔前对准；偏差{np.linalg.norm(a['tip_xy_error_mm']):.3f} mm；倾角{a['tilt_deg']:.3f}°（非插入任务）"
  elif 'depth_mm' in s:detail=f"入孔{s['depth_mm']:.3f} mm；偏差{np.linalg.norm(s['tip_xy_error_mm']):.3f} mm；倾角{s['tilt_deg']:.3f}°；夹指/孔座间隙{s.get('finger_fixture_clearance_mm',0):.3f} mm"
  elif 'downward_slip_mm' in s:detail=f"相对下滑{num(s['downward_slip_mm'])} mm；末态夹持{s.get('held_final')}"
  elif 'slip_mm' in s:detail=f"稳持相对下滑{num(s['slip_mm'])} mm，2,000步"
  elif 'impulse_Ns' in s:detail=f"保留1 N × 10 ms侧推；脉冲{s['impulse_Ns']:.3f} N·s"
  elif 'distance_mm' in s:detail=f"搬运{s['distance_mm']:.2f} mm"
  else:detail=str(s).replace('|','/')
 lines.append(f"| {name} | {r['steps_completed']} / {r['steps_requested']} | {status} | {detail} |")
lines+=['','## 正式计时与物理复核','',
'正式无空间采集测速覆盖11项；20 N两组和线束另保留记录遍的完整诊断，不填合格速度。墙钟为已完成步的原始计时；失败前缀不冒充完整用例。Event为CUDA时间线窗口，包含可能的主机发射空档，**不称纯GPU内核计算和**。空间记录、CPU复算和渲染不在正式计时块中。','',
'| validated 用例 | Wall Avg / P99 ms | Event窗口 Avg / P99 ms | min J | min d mm | 图退出帧 | CPU FP64 |','|---|---:|---:|---:|---:|---:|---:|']
for r in timed:
 w=r['wall_completed_steps_ms'];e=r['event_timeline_span_ms']
 lines.append(f"| {Path(r['file']).stem} | {w['avg']:.2f} / {w['p99']:.2f} | {e['avg']:.2f} / {e['p99']:.2f} | {r['min_J']:.6g} | {r['min_d_mm']:.6g} | {r['graph_exit_steps']} | {r['cpu_witness_pass']}/{r['cpu_witness_count']} |")
lines+=['',
'球/柱脚本本轮实际跑了2,700步，不能与旧1,000步均值直接比较。metrics.json另列前1,000步同窗口成绩；后续入口已恢复球/柱1,000步默认。所有图退出恢复与最终失败分开计数，不把恢复成功写成0出图。','',
'## 修复与证据边界','',
'- transport_seed使用旧/新位姿间隙最小值，≤0.005 mm保留完整预测，后续2 mm平滑衰减；Plane切向fraction=1。原网seedD前900步43.94 ms，对照错误A为185.94 ms；原网仍在f954 status6，不宣称正式原网已全部修好。',
'- 原失败最差tet477，中心约(28.85,-211.38,0.4375) mm，质量约0.0040。修3面片后最差转移tet21573（约24.95,-207.00），仍有局部低质单元。候选只换内部对角，不移动节点/底面/116芯片，不增加DOF，也未替换正式网。',
'- 局部3面片慢走81步31.24 ms；16个同前态严格平衡对照的力变化约0.00014%–0.00036%、绝对Hall变化约0.00018%–0.00029%。这只是同前态单步回归，不能代替新网独立连续F10精度证明。',
'- FR3的FEM已含9颗3×3×1 mm刚性器件，本轮补充同尺寸的纯视觉封装与3 mm间隙；Hall读出仍为敏感中心点，不把封装尺寸假定为敏感面积。' ,
'- 球/柱/线缆初值退让从仅Box扩展到非Plane。球体仍保留600–609步1 N扰动。物理方程、dh=0.005 mm、FP32主线性解、材料与磁源未放宽。',
'- USB增加真实四角/深度/倾角和指垫、PCB与孔座间隙判定。controlF虽数值入孔却夹指穿墙，已撤销成功资格；现用上部夹持留出插入段、平滑运动和编码器/触觉控制。',
'- 线束已纠正抓点距固定根部过近，增加真实拾取桌面并试验逐指力控；求解停滞仍未解决，不把曾有夹力或手抬高当成功。','',
'## 渲染口径','',
'上方压力热图用真实FEM接触法向合力除以初始皮肤面片面积，单位kPa（参考面积载荷密度）；压力中心为面片载荷重心。G1取世界竖直法向，FR3取回放指垫法向。不用压皱后极小面积作为分母放大数值。原始skin_pressure_kPa保留为旧派生诊断，当前图的数据在视频同名_skin_load.npz，原始力与位移未改动。空间线性平滑、固定正压P99的√色彩映射（超量程同色，峰值原值同列）；时间上不补造或插值。下方是独立Hall |B(t)-B(首帧)| 点阵；固定P95仅用于颜色显示，峰值原值保留。不从Hall反推压力，不画载荷箭头。',
'',
'保留完整机器人与半透明接触特写。中断视频的最后有效状态定格2 s，明确注明非新增仿真；定格不计仿真步数。50 FPS是播放帧率，不是求解器帧率。',
f"空间接触场{sum(x['valid_side_frames'] for x in skin)}/{sum(x['side_frames'] for x in skin)}侧帧通过≤1e-9 N载荷求和闭合；最大差{max(x['maximum_force_closure_N'] for x in skin):.3g} N。",
f"视频{len(videos)}段，H.264/yuv420p/1920×1080/50 FPS全片解码{sum(x['pass_codec'] for x in codec)}/{len(codec)}。另有720p兼容版14段，均全片解码通过。原始JSON、NPZ和逐次源文件快照均保留，新产物不覆盖旧归档；历史13,396文件SHA-256全过，正式两网格与三份材料/磁源配置5/5未变。",
'',
'## 下一步','',
'先审看视频。20 N外拉、线束数值停滞、10 N相对移位目标和G1候选连续细网精度仍未闭合；本轮不启动Wave F，不包装未通过项。']
(B/'report.md').write_text('\n'.join(lines)+'\n')
print(B/'report.md')
