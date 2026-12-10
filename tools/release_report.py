import json,os,hashlib,datetime,subprocess,shutil,re
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];d=root/'deliverables/phase1a_20261208'
rd=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out={'scope':'FR3 legacy 20×20 mm, 3.4 mm, 1 Hall, frictionless displacement control','p0':'probe_p0.json','units':{},'beta_vs_alpha':{},'physics':{},'integrity':{}}
lines=['# FR3 Phase 1a 正式验收','','## 端到端实测','','单张 RTX 3060，每步读磁。常规值为三次独立运行各自 10 帧统计的中位数，冲击从独立 350 µm 状态再压入 220 µm。时间单位 ms。','','|单位 / 压头|Python 常规 Wall Avg / P99|C++ 常规 Wall Avg / P99|C++ 常规 GPU Avg / P99|Python / C++ 单段冲击 Wall|','|---|---:|---:|---:|---:|']
detail=[];passes=[];py_drift={}
for sys,path in [('SI','alpha_release'),('U1','beta_release')]:
 p=d/path;out['units'][sys]=rd(p/'assessment.json')
 for h in ['B3','G5']:
  a=out['units'][sys][h];g=a['timing']['regular'];im=a['timing']['impact_1']
  def fw(v,key):return ' / '.join(f"{v[key][i]:.3f}" for i in ('avg','p99'))
  lines.append(f"|{sys} / {h}|{fw(g['py_median'],'wall_ms')}|{fw(g['cpp_median'],'wall_ms')}|{fw(g['cpp_median'],'gpu_ms')}|{im['py_median']['wall_ms']['avg']:.3f} / {im['cpp_median']['wall_ms']['avg']:.3f}|")
  passes.extend(a['checks'].values())
  py=[r for r in rd(p/f'py_{h}_2.json')['rows'] if not r['profile']]
  cpp=rd(p/f'cpp_{h}_2.json')['rows']
  py4=[r['wall_ms'] for r in rd(p/f'py_{h}_4.json')['rows'] if r['scenario']=='regular' and not r['profile']]
  py_drift[f'{sys}_{h}']=dict(python4_avg_ms=np.mean(py4),python123_median_ms=g['py_median']['wall_ms']['avg'])
  for b,c in zip(py,cpp):
   bp=b['substeps'][-1];cc=c['substeps'][-1];fmtvec=lambda v:' / '.join('%.8g'%x for x in v)
   detail.append(f"|{sys} {h}|{c['scenario']} {c['frame']}|{b['newton']}/{c['newton']}|{sum(s['krylov_iters'] for s in b['substeps'])}/{c['krylov_iters']}|{bp['force'][2]:.8f}/{cc['force'][2]:.8f}|{fmtvec(bp['hall'])}|{fmtvec(cc['hall'])}|{b['wall_ms']:.2f}/{c['wall_ms']:.2f}|")
  if sys=='U1':
   diffs=[]
   for ix in (1,2,3):
    arows=rd(d/'alpha_release'/f'cpp_{h}_{ix}.json')['rows'];brows=rd(p/f'cpp_{h}_{ix}.json')['rows']
    for x,y in zip(arows,brows):
     xf=x['substeps'][-1];yf=y['substeps'][-1]
     diffs.append(dict(run=ix,scenario=x['scenario'],frame=x['frame'],n_alpha=x['newton'],n_beta=y['newton'],eFz_rel=abs(yf['force'][2]/xf['force'][2]-1),eHall_rel=np.linalg.norm(np.subtract(yf['hall'],xf['hall']))/np.linalg.norm(xf['hall'])))
   reg=[i for i in diffs if i['scenario']=='regular'];im=[i for i in diffs if i['scenario']=='impact_1']
   checks=dict(iteration=all(sum(abs(i['n_alpha']-i['n_beta'])<=1 for i in reg if i['run']==run)>=8 and abs(sum(i['n_beta'] for i in reg if i['run']==run)/sum(i['n_alpha'] for i in reg if i['run']==run)-1)<=.05 for run in [1,2,3]) and all(abs(i['n_alpha']-i['n_beta'])<=1 for i in im),numerical=all(max(i['eFz_rel'],i['eHall_rel'])<=1e-4 for i in reg+im))
   passes.extend(checks.values());out['beta_vs_alpha'][h]=dict(checks=checks,rows=diffs)
out['python_drift']=py_drift
audit={}
for k in ['alpha_release','beta_release']:
 a=rd(d/k/'cpp_B3_1.json');audit[k]={key:a[key] for key in ('nodes','conditions','host')}
 audit[k]['CUPTI']=rd(root/'build/sync_count.json' if k=='alpha_release' else d/'sync_u1.json')
 passes.append(a['host']==0 and a['conditions']==4)
(d/'graph_audit.json').write_text(json.dumps(audit,indent=2));out['graph']=audit
for h in ('b3','g5'):out['physics'][h]=rd(root/'build'/f'physics_{h}.json');passes.append(out['physics'][h]['passed'])
for label in ['before','after']:out['integrity'][label]=sha(d/f'history.{label}.sha256')
passes.append(out['integrity']['before']==out['integrity']['after'])
passes.append('100% tests passed' in (d/'ctest_release.log').read_text())
for term in ['idempotent OK','snapshot OK','isolation OK','graph OK']:passes.append(term in (d/'ctest_u1_release.log').read_text())
out['passed']=all(passes);out['scope_notes']=['Frictionless legacy, one Hall.','Smallest spheres here are both R=5 mm.','Uniform footprint mask and topology generated offline in SI; native step uses C++ and CUDA only.','No physical calibration.']
lines.insert(2,'**结论：'+('SI 和 U1 均通过 Phase 1a 门禁。' if out['passed'] else '尚有门禁未通过。')+'**')
lines+=['','## 等价性与审计','','|单位 / 压头|最大 Fz 相对差|最大 Hall 向量相对差|三项真值误差最大变化（百分点）|CPU 最大节点残差 N|CPU 最小 J|','|---|---:|---:|---:|---:|---:|']
for sys,byh in out['units'].items():
 for h,a in byh.items():
  v=[i for i in a['rows'] if i['scenario'] in ('regular','impact_1')];cpu=a['CPU']
  lines.append(f"|{sys} / {h}|{max(i['fz_rel'] for i in v):.3g}|{max(i['hall_rel'] for i in v):.3g}|{max(max(i['error_pp']) for i in v):.5f}|{max(i['max_node_N'] for i in cpu):.6g}|{min(i['min_J'] for i in cpu):.6f}|")
lines+=['','B3 / G5 预载球心分别为 (0, 0, 4.4) / (3, 0, 4.4) mm，球半径均 5 mm，初始压深 1 mm，第一步再压 70 µm。常规与单段冲击分别核验，二段和四段冲击附在逐帧表。历史 CPU 重装配按每种单位、每个压头逐一读取 17 份导出位移。','',
'全部 Session 各自持有显存、流和条件图。CUPTI 同时订阅 Runtime 与 Driver，step / evaluate 各观测到同一次等待，两层分别计 1；commit 两层均为 0。递归遍历图节点及全部 4 个条件体，HOST 为 0。契约与单核快速测试见 ctest_release.log。','',
'初版并行装配使快照重放出现差异。现按静态邻接表固定切线、残差和接触预测的累加次序。U1 初次通过力磁与速度门时，快照恢复的力仍相差 1.165e−8；修复后将已提交状态以 SI 保存，避免快照额外经历一次 mm↔m 舍入。完整诊断回放见 profile_* 的逐轮数据。','',
'冻结历史模块 resident_krylov.py 实际由 env.sh 的 g1-pure-solver-20261207 提供。核对了载入路径和文件 SHA。独立工具链采用 NVIDIA CUDA 12.9.1 的 nvcc、CCCL 与 cudart，由仓库独立目录加载。','',
'## P0 单指预算','','详见 probe_p0.md、probe_p0.png 和每步读磁的 probe_p0.json。','',
'## 同次运行逐帧对拍','','以下取正式第 2 次运行，完整三次数据、末次 Python 漂移核查及 GPU 频率、温度、功耗在 alpha_release 与 beta_release。','','|单位 / 压头|工况 / 帧|牛顿 Py/C++|Krylov Py/C++|Fz Py/C++（N）|Python Hall XYZ（T）|C++ Hall XYZ（T）|Wall Py/C++（ms）|','|---|---|---:|---:|---:|---|---|---:|']+detail
lines+=['','本次验收对象为 FR3 历史单指均匀磁化、单芯片和无摩擦球压工况。G1 的 30 FPS、v11 双指的 40 FPS、摩擦、Halbach、新 IPC 以及 27 点积分的收益均留在后续独立门禁。']
(d/'metrics.json').write_text(json.dumps(out,indent=1,allow_nan=False));(d/'report.md').write_text('\n'.join(lines)+'\n')
assert out['passed'],'Release blocked'

