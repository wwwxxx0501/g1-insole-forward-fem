"""Sequential true-scene campaigns. Failures and partial trajectories remain first-class records."""
import json,sys,subprocess,time
from pathlib import Path
from dispatch import ROOT,FINAL,run
import argparse
ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--output',type=Path);ap.add_argument('--only',default='');ap.add_argument('--g1-mesh',type=Path);ap.add_argument('--capture-skin',action='store_true');options=ap.parse_args()
stage=options.stage;out=options.output or FINAL/stage;out.mkdir(parents=True,exist_ok=True)
if stage=='waveE':
 jobs=[('hold150','fr3',['apps/fr3_grasp.py','hold150','2850','--output',out]),
       ('hold500','fr3',['apps/fr3_grasp.py','hold500','2850','--output',out])]
 for force in (5,10,20):
  for mode in ('fixed','adaptive'):
   jobs.append((f'pull_{force}_{mode}','fr3',['apps/fr3_grasp.py','pull_'+mode,'2700','--pull-N',str(force),'--tag',f'{force}N','--output',out]))
 for task in ('usb_align','usb_insert'):
  jobs.append((task,'fr3',['apps/fr3_grasp.py',task,'2700','--output',out]))
 jobs.append(('harness','fr3',['apps/fr3_cable.py','24','--steps','1200','--force','1.5','--tag','harness','--scenario','harness']))
 for task in ('sphere','cylinder'):jobs.append((task,'fr3',['apps/fr3_grasp.py',task,'1000','--output',out]))
 jobs.append(('G1_mode3_walk','g1',['apps/g1_walk.py','walk','1500','--output',out]+(['--mesh-override',options.g1_mesh] if options.g1_mesh else [])))
else:
 jobs=[('G-T1','fr3',['apps/fr3_grasp.py','hold150','5000','--tag','G-T1','--output',out]),
 ('G-T2','fr3',['apps/fr3_cable.py','24','--steps','5000','--scenario','lift','--tag','G-T2']),
 ('G-T3','fr3',['apps/fr3_cable.py','24','--steps','5000','--scenario','slide','--tag','G-T3']),
 ('G-T4','fr3',['apps/fr3_grasp.py','insert','5000','--tag','G-T4','--output',out]),
 ('G-T5','fr3',['apps/fr3_grasp.py','switch','5000','--tag','G-T5','--output',out])]
 for label,task in [('W-T1','stand'),('W-T2','walk'),('W-T3','speed'),('W-T4','brake'),('W-T5','turn')]:
  jobs.append((label,'g1',['apps/g1_walk.py',task,'5000','--output',out]))
 jobs.append(('W-T4_350N','g1',['apps/g1_walk.py','brake','5000','--force-limit','350','--output',out/'350N']))
records=[]
queue=out/'queue.json'
if queue.exists():records=json.loads(queue.read_text())
for name,fam,args in jobs:
 if options.only and name not in options.only.split(','):continue
 if any(r['name']==name for r in records):continue
 print(stage,name,'START',flush=True)
 begin=time.time()
 row=run(args,fam,out,1800,extra={'TACTILE_CAPTURE_SKIN':'1'} if options.capture_skin else None)
 row.update(name=name,task_wall_s=time.time()-begin)
 records.append(row);queue.write_text(json.dumps(records,indent=2))
 ((out if options.output is not None else FINAL)/'PROGRESS.md').write_text(f'# 最终收口进度\n阶段1整理+CTest 8/8 已完成。阶段2六项复测已落盘，速度/漂移未全通过。\n{stage}: {len(records)}/{len(jobs)} 项尝试完成。最新 {name}: exit={row["returncode"]}。失败保留，不代表通过。\n')
 print(stage,name,'END',row['returncode'],flush=True)
if options.output is None:subprocess.run([sys.executable,'apps/release_report.py',stage],cwd=ROOT)
if options.output is None:
 subprocess.run(['git','add','apps','adapters','configs'],cwd=ROOT)
 subprocess.run(['git','commit','-m',f'{stage}: record real-scene campaign without hiding unmet gates'],cwd=ROOT)
