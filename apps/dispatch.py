"""Single public launcher. JSON owns all numerical backend switches."""
import json,os,sys,subprocess,fcntl,time,hashlib
from pathlib import Path
from gpu_selection import pinned_uuid
LOCK = "/tmp/tactile_waveD_" + (pinned_uuid() or "3060") + ".lock"
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/default_runtime.json').read_text())
FINAL=ROOT/'deliverables/final_release'
def environment(family,out,bench=False):
 e={k:v for k,v in os.environ.items() if not k.startswith(('TACTILE_','FR3_')) and k not in ('DH','TOL','SAFE_SEED','CCD','FAST_FP32','WEIGHTED','HALL_STRIDE','LEAN_OUTPUT','TRACE_WORK','PAIR_STRICT','SURFACE_WITNESS','ENDGAME_RESEARCH_MESH','RUN_SUFFIX','CASE','LENGTH','PCG_DIAG')}
 c=CFG[family];e.update(c['backend_environment'])
 e.update(TACTILE_LIBRARY_DIR=str(ROOT/'build'),TACTILE_OUTPUT=str(out),DUAL_PAD='1',CHAIN_CERT='1',SUPERPANELS='1',DET_LU='1',LEAN_OUTPUT='1',TRACE_WORK='0',TACTILE_GRAPH_PHASES='0')
 if family=='fr3':e.update(FR3_TOL=str(c['max_N']),FR3_SEED=str(c['seed']),FR3_CACHE_LU=str(c['cached_lu']))
 else:e.update(DH=str(c['dh_mm']),TOL=str(c['max_N']),SAFE_SEED=str(c['seed']),CCD=str(c['ccd']),FAST_FP32=str(c['fp32']),WEIGHTED=str(c['merit']),HALL_STRIDE=str(c['hall_stride']))
 if bench:e.update(PAIR_STRICT='1',SURFACE_WITNESS='1',FR3_CAPTURE_PREFIX='1')
 return e
def run(args,family,out,seconds=1800,extra=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 env=environment(family,out,extra and extra.pop('_bench',False))
 if extra:env.update(extra)
 name=Path(args[0]).stem+'_'+str(time.time_ns())
 log=out/(name+'.log')
 with open(LOCK,'a') as lock,log.open('w') as f:
  fcntl.flock(lock,fcntl.LOCK_EX)
  sources=[ROOT/str(args[0]),ROOT/'apps/task_scoring.py',ROOT/'apps/recording.py',ROOT/'apps/runtime_guard.py',
           ROOT/'apps/verification/surface_witness.py',ROOT/'apps/verification/slip_audit.py',ROOT/'apps/verification/fr3_cpu.py',ROOT/'apps/verification/independent.py',
           ROOT/'adapters/python/unified.py',ROOT/'configs/default_runtime.json',ROOT/'configs/calibrated_shared_material.json',
           ROOT/'configs/fr3_v11_sensor_cal.json',ROOT/'configs/g1_insole_sensor_cal.json',
           ROOT/'profiles/fr3/h1.4_z4f1.npz',ROOT/'profiles/g1/compact_Z4B.npz']
  if family=='fr3':
   sources.extend([ROOT/'scenes/fr3/fr3_v12a_dynamic.xml',ROOT/'adapters/python/fr3_mount.py',ROOT/'scenes/fr3/inertial_check.json'])
  if '--mesh-override' in args:sources.append(ROOT/str(args[args.index('--mesh-override')+1]))
  provenance={'command':list(map(str,args)),'started_ns':time.time_ns(),'sources':{},'binaries':{}}
  snapshot=out/'source_snapshots';snapshot.mkdir(exist_ok=True)
  for path in sources:
   if not path.is_file():continue
   blob=path.read_bytes();digest=hashlib.sha256(blob).hexdigest();copy=snapshot/(path.name+'.'+digest)
   if not copy.exists():copy.write_bytes(blob)
   provenance['sources'][str(path)]=dict(sha256=digest,snapshot=str(copy))
  for path in [ROOT/'build/libtactile_sim.so',ROOT/'build/libtactile_mujoco.so']:
   provenance['binaries'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
  prov=out/(name+'.provenance.json');prov.write_text(json.dumps(provenance,indent=2))
  completed=subprocess.run(['timeout','-k','4',str(seconds),sys.executable,'-u',*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
 return dict(command=list(map(str,args)),returncode=completed.returncode,log=str(log),provenance=str(prov))
def bench():
 out=FINAL/'waveD_verified';out.mkdir(parents=True,exist_ok=True)
 jobs=[('hold','fr3',['apps/bench/fr3_box.py','hold','--steps','40']),
 ('grip_150g','fr3',['apps/bench/fr3_grip.py','150','0','fitted','100']),
 ('eccentric','fr3',['apps/bench/fr3_box.py','eccentric','--steps','40']),
 ('chain_24','fr3',['apps/bench/fr3_chain.py','24','--steps','350','--tag','final']),
 ('slow_0900','g1',['apps/bench/g1.py']),('braking_0600','g1',['apps/bench/g1.py'])]
 selected=sys.argv[sys.argv.index('--only')+1:] if '--only' in sys.argv else None
 records=json.loads((out/'queue.json').read_text()) if selected and (out/'queue.json').exists() else []
 for name,fam,args in jobs:
  if selected and name not in selected:continue
  row=run(args,fam,out/name,extra={'_bench':True,**({'CASE':'slow' if name.startswith('slow') else 'braking'} if fam=='g1' else {})})
  row['name']=name;records.append(row)
  (out/'queue.json').write_text(json.dumps(records,indent=2))
  print(name,row['returncode'],flush=True)
 run(['apps/verification/sass.py'],'fr3',out,300)
 subprocess.run([sys.executable,'apps/release_report.py','waveD_verified'],cwd=ROOT)
 return 0 if all(r['returncode']==0 for r in records) else 2
def main():
 if len(sys.argv)<2:raise SystemExit('Usage: apps/tactile {test|bench|fr3|g1|waveE|waveF}')
 cmd,*args=sys.argv[1:]
 if cmd=='test':
  with open(LOCK,'a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   return subprocess.call(['ctest','--test-dir','build','--output-on-failure',*args],cwd=ROOT)
 if cmd=='bench':
  if '--sass-only' in args:return run(['apps/verification/sass.py'],'fr3',FINAL,300)['returncode']
  if '--watchdog' in args:
   out=FINAL/'watchdog_compatibility'
   result=run(['apps/bench/g1.py'],'g1',out,180,extra={'CASE':'slow','TACTILE_GLL5':'1','TACTILE_BOUNDARY_WATCHDOG':'1'})
   return result['returncode']
  return bench()
 if cmd in ('fr3','g1'):
  output=Path(args[args.index('--output')+1]) if '--output' in args else FINAL/'manual'
  return run(['apps/fr3_grasp.py' if cmd=='fr3' else 'apps/g1_walk.py',*args],cmd,output,3600)['returncode']
 if cmd=='render':
  output=Path(args[args.index('--output')+1]) if '--output' in args else FINAL/'videos'
  return run(['apps/render_videos.py',*args],'fr3',output,1800,extra={'MUJOCO_GL':'egl'})['returncode']
 if cmd in ('waveE','waveF'):
  return subprocess.call([sys.executable,'apps/campaign.py',cmd,*args],cwd=ROOT)
 raise SystemExit('Unknown command '+cmd)
if __name__=='__main__':sys.exit(main())
