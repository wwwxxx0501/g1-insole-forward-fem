"""Wall-clock child-process budget; saves cutoff diagnostics and kills its group."""
import argparse,subprocess,datetime,time,os,signal,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--until',required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--record',type=Path,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
from zoneinfo import ZoneInfo
now=datetime.datetime.now(ZoneInfo('Asia/Shanghai'));h,m=map(int,a.until.split(':'));deadline=now.replace(hour=h,minute=m,second=0,microsecond=0)
limit=min(a.seconds,(deadline-now).total_seconds())
a.record.parent.mkdir(parents=True,exist_ok=True)
if limit<=0:a.record.write_text(json.dumps(dict(skipped=True,reason='wall-clock phase deadline reached')));sys.exit(124)
cmd=a.command[1:] if a.command[:1]==['--'] else a.command
start=time.monotonic();proc=subprocess.Popen(cmd,start_new_session=True);cut=False
try:rc=proc.wait(timeout=limit)
except subprocess.TimeoutExpired:
 cut=True;os.killpg(proc.pid,signal.SIGTERM)
 try:proc.wait(timeout=3)
 except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
 rc=124
a.record.write_text(json.dumps(dict(command=cmd,cutoff=cut,returncode=rc,limit_s=limit,wall_ms=1000*(time.monotonic()-start),deadline=str(deadline)),indent=2))
sys.exit(rc)

