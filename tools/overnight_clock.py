"""One-night wall-clock flags and the explicitly requested 06:00 clean CPU prebuild."""
import datetime,time,subprocess,os,json,shutil
from pathlib import Path
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parents[1];out=R/'runs/overnight_clock';out.mkdir(exist_ok=True,parents=True)
done=set()
while True:
 now=datetime.datetime.now(ZoneInfo('Asia/Shanghai'));hm=now.strftime('%H:%M')
 for point in ('03:55','05:05','06:00','06:35','07:30','07:55'):
  if hm>=point and point not in done:
   done.add(point);(out/(point.replace(':','')+'.json')).write_text(json.dumps(dict(at=str(now),event=point)))
   if point=='06:00':
    script=R/'tools/prebuild_0600.sh'
    with (out/'0600_prebuild.log').open('w') as f:subprocess.Popen(['bash',str(script)],cwd=R,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 if hm>='07:56':break
 time.sleep(15)

