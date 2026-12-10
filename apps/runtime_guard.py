"""Hard wall deadline, including native code that cannot process Python signals."""
import os,signal,threading,time,json
from pathlib import Path
class StepWatchdog:
 def __init__(self,path,seconds=180):
  self.path=Path(path);self.seconds=seconds;self.deadline=None
  threading.Thread(target=self.watch,daemon=True).start()
 def arm(self):self.deadline=time.monotonic()+self.seconds
 def disarm(self):self.deadline=None
 def watch(self):
  while True:
   time.sleep(.25)
   deadline=self.deadline
   if deadline is not None and time.monotonic()>deadline:
    self.path.write_text(json.dumps(dict(single_step_hard_timeout_s=self.seconds,action="SIGKILL native process; partial data preserved")))
    os.kill(os.getpid(),signal.SIGKILL)
