"""Bounded ONNX walking demonstration; candidate identity is never hidden."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'apps'))
from dispatch import run
def main():
 rows=[]
 for name,override,steps in [('default',None,1500),('diagfix_candidate','profiles/g1/candidates/compact_Z4B_diagfix.npz',5000)]:
  folder=ROOT/'runs/S5'/name
  args=['apps/g1_walk.py','walk',str(steps),'--mode','3','--material','calibrated','--output',str(folder)]
  if override:args+=['--mesh-override',override]
  result=run(args,'g1',folder,seconds=1500,extra={'TACTILE_CAPTURE_SKIN':'1'})
  output=folder/f'walk_mode3_Z4B_calibrated_{steps}.json'
  rec=json.loads(output.read_text()) if output.exists() else {}
  rows.append(dict(mesh_identity=name,candidate=bool(override),requested_s=steps*.001,run=result,
   complete=rec.get('complete',False),valid_steps=len(rec.get('rows',[])),error=rec.get('error'),record=str(output)))
  (ROOT/'runs/S5/queue.json').write_text(json.dumps(rows,indent=2))
  print(rows[-1],flush=True)
  # The default is only a reproduction check for the known interruption.
  # The candidate is explicitly allowed for the 1.5–5 s demonstration.
 return 0 if any(r['complete'] and r['valid_steps']>=1500 for r in rows) else 2
if __name__=='__main__':sys.exit(main())

