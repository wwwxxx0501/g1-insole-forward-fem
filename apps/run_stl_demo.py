"""Bounded S4 free cylinder lift with explicit capture outside the timer."""
import sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'apps'))
from dispatch import run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',default='runs/S4/cylinder');p.add_argument('--clean64',action='store_true');p.add_argument('--mesh-cached64',action='store_true');a=p.parse_args()
 result=run(['apps/fr3_grasp.py','smoke','1700','--mesh-file','tests/assets/stl/cylinder256.stl',
  '--mesh-half-mm','5','5','31.25','--mesh-subdiv','7','--initial-clamp-N','2',
  *(['--clean64'] if a.clean64 else []),*(['--mesh-cached64'] if a.mesh_cached64 else []),'--tag','cylinder_STL','--output',a.output],'fr3',ROOT/a.output,
  seconds=1200,extra={'TACTILE_CAPTURE_SKIN':'1'})
 print(result,flush=True);sys.exit(result['returncode'])

