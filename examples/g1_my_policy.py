"""Real ONNX G1 walking adapter smoke test with independent FEM support."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'apps'),str(ROOT/'adapters/python'),str(ROOT/'apps/verification')]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=2)
 p.add_argument('--policy',type=Path);p.add_argument('--mesh',type=Path)
 p.add_argument('--output',default=str(ROOT/'runs/my_g1'))
 a=p.parse_args()
 if a.steps<1:p.error("steps must be positive")
 from types import SimpleNamespace
 from g1_walk import run
 return 0 if run(SimpleNamespace(task='walk',steps=a.steps,mode=3,grid='Z4B',material='calibrated',
  output=a.output,force_limit=None,mesh_override=a.mesh,capture_window=False,baseline_transport=False,
  policy_override=a.policy)) else 2
if __name__=='__main__':sys.exit(main())

