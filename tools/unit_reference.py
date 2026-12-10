"""Generate static fixtures with the exact archived CUDA routines, never with the C++ port."""
import os, sys
import numpy as np
import cupy as cp
from pathlib import Path
from wavesolve import build
from witness_unit import witness
def main(h):
 v=build(h,'B');m=v['m'];seed=m.seed.copy()
 dst=Path(os.environ['fixture_dir']);dst.mkdir(exist_ok=True)
 for state,q in [('preload',seed),('small',seed*.0001),('compressed',(-.55*(m.x[:,2]-m.X[:,2].min())[:,None]*cp.array([0.,0.,1.])).ravel()),('impact',cp.asarray(np.load(Path(os.environ['WAVE'])/'fr_universal_sym'/f'ref_0_{h}_99.npz')['q']))]:
  m.q[:]=q;m.center[2]=m.cz-(570e-6 if state=='impact' else 0.)
  witness(m,q);g,e,J,ec,gap,F=m.buff['d'];d=dict(q=q.get(),r=g.get(),energy=e.get(),jac=J.get());m.elastic(q,'f',True,analytic=True);d['K']=m.blk.get()
  if state in ['preload','impact']:
   g.fill(0);m.sphere(q);d['cforce']=F.get();d['cenergy']=ec.get();d['cr']=g.get();m.blk.fill(0);m.sphere(q,'f',True);d['cK']=m.blk.get()
   v['readhall']();d['hall']=v['hall'].get()
  if state=='preload':
   m.elastic(q,'f',True,analytic=True);m.sphere(q,'f',True);m.elastic(q);m.sphere(q);b=-g.astype('f')+cp.asarray(np.random.default_rng(143).normal(scale=1e-4,size=m.n).astype('f'))
   mg=v['mg'];mg.factor();mg.tol.fill(.001);mg.start(b)
   while int(mg.live[0]):mg.iteration()
   mg.finish();d['rhs']=b.get();d['mg_iters']=np.array([int(mg.it[0])],dtype='i');d['mg_rel']=np.array([float(mg.rel[0])])
  np.savez_compressed(dst/f'{h}_{state}.npz',**d)
if __name__=='__main__':
 with cp.cuda.Stream(non_blocking=True):main(sys.argv[1])

