import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'tools'))
from check_g1_mesh_invariants import inspect, directed
from independent import region_jacobians


def test_baseline():
    p = root/'profiles/g1/compact_Z4B.npz'
    z = inspect(p,p)
    assert z['fixed_histogram'][1:] == [7424]*3+[0]
    assert (z['step_cross'],z['step_cross_ge3'],z['touches_high_ge3']) == (2034,1253,1286)
    assert z['g1_mg_aligned'] and z['hausdorff_mm'] == 0


def test_segment_interior():
    a = np.array([[[0.,0.],[2.,0.]]])
    b = np.array([[[0.,0.],[0.,1.]],[[2.,0.],[2.,1.]]])
    assert abs(directed(a,b)-1) < 1e-9


def test_regions_after_weighting():
    j = np.array([.5,1.,1.,1.,1.,2.])
    mask = np.arange(6)>0
    r = region_jacobians(j,np.array([2.,1.,1.,1.,1.,1.]),mask,np.arange(6)==5)
    assert r['min_J_bar']==1 and r['D_bulk']==1 and r['bulk_kept']==5
    assert r['max_J_interior']==1 and r['max_J_rim']==2 and not r['gates']['D_bulk']


def test_ramp_vs_vertical_wall():
    d=root/'profiles/g1'
    p=d/'compact_Z4B.npz'
    ramp,wall=[inspect(d/'candidates'/('compact_Z4B_'+s+'.npz'),p) for s in ['s1','p1r']]
    assert ramp['step_cross']==wall['step_cross']==0
    assert ramp['inclined_fixed_faces']>0 and wall['inclined_fixed_faces']==0
    assert not wall['nonmanifold_faces'] and wall['mixed_fixed_heights']>0
    assert wall['fixed_ge3']>0 and wall['fixed_boundary_faces']>0
    assert wall['min_edge_mm']>=.3 and wall['hausdorff_mm']<.02
