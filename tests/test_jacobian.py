"""Preserve both the 12-double pilot and NewtonLog ABI."""
import ctypes as ct
from pathlib import Path
import numpy as np
from plane_probe import Log, Row


def test_newton_abi():
    lib = ct.CDLL(str(Path(__file__).resolve().parents[1]/'build/libtactile_mujoco.so'))
    for name, typ in [('pilot_row_size', Row), ('pilot_log_size', Log)]:
        size = getattr(lib, name)
        size.restype = ct.c_size_t
        assert size() == ct.sizeof(typ)


def test_weighted_jacobian():
    from independent import jacobian_stats
    J = np.array([1.,1.,1.,2.,2.,2.])
    V = np.array([3.,3.,3.,1.,1.,1.])
    s = jacobian_stats(J, V)
    assert s['J_bar_min'] == s['J_bar_max'] == 1.25
    assert s['max_J'] == 2 and s['macro_ratio_max'] == 1.6
    assert s['macro_ratio_unweighted_max'] == 2 / 1.5


def test_prism_grouping():
    from independent import jacobian_stats
    J = np.array([1.,1.,1.,2.,2.,2.])
    V = np.array([3.,3.,3.,1.,1.,1.])
    s = jacobian_stats(J, V, 3)
    assert s['J_bar_min']==1 and s['J_bar_max']==2
    assert s['macro_ratio_max']==1


def test_intra_group_extrema():
    from independent import jacobian_stats
    # Two groups with different scales. Cross-group extrema give wrong spreads.
    j = np.array([1., 2., 3., 10., 12., 12.])
    v = np.array([1., 1., 2., 12., 4., 4.])
    s = jacobian_stats(j, v, 3)
    expected = dict(J_bar_min=2.25, J_bar_max=10.8, macro_ratio_min=1/2.25,
                    macro_ratio_max=3/2.25, max_intra_dev=1-1/2.25,
                    intra_J_spread_max=3., intra_V0_spread_max=3.)
    for key, value in expected.items():
        np.testing.assert_allclose(s[key], value, rtol=1e-14)
    s = jacobian_stats(j, v, 6)
    bar = 225/24
    expected.update(J_bar_min=bar, J_bar_max=bar, macro_ratio_min=1/bar,
                    macro_ratio_max=12/bar, max_intra_dev=1-1/bar,
                    intra_J_spread_max=12., intra_V0_spread_max=12.)
    for key, value in expected.items():
        np.testing.assert_allclose(s[key], value, rtol=1e-14)
