"""Executable P0 acceptance definitions. No production hooks."""
import numpy as np
import pytest


def test_joint_limits():
    a = [[100., 0, 0]]
    assert joint_gate(a, [[101.,0,0]], a, [[103.,0,0]], 0)['passed']
    assert not joint_gate(a, [[104.,0,0]], a, [[104.,0,0]], 0)['passed']
    assert not joint_gate(a, [[97.,0,0]], a, a, 0)['passed']
    x = [[100.,0,0],[10.,0,0]]
    y = [[100.,0,0],[11.,0,0]]
    assert not joint_gate(x, y, x, y, 0)['passed']
    assert not joint_gate(a, a, a, a, 100)['passed']


@pytest.mark.parametrize('key', ['qpos', 'force', 'Hall'])
def test_byte_gate(key):
    run = dict(qpos=np.ones((3,2)), force=np.zeros((3,2)), Hall=np.zeros((3,2)))
    other = {k:v.copy() for k,v in run.items()}
    assert deterministic(run, other)
    other[key][0,0] = -0.0
    assert not deterministic(run, other)
    assert not deterministic(run, {**run, key:run[key].astype('f')})


def test_speed_limits_and_diagnostic_only():
    assert speed_gate([50]*100, max_J=23)['passed']
    assert not speed_gate([51]*100)['passed']
    assert not speed_gate([10]*98+[201]*2)['passed']
    assert speed_gate([10]*100+[2000])['passed']
    result = speed_gate([10]*100+[2001])
    assert not result['passed'] and result['failures'] == [{'frame':100,'failure_class':'budget'}]
    assert not speed_gate([10]*100, elapsed_s=5.1)['passed']


@pytest.mark.parametrize('bad', [[], [0], [-1], [np.nan], [np.inf]])
def test_invalid_timings(bad):
    with pytest.raises(ValueError):
        speed_gate(bad)


def joint_gate(A, B, C, D, floor):
    """One side, one frame, aligned chip by xyz arrays in identical units."""
    a, b, c, d = [np.asarray(x, dtype=float) for x in (A,B,C,D)]
    if (a.ndim != 2 or a.shape[1] != 3 or not a.size or not np.isfinite(floor)
            or floor < 0 or any(x.shape != a.shape or not np.isfinite(x).all()
                                 for x in (a,b,c,d))):
        raise ValueError('invalid aligned chip data')
    signal = np.linalg.norm(a, axis=1)
    strong = (signal >= .1*signal.max()) & (signal > floor)
    if not strong.any():
        return dict(passed=False, reason='no strong reference')
    joint = np.linalg.norm(d-a)/np.linalg.norm(a)
    interaction = np.linalg.norm((d-b)-(c-a))/np.linalg.norm(a)
    p95 = np.percentile(np.linalg.norm((d-a)[strong], axis=1)/signal[strong], 95)
    return dict(joint=float(joint), interaction=float(interaction), strong_p95=float(p95),
                passed=bool(joint <= .03 and interaction <= .02 and p95 <= .05))


def deterministic(first, second):
    """Caller verifies the matching binary hashes and complete frame indices."""
    for key in ('qpos', 'force', 'Hall'):
        a, b = np.asarray(first[key]), np.asarray(second[key])
        if (a.dtype != b.dtype or a.shape != b.shape or not a.size
                or a.dtype.kind not in 'fiu' or not np.isfinite(a).all()
                or a.tobytes() != b.tobytes()):
            return False
    return True


def speed_gate(wall_ms, *, elapsed_s=None, max_J=None):
    times = np.asarray(wall_ms, dtype=float)
    if times.ndim != 1 or not times.size or not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError('invalid frame times')
    if elapsed_s is not None and (not np.isfinite(elapsed_s) or elapsed_s <= 0):
        raise ValueError('invalid elapsed time')
    duration = max(times.sum()/1000, elapsed_s or 0.)
    rate = times.size / duration
    p50, p99 = np.percentile(times, [50,99])
    failures = [dict(frame=int(i), failure_class='budget') for i in np.flatnonzero(times > 2000)]
    return dict(passed=bool(rate >= 20 and p99 <= 200 and not failures),
                steps_s=float(rate), p50_ms=float(p50), p99_ms=float(p99),
                mean_ms=float(times.mean()), worst_ms=float(times.max()),
                worst_frame=int(times.argmax()), failures=failures, max_J=max_J)
