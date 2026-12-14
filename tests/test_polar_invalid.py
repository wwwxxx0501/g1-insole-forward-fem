"""Inject a prescribed magnetic tet without touching the mechanical solve."""
import ctypes as ct
import sys
from pathlib import Path
import numpy as np
import pytest
import cupy as cp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters/python'))
from unified import Hall
from tactile_env import FR3TactileEnv,G1TactileEnv


@pytest.mark.parametrize('family,polar',[('g1',True),('fr3',True),('fr3',False)])
@pytest.mark.parametrize('lean',[True,False])
@pytest.mark.parametrize('graph',[True,False])
def test_invalid_field_rejects_step(monkeypatch,family,polar,lean,graph):
    monkeypatch.setenv('TACTILE_HALL_40MM','1')
    monkeypatch.setenv('DUAL_PAD','1' if graph else '0')
    bound = []
    original = Hall.__init__
    def capture(self,*args):
        original(self,*args)
        bound.append(self)
    monkeypatch.setattr(Hall,'__init__',capture)
    env = G1TactileEnv(hall_stride=1,audit_magnetics=True) if family=='g1' else FR3TactileEnv(audit_magnetics=True)
    with env:
        _,initial = env.reset()
        assert initial['min_r_mm']>0 and len(initial['min_r_mm_per_pad'])==2
        assert initial['polar_rotation']==('R' if family=='g1' else 'F')
        assert initial['cutoff_definition']==('reference' if family=='g1' else 'full')
        addr,lib = env.data._address,env.lib
        for j in (0,1):
            assert not lib.configure_lean_output(addr,j,int(lean))
            if not graph:
                assert not lib.configure_newton_graph(addr,j,0)
        # Advance past the initial cache. Then replace one source on side 1.
        assert not env.step(None)[2]
        pad,h = env.pair.pads[1],bound[1]
        buffers = {v.data.ptr:v for v in pad.memory if isinstance(v,cp.ndarray)}
        n = len(pad.X)
        # The prefix receives the normal hall_cast. A separate suffix carries a
        # constant affine gradient at four test nodes. det F=1 for the shear.
        U = cp.zeros((n+4,3),'f')
        U[n+2,0 if polar else 1] = 4096 if polar else -2
        X = cp.vstack([buffers[h.X],cp.zeros((4,3),'f')])
        tet = buffers[h.tet].copy()
        tet[0] = cp.arange(n,n+4,dtype='i')
        grad = buffers[h.grad].copy()
        grad[0] = cp.asarray(np.vstack([-np.ones(3),np.eye(3)]),'f')
        h.X,h.tet,h.grad,h.u = [v.data.ptr for v in (X,tet,grad,U)]
        cp.cuda.get_current_stream().synchronize()
        assert not lib.bind_hall(addr,1,ct.byref(h))
        if family=='fr3' and polar:
            assert not lib.bind_film_source(addr,1,5.6891,0.,(ct.c_float*6)(.3624,0,0,.3624,0,0),1)
        lib.paired_graph_counts.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
        def count():
            a = np.zeros(2,'i')
            assert not lib.paired_graph_counts(addr,1,a.ctypes.data)
            return int(a[0])
        before = count()
        t = env.data.time
        obs,_,stop,_,info = env.step(None)
        assert stop and info['invalid'] and env.data.time==t, info
        assert info['failure']['status']==12 and info['failure']['side']==1, info
        assert info['failure']['kind']=='invalid_input'
        assert ('graph' if graph else 'fallback') in info['failure']['detail']
        assert count()-before==int(graph)
