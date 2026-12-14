import ctypes as ct
import json
import os
from pathlib import Path
import numpy as np
import pytest
import cupy as cp
from unified import Hall
from tactile_env import G1TactileEnv


def test_large_excursion(monkeypatch):
    monkeypatch.setenv('TACTILE_HALL_40MM','1')
    with G1TactileEnv(hall_stride=1) as env:
        _,info=env.reset()
        assert info['cutoff_definition']=='reference' and not info['cutoff_guard_triggered']
        pad=env.pair.pads[0]
        fn=env.lib.prescribed_g1_field_timed
        P=ct.c_void_p
        fn.argtypes=[P,ct.c_int,P,ct.c_int,ct.c_int,P,P,P]
        def field(local):
            out=np.empty((len(pad.hall_chips),3))
            assert fn(env.data._address,0,out.ctypes.data,len(out),local,None,None,None)==0
            return out
        old=pad.q.get(stream=pad.stream)
        stretch=np.array([1/np.sqrt(.7),1/np.sqrt(.7),.7])
        assert abs(stretch.prod()-1)<1e-14
        u=pad.X*(stretch-1)
        pad.q.set(u,stream=pad.stream)
        protected=field(1)
        status=env._magnetic_contract()
        assert status['cutoff_guard_per_pad']==[True,False]
        full=field(0)
        assert protected.tobytes()==full.tobytes() and np.linalg.norm(full)>0
        peak=np.linalg.norm(u[np.unique(pad.T[pad.mat==1])],axis=1).max()
        np.testing.assert_allclose(peak,status['film_max_displacement_mm'][0],rtol=1e-6)
        if 'D2_EVIDENCE' in os.environ:
            np.savez(Path(os.environ['D2_EVIDENCE'])/'iso.npz',protected=protected,full=full,u=u)
            print('ISO',json.dumps(status))
        pad.q.set(old,stream=pad.stream)
        field(1)
        assert not env._magnetic_contract()['cutoff_guard_triggered']


@pytest.mark.parametrize("graph",[True,False])
def test_published_full_field_same_step(monkeypatch,graph):
    """Isolate source displacement from the solver by using a private film suffix."""
    monkeypatch.setenv("TACTILE_HALL_40MM","1")
    monkeypatch.setenv("DUAL_PAD",str(int(graph)))
    bindings=[]
    init=Hall.__init__
    def capture(self,*args):
        init(self,*args)
        bindings.append(self)
    monkeypatch.setattr(Hall,"__init__",capture)
    with G1TactileEnv(hall_stride=1) as env:
        env.reset()
        lib,addr=env.lib,env.data._address
        if not graph:
            for j in (0,1):
                assert not lib.configure_newton_graph(addr,j,0)
        assert not env.step()[2]
        pad,h=env.pair.pads[0],bindings[0]
        arrays={a.data.ptr:a for a in pad.memory if isinstance(a,cp.ndarray)}
        n=len(pad.X)
        orig=(h.X,h.tet,h.u)
        X=cp.vstack([arrays[h.X],arrays[h.X]])
        T=arrays[h.tet]+np.int32(n)
        U=cp.zeros((2*n,3),'f')
        U[n:]=cp.asarray(pad.X*(np.array([1/np.sqrt(.7),1/np.sqrt(.7),.7])-1),'f')
        cp.cuda.get_current_stream().synchronize()
        h.X,h.tet,h.u=[v.data.ptr for v in (X,T,U)]
        assert not lib.bind_hall(addr,0,ct.byref(h))
        obs,_,stop,_,info=env.step()
        assert not stop and info['cutoff_guard_per_pad']==[True,False],info
        full=np.empty_like(obs['Hall_uT'][0])
        fn=lib.prescribed_g1_field_timed
        P=ct.c_void_p
        fn.argtypes=[P,ct.c_int,P,ct.c_int,ct.c_int,P,P,P]
        assert not fn(addr,0,full.ctypes.data,len(full),0,None,None,None)
        assert (full*1e6).tobytes()==obs['Hall_uT'][0].tobytes()
        h.X,h.tet,h.u=orig
        assert not lib.bind_hall(addr,0,ct.byref(h))
        assert not env.step()[-1]['cutoff_guard_triggered']
