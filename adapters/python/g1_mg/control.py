"""CUDA conditional graph helpers using only the loaded production library."""
import ctypes as ct
from contextlib import contextmanager
import cupy as cp

P = ct.c_void_p
H = ct.c_ulonglong

def check(status):
    if status:
        raise RuntimeError(cp.cuda.runtime.getErrorString(status))

class Conditional:
    def __init__(self, core):
        self.core = core
        self.body_graphs = []
        self.child = cp.cuda.Stream(non_blocking=True)

    def handle(self, parent):
        handle = H()
        check(self.core.tactile_mg_make_handle(P(parent.ptr), ct.byref(handle)))
        return handle

    def predicate(self, handle, live):
        stream = cp.cuda.get_current_stream()
        check(self.core.tactile_mg_launch_predicate(handle, P(live.data.ptr), P(stream.ptr)))

    def insert(self, stream, leaf):
        check(self.core.tactile_mg_add_leaf(P(stream.ptr), P(leaf.graph)))

    @contextmanager
    def body(self, handle, parent, loop):
        created = P()
        check(self.core.tactile_mg_begin_body(P(parent.ptr), P(self.child.ptr), handle, int(loop), ct.byref(created)))
        self.body_graphs.append(created.value)
        with self.child:
            yield
        check(self.core.tactile_mg_end_body(P(self.child.ptr)))
