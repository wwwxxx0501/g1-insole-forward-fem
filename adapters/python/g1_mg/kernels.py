"""Bind host stubs in libtactile_sim for capture; the online graph owns all launches."""
import ctypes as ct
import os

from pathlib import Path
import cupy as cp
import numpy as np
P=ct.c_void_p
def library(plugin):
    lib=ct.CDLL(str(Path(plugin._name).resolve().with_name('libtactile_sim.so')))
    lib.tactile_g1_capture_kernel.argtypes=[P,ct.c_uint,ct.c_uint,ct.POINTER(P),ct.c_size_t,P]
    lib.tactile_g1_cooperative_kernel.argtypes=lib.tactile_g1_capture_kernel.argtypes
    lib.tactile_g1_dynamic_shared.argtypes=[P,ct.c_int]
    return lib
class Kernel:
    def __init__(self,lib,source,name):
        self.lib=lib
        self.symbol='tactile_g1_'+Path(source).stem+'_'+name
        self.stub=ct.cast(getattr(self.lib,self.symbol),P)
    @property
    def max_dynamic_shared_size_bytes(self):
        return self.shared
    @max_dynamic_shared_size_bytes.setter
    def max_dynamic_shared_size_bytes(self,value):
        rc=self.lib.tactile_g1_dynamic_shared(self.stub,value)
        if rc:raise RuntimeError((self.symbol,'shared memory',rc))
        self.shared=value
    def __call__(self,grid,block,args,shared_mem=0):
        if len(grid)!=1 or len(block)!=1:raise ValueError((self.symbol,grid,block))
        # Keep contiguous scalar argument storage alive up to the CUDA launch return.
        values=[]
        for arg in args:
            if isinstance(arg,cp.ndarray):values.append(P(arg.data.ptr))
            elif isinstance(arg,np.int32):values.append(ct.c_int32(int(arg)))
            elif isinstance(arg,np.float32):values.append(ct.c_float(float(arg)))
            elif isinstance(arg,np.float64):values.append(ct.c_double(float(arg)))
            else:raise TypeError((self.symbol,type(arg)))
        argv=(P*len(values))(*(ct.addressof(v) for v in values))
        dispatch=self.lib.tactile_g1_cooperative_kernel if self.symbol.endswith(('_resident_cycle','_resident_gcr','_gcr_panel')) else self.lib.tactile_g1_capture_kernel
        error=dispatch(self.stub,grid[0],block[0],argv,shared_mem,cp.cuda.get_current_stream().ptr)
        if error:raise RuntimeError((self.symbol,'launch',error))
