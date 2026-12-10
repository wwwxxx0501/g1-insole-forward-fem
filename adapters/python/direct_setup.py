"""FP32 cuDSS. Object-local settings and explicit CSR triangle and dense RHS layouts."""
import ctypes as ct,os
from pathlib import Path
import cupy as cp,numpy as np
from scipy import sparse
V=ct.c_void_p
class DeviceLU:
 def __init__(self,m,bits=32,pool=True,mtype=3,mview=1,arena=None):
    self.lib=ct.CDLL('libcudss.so.0');self.h,self.config,self.data,self.mat=[V() for _ in range(4)]
    self.call('Create',ct.byref(self.h))
    self.arena=None
    if arena is not None:
        self.core,capacity=arena;self.core.tactile_bind_factor_pool.argtypes=[V,ct.c_size_t]
        self.core.tactile_bind_factor_pool.restype=V
        self.arena=self.core.tactile_bind_factor_pool(self.h,capacity)
        if not self.arena:raise RuntimeError('cuDSS private capture pool setup')
    self.call('ConfigCreate',ct.byref(self.config))
    algorithm=os.getenv('TACTILE_SPD_REORDER') if mtype==3 else None
    if algorithm is not None:
        value=ct.c_int(int(algorithm))
        if not 0<=value.value<=4:raise ValueError('invalid cuDSS reordering algorithm')
        self.call('ConfigSet',self.config,0,ct.byref(value),ct.c_size_t(ct.sizeof(value)))
    if self.arena:
        self.core.tactile_factor_pool_config.argtypes=[V]
        if self.core.tactile_factor_pool_config(self.config):raise RuntimeError('cuDSS pool registration policy')
    self.call('DataCreate',self.h,ct.byref(self.data));self.call('SetStream',self.h,V(cp.cuda.get_current_stream().ptr))
    self.n=n=m.nf*3;p=m.z['ip'];c=m.z['cols'];A=sparse.bsr_matrix((np.arange(9*len(c),dtype='i').reshape(-1,3,3),c,p),shape=(n,n)).tocsr()
    self.full_nnz=len(A.data)
    original=A
    if mview==1:A=sparse.tril(A,format='csr')
    if mview==2:A=sparse.triu(A,format='csr')
    self.transpose_order=None
    if mview:
        B=original.T.tocsr()
        B=(sparse.tril if mview==1 else sparse.triu)(B,format='csr')
        A.sort_indices();B.sort_indices()
        if not (np.array_equal(A.indptr,B.indptr) and np.array_equal(A.indices,B.indices)):
            raise ValueError("symmetric preconditioning requires a symmetric sparsity pattern")
        self.transpose_order=cp.asarray(B.data)
    self.order=cp.asarray(A.data);self.ip=cp.asarray(A.indptr);self.col=cp.asarray(A.indices);self.values=cp.empty(len(A.data),'f');self.ready=False
    self.call('MatrixCreateCsr',ct.byref(self.mat),ct.c_int64(n),ct.c_int64(n),ct.c_int64(len(A.data)),V(self.ip.data.ptr),V(),V(self.col.data.ptr),V(self.values.data.ptr),10,10,0,mtype,mview,0)
    self.vec=self.dense(1)
 def call(self,op,*args):
    ret=getattr(self.lib,'cudss'+op)(*args)
    if ret:raise RuntimeError((op,ret))
 def dense(self,k):
    blocks=[]
    for _ in range(2):
        a=cp.zeros((k,self.n),'f');desc=V()
        self.call('MatrixCreateDn',ct.byref(desc),ct.c_int64(self.n),ct.c_int64(k),ct.c_int64(self.n),V(a.data.ptr),0,0);blocks.append((a,desc))
    return blocks
 def phase(self,phase,vec):
    self.call('Execute',self.h,phase,self.config,self.data,self.mat,vec[1][1],vec[0][1])
 def close(self):
    if not self.h.value:return
    for _,desc in self.vec:self.call('MatrixDestroy',desc)
    self.call('MatrixDestroy',self.mat)
    self.call('DataDestroy',self.h,self.data)
    self.call('ConfigDestroy',self.config)
    self.call('Destroy',self.h)
    self.h=V()
    if self.arena:
        self.core.tactile_release_factor_pool.argtypes=[V]
        self.core.tactile_release_factor_pool(self.arena);self.arena=None
