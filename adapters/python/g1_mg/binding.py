"""Build a private multigrid hierarchy and bind three CUDA executables to one pad."""
import os
import warnings
import ctypes as ct
import re
import sys
from pathlib import Path
import cupy as cp
import numpy as np

def bind(lib,data,pad,index,kind="plane"):
    from .hierarchy import Tree
    from .bicg import BoundedBiCG
    from .kernels import Kernel,library
    core=library(lib)
    def raw(file,name):return Kernel(core,file,name)
    with np.load(pad.path) as mesh:
        fr = 'xyz_mm' in mesh
        embed = fr or getattr(pad,'stepped_g1',False)
        if fr:
            xyz, fixed = mesh['xyz_mm'], mesh['fixed']
        elif embed:
            xyz,fixed=mesh['nodes'],pad.fixed
        else:
            xyz=mesh['nodes'];fixed=mesh['fixed']
            free=np.ones(len(xyz),bool);free[fixed]=False
            coords=xyz[free];bottom=xyz[fixed,2];columns=len(bottom)
            if any(not np.array_equal(layer[:,:2],xyz[fixed,:2]) for layer in coords.reshape(-1,columns,3)):
                raise ValueError('G1 hierarchy expects vertically aligned columns')
    stream=pad.stream
    with stream:
        k=pad.block_matrix
        ip=pad.z['ip'];col=pad.z['cols']
        n=len(ip)-1
        k.fill(0);diag=np.flatnonzero(np.repeat(np.arange(n),np.diff(ip))==col)
        k[cp.asarray(diag)]=cp.eye(3,dtype='f')
        bad=cp.zeros(1,'i')
        embedding = None
        pitches = [4.,8.,20.]
        if embed:
            from .column_embedding import ColumnEmbedding
            embedding = ColumnEmbedding(xyz,fixed,ip,col,k)
            coords,bottom = embedding.coords,embedding.bottom
            columns=len(bottom)
            if fr:pitches=[3.,6.]
        desc=[{'free_dof':3*n,'columns':columns}]
        level=Tree(coords,bottom,embedding.row if embed else ip,embedding.col if embed else col,embedding.blocks if embed else k,pitches,48,bad,desc,raw,fr3=fr)
        if os.getenv('TACTILE_MG_ROUND_PROBE')=='1':
            # First word is the V-cycle counter; rows contain cumulative counts
            # and contact categories, followed by one byte-state (int) per vertex.
            pad.probe=cp.zeros(1+65*5+columns,'i')
            level.cycle_tally=pad.probe[:1]
            pad.ridge_trace=cp.zeros(65,'f')
            lib.bind_mg_ridge_trace.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
            if lib.bind_mg_ridge_trace(data._address,index,pad.ridge_trace.data.ptr):raise RuntimeError('ridge probe binding failed')
            lib.bind_mg_round_probe.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
            if lib.bind_mg_round_probe(data._address,index,pad.probe.data.ptr):raise RuntimeError('round probe binding failed')
        if len(desc)!=1+len(pitches):raise ValueError(desc)
        if os.getenv('TACTILE_RESIDENT_CYCLE')=='1':
            level.bind_resident_cycle()
        elif os.getenv('TACTILE_RESIDENT_COARSE')=='1':
            level.child.bind_resident_cycle()
        rhs=pad.lu.vec[0][0].reshape(-1);out=pad.lu.vec[1][0].reshape(-1)
        assert rhs.size==out.size==3*n
        rhs.fill(1);source_rhs=cp.zeros(level.n,dtype=rhs.dtype);amp=cp.empty(1,'f')
        def prepare():
            bad.fill(0)
            if embed:embedding.refresh()
            level.factor()
            normalize()
        def normalize():
            amp[:]=cp.maximum(cp.linalg.norm(rhs),cp.float32(1.e-25))
            if embed:
                source_rhs.reshape(-1,3)[embedding.node]=(rhs/amp).reshape(-1,3)
            else:cp.divide(rhs,amp,out=source_rhs)
        def capture(fn):
            pool=cp.cuda.MemoryPool()
            with cp.cuda.using_allocator(pool.malloc):
                fn();stream.synchronize()
                stream.begin_capture()
                fn()
                graph=stream.end_capture()
            return graph,pool
        pre,pool1=capture(prepare)
        adaptive=os.getenv("TACTILE_MG_EW")=="1"
        # FR3 reuses only within this Newton step. The current fine operator
        # is refreshed independently of the cached preconditioner hierarchy.
        reuse_requested=not fr and os.getenv("TACTILE_MG_REUSE")=="1"
        # Native bind_adaptive_mg qualifies history reuse for Plane only.
        # Box still uses adaptive fresh factors and the same true-defect guard.
        reuse=reuse_requested and kind=="plane"
        if reuse_requested and not reuse:
            warnings.warn("MG history reuse is qualified for Plane only; using fresh factors for "+kind,RuntimeWarning)
        eta=cp.full(1,.002,dtype='f')
        primary_gcr = level.fused and os.getenv('TACTILE_MG_GCR')=='1'
        cap_setting = 'TACTILE_GCR_CAP' if primary_gcr else 'TACTILE_BICG_CAP'
        max_iterations = int(os.getenv(cap_setting, '16'))
        if not 1 <= max_iterations <= 64:
            raise ValueError('Krylov iteration cap must be in [1, 64]')
        online=BoundedBiCG(level,source_rhs,stream,core,tol=eta if adaptive else .002,cap=max_iterations)
        def finish():
            sol=online.x.reshape(-1,3)[embedding.node].reshape(-1) if embed else online.x
            cp.multiply(sol,amp,out=out)
            # A bad column factor must provoke the native true-defect guard.
            out[:]=cp.where(bad==0,out,cp.float32(0.))
        post,pool2=capture(finish)
        handles=[pre,online.graph,post]
        counts=[];audit=[]
        for graph in handles:
            row=(ct.c_int*5)()
            error=core.tactile_mg_audit(ct.c_void_p(graph.graph),ct.byref(row))
            if not error and graph is online.graph:
                if row[3]!=len(online.gate.body_graphs):raise RuntimeError('missing conditional graph body')
                for body in online.gate.body_graphs:
                    child=(ct.c_int*5)()
                    error=core.tactile_mg_audit(ct.c_void_p(body),ct.byref(child))
                    if error or child[3]:raise RuntimeError('unexpected nested conditional body')
                    for i in range(5):row[i]+=child[i]
            if error or not row[0] or row[1]:raise RuntimeError(('MG graph audit',error,list(row)))
            counts.append(row[0])
            audit.append(dict(zip(('nodes','host','memcpy','conditional','child'),row)))
        ptr=ct.c_void_p
        lib.bind_search_graphs.argtypes=[ptr,ct.c_int,ptr,ptr,ptr]
        if lib.bind_search_graphs(data._address,index,*(g.graphExec for g in handles)):
            raise RuntimeError('graph binding failed')
        lib.bind_search_leaves.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ptr,ptr]
        if lib.bind_search_leaves(data._address,index,pre.graph,online.leaves[0].graph,
                                  online.leaves[1].graph,post.graph,online.live.data.ptr):
            raise RuntimeError('conditional solver leaves failed to bind')
        fallback_gcr = not online.gcr and level.fused and os.getenv('TACTILE_BICG_GCR_RESCUE')=='1'
        if fallback_gcr or (online.gcr and os.getenv('TACTILE_GCR_GUARD')=='1'):
            correct = not fr and os.getenv('TACTILE_KRYLOV_CORRECT')=='1'
            correction_rhs = cp.zeros_like(source_rhs) if correct else source_rhs
            correction_tol = eta.copy() if correct else eta
            backup=BoundedBiCG(level,correction_rhs,stream,core,tol=correction_tol if adaptive or correct else .002,cap=64 if fallback_gcr else (32 if fr else 16),gcr=fallback_gcr)
            start_graph=backup.leaves[0]
            start_pool=None
            if correct:
                origin=cp.zeros_like(source_rhs)
                def prepare_correction():
                    residual=source_rhs-level.mv(online.x)
                    norm=cp.linalg.norm(residual)
                    # The original right-hand side has unit norm. A broken
                    # primary estimate restarts the backup from zero.
                    keep=cp.isfinite(norm) & (norm<1)
                    cp.copyto(origin,cp.where(keep,online.x,cp.float32(0)))
                    cp.copyto(correction_rhs,cp.where(keep,residual,source_rhs))
                    correction_tol[:]=cp.minimum(cp.float32(.4),cp.float32(.8)*eta/cp.where(keep,cp.maximum(norm,cp.float32(1e-12)),cp.float32(1)))
                    backup.start()
                start_graph,start_pool=capture(prepare_correction)
            def publish_backup():
                solution=backup.x.reshape(-1,3)[embedding.node].reshape(-1) if embed else backup.x
                if correct:solution=solution+origin
                cp.multiply(solution,amp,out=out)
                out[:]=cp.where(bad==0,out,cp.float32(0.))
            pub,backup_pool=capture(publish_backup)
            lib.bind_krylov_backup.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ptr]
            if lib.bind_krylov_backup(data._address,index,start_graph.graph,backup.leaves[1].graph,pub.graph,backup.live.data.ptr):
                raise RuntimeError('guarded Krylov recovery leaves could not be bound')
            pad.krylov_backup=(backup,pub,backup_pool,start_graph,start_pool,
                               origin if correct else None,correction_rhs,correction_tol)
        if embed and (os.getenv("TACTILE_BSR_CHECK")=="1" or (not fr and (os.getenv("TACTILE_PLANE_LM")=="1" or os.getenv("TACTILE_KNN")=="1"))):
            # The nonlinear system uses the original free-node ordering.
            # The padded column embedding belongs only to the preconditioner.
            pad.bsr_pattern=(cp.asarray(ip),cp.asarray(col))
            lib.bind_mg_block_pattern.argtypes=[ptr,ct.c_int,ptr,ptr,ct.c_int]
            if lib.bind_mg_block_pattern(data._address,index,pad.bsr_pattern[0].data.ptr,pad.bsr_pattern[1].data.ptr,n):
                raise RuntimeError("invalid FR3 finest block ordering")
        if not embed and (os.getenv("TACTILE_BSR_CHECK")=="1" or os.getenv("TACTILE_PLANE_LM")=="1" or os.getenv("TACTILE_KNN")=="1"):
            lib.bind_mg_block_pattern.argtypes=[ptr,ct.c_int,ptr,ptr,ct.c_int]
            if lib.bind_mg_block_pattern(data._address,index,level.ip.data.ptr,level.col.data.ptr,n):
                raise RuntimeError("invalid finest block ordering")
        if os.getenv("TACTILE_MG_HALFSTEP")=="1":
            head,tail,second=online.split_iteration(capture)
            lib.bind_mg_half_iteration.argtypes=[ptr,ct.c_int,ptr,ptr,ptr]
            if lib.bind_mg_half_iteration(data._address,index,head.graph,tail.graph,second.data.ptr):
                raise RuntimeError('could not bind guarded second V-cycle')
        if adaptive or reuse:
            def refresh_numeric():
                bad.fill(0)
                if embed:embedding.refresh()
                level.factor()
            numeric,npool=capture(refresh_numeric)
            rhs_graph,rpool=capture(normalize)
            snapshot=cp.zeros_like(k)
            counters=cp.zeros(4,dtype='i')
            lib.bind_adaptive_mg.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ptr,ct.c_int,ptr,ct.c_int]
            if lib.bind_adaptive_mg(data._address,index,numeric.graph,rhs_graph.graph,eta.data.ptr if adaptive else 0,
                                    counters.data.ptr,len(k),snapshot.data.ptr,int(reuse)):
                raise RuntimeError('adaptive MG graph binding failed')
            if reuse and os.getenv("TACTILE_MG_ITER_REUSE","1")=="1":
                lib.bind_mg_iteration_history.argtypes=[ptr,ct.c_int,ptr,ptr]
                if lib.bind_mg_iteration_history(data._address,index,online.it.data.ptr,counters[3:].data.ptr):
                    raise RuntimeError("could not bind MG reuse history")
            pad.mg_cache=(numeric,rhs_graph,npool,rpool,snapshot,counters,eta)
        pad.mg_owner=(level,online,source_rhs,amp,pre,post,pool1,pool2,bad,embedding)
        stream.synchronize()
        return {'reuse_requested':reuse_requested,'reuse_enabled':reuse,'levels':desc,'graph_nodes':counts,'recursive_audit':audit,'host_nodes':0,'cap':max_iterations,'requested_relative':.002,'native_guard':.005}
