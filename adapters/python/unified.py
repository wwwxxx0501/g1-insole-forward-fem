"""One-time mesh and buffer setup for the native tactile.unified MuJoCo plugin."""
from pathlib import Path
import ctypes as ct
import itertools,json,os
import numpy as np
import cupy as cp
from scipy.spatial.transform import Rotation
from direct_setup import DeviceLU
ROOT=Path(__file__).resolve().parents[2]
P=ct.c_void_p

def _fr3_mg_enabled(pure_mesh):
    """The FR3 profile requests MG even when Host Pure IPC is selected."""
    if os.getenv('TACTILE_FR3_MG')!='1':
        return False
    parallel=os.getenv('DUAL_PAD','1')=='1' and os.getenv('TACTILE_SERIAL_PAD_SOLVES')!='1'
    # Long simultaneous runs with the conditional MG graphs raised CUDA
    # illegal-address errors. Use checked general LU on this path only.
    return not (pure_mesh and parallel) or os.getenv('TACTILE_EXPERIMENTAL_PARALLEL_MESH_MG')=='1'


class StepRejected(RuntimeError):
 def __init__(self,status,side,detail):
  super().__init__(detail)
  self.status=status
  self.side=side
  self.kind={6:'equilibrium',7:'budget',8:'budget',11:'overflow',12:'invalid_input'}.get(status,'solver')

def checked_step(lib,m,d):
 lib.tactile_checked_step.argtypes=[P,P,ct.POINTER(ct.c_int),ct.c_char_p,ct.c_int]
 side=ct.c_int(-1)
 message=ct.create_string_buffer(1024)
 rc=lib.tactile_checked_step(m._address,d._address,ct.byref(side),message,len(message))
 if rc:raise StepRejected(rc,side.value,message.value.decode())

def pointers(names):return [(s,P) for s in names.split()]
class Layout(ct.Structure):
    _fields_=[(k,ct.c_int) for k in 'np nt nf nface order kind'.split()]+[(k,ct.c_double) for k in ['eta','mu']]+pointers('id local tet free tri mat G V mu_el lam X rule area u prev pose prior shape compact rtet ev J rv ven field h sca at friction normals rout')+[('friction_eps_mm',ct.c_double)]+pointers('anchor_offset contact_nodes column_top')
class Tangent(ct.Structure):
    _fields_=pointers('ps ts fs g v mu lam q patch e j blocks')+[('nblocks',ct.c_int)]
class Linear(ct.Structure):
    _fields_=[('nfull',ct.c_int),('nnz',ct.c_int)]+pointers('order ip col face_free blocks values b direct_x comm trial gaps stats handle config data matrix xmat bmat')+[('analyzed',ct.c_int)]
class Hall(ct.Structure):
    _fields_=[('nt',ct.c_int)]+pointers('X tet grad volume rule sensors u locations moments scratch_self scratch_other out invalid ready')
def triangle_rule(n):
    weights={}
    for j in range(n):
        for k in range(n-j):
            tris=[[(j,k),(j+1,k),(j,k+1)]]
            if j+k+1<n:tris.append([(j+1,k),(j+1,k+1),(j,k+1)])
            for tri in tris:
                for key in tri:weights[key]=weights.get(key,0.)+1./(3*n*n)
    return np.array([[j/n,k/n,1-(j+k)/n,w] for (j,k),w in sorted(weights.items())])
def mesh_path(family,mode):
    if (family, mode) in (("fr3", "online"), ("g1", "Z4B")):
        profiles = json.loads((ROOT / "configs/default_runtime.json").read_text())
        return ROOT / profiles[family]["mesh"]
    if family == "fr3" and mode == "offline_high_precision":
        return ROOT / "profiles/compatibility/fr3/band_full_h0.5_z8f2.npz"
    raise ValueError(f"Unsupported production mesh {family}/{mode}")

class BoundPad:
    def _state_view(self, index):
        if self.history_query is None:
            return self.state_slots[index]
        query,address,side=self.history_query
        addr=query(address,side,index)
        return self.state_arrays[addr]

    q=property(lambda self:self._state_view(0))
    previous=property(lambda self:self._state_view(1))
    pose=property(lambda self:self._state_view(2))
    prior=property(lambda self:self._state_view(3))
    def __init__(self,lib,model,data,instance,family,mode,kind,pose,seed=None,compensate=False,subdiv=12,reference_mesh=None,bulk_E_MPa=None,sphere_radius_mm=None,calibration_center_xy=None,nominal_material=False,linear_solver="direct",box_search=None,object_geom_name=None,graph_pool=False,mesh_environment=None,box_edge_mm=None,experimental_prism_fbar=False,experimental_mesh=None,experimental_fbar_stab_alpha=0.0):
        if compensate and (family,mode)!=('fr3','online'):raise ValueError('FR3 h1.4 compensation only')
        if family=='g1' and kind=='box' and os.getenv('TACTILE_EXPERIMENTAL_G1_BOX')!='1':raise ValueError('G1 Box is experimental; only controlled rounded-step fixtures qualified, not whole-robot stair walking; set TACTILE_EXPERIMENTAL_G1_BOX=1 explicitly')
        if kind in ('hfield','heightfield'):raise ValueError('hfield target unsupported: triangulate a closed surface and select an mjGEOM_MESH target')
        supported={'fr3':('sphere','box','capsule','chain','cylinder','mesh'),'g1':('plane','sphere','box','mesh')}
        if kind not in supported.get(family,()):
            raise ValueError(f"Unsupported {family=} {kind=}. Select a supported target from {supported}.")
        self.stream=cp.cuda.Stream(non_blocking=True);self.memory=[]
        if reference_mesh is not None and (family!='g1' or kind not in ('plane','box','heightfield') or mode!='offline_reference'):
            raise ValueError('explicit reference meshes are for prescribed G1 analytic terrain trajectories')
        self.path=Path(reference_mesh) if reference_mesh is not None else mesh_path(family,mode)
        self.stepped_g1 = False
        if experimental_mesh is not None:
            if family!='g1' or kind not in ('plane','mesh') or reference_mesh is not None:
                raise ValueError('experimental connectivity requires G1 plane or static mesh')
            with np.load(self.path) as base, np.load(experimental_mesh) as candidate:
                if 'experimental_g1_version' in candidate:
                    if (Path(experimental_mesh).resolve().parent != self.path.resolve().parent/'candidates'
                            or int(candidate['experimental_g1_version']) != 1):
                        raise ValueError('unsupported experimental G1 geometry')
                    self.stepped_g1 = bool(candidate['stepped'])
                    nodes, cells = candidate['nodes'], candidate['cells']
                    if (model.plugin_statenum[instance] != 3*len(nodes)+13
                            or not np.isfinite(nodes).all() or cells.min()<0 or cells.max()>=len(nodes)
                            or not np.all(nodes[candidate['top'],2]==base['nodes'][base['top'][0,0],2])
                            or not np.array_equal(candidate['material'],(nodes[cells,2].min(1)>=base['nodes'][base['cells'][base['material']==1],2].min()))
                            or (seed is not None and np.shape(seed)!=nodes.shape)):
                        raise ValueError('inconsistent G1 geometry, state or material')
                else:
                    for name in ('nodes','fixed','material'):
                        if not np.array_equal(base[name],candidate[name]):
                            raise ValueError('experimental connectivity changed '+name)
            self.path=Path(experimental_mesh)
        z=np.load(self.path);fr=family=='fr3'
        if fr:
            X=z['xyz_mm'];T=z['tet'];fixed=z['fixed'];mat=z['mat']
            faces=np.concatenate([T[:,i] for i in itertools.combinations(range(4),3)])
            faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
        else:
            X=z['nodes'];T=z['cells'];mat=z['material'];fixed=np.zeros(len(X),bool);fixed[z['fixed']]=True;faces=z['top']
        self.omitted_xy_distance_mm=np.inf
        if calibration_center_xy is not None:
            if family!='g1' or kind!='sphere' or not sphere_radius_mm:raise ValueError('fixed calibration sphere required')
            xy=X[faces,:2];center=np.asarray(calibration_center_xy,dtype=float)
            dist=np.linalg.norm(np.maximum(np.maximum(xy.min(axis=1)-center,center-xy.max(axis=1)),0.),axis=1)
            use=dist<=sphere_radius_mm+4.+.005
            self.omitted_xy_distance_mm=float(dist[~use].min(initial=np.inf))
            faces=faces[use]
            if not len(faces):raise ValueError('no potential spherical contact faces')
        self.X=X;self.T=T;self.faces=faces;self.mat=mat;self.fixed=fixed;self.nf=nf=int(sum(~fixed))
        # Each pad's thickness line uses the same committed surface slip for its predictor.
        if fr:
            _,columns=np.unique(X[:,:2],axis=0,return_inverse=True)
            top=np.full(int(columns.max())+1,-1,dtype=np.int32)
            surface=np.unique(faces);top[columns[surface]]=surface
            if np.any(top<0):raise ValueError('missing surface node for a thickness column')
            column_top=top[columns]
        else:
            _,columns=np.unique(X[:,:2],axis=0,return_inverse=True)
            top=np.full(int(columns.max())+1,-1,dtype=np.int32)
            surface=np.unique(z['top']);top[columns[surface]]=surface
            if np.any(top<0):raise ValueError('incomplete G1 surface columns')
            column_top=top[columns]
        cells=T.reshape(-1,24);U=np.array([np.unique(c) for c in cells]);assert U.shape==(len(cells),8)
        local=np.array([np.searchsorted(u,c) for u,c in zip(U,cells)]).reshape(-1,4);npad=len(U)
        e=X[T[:,1:]]-X[T[:,:1]];g=np.linalg.inv(e).transpose(0,2,1);g=np.concatenate([-g.sum(1)[:,None,:],g],axis=1);V=np.linalg.det(e)/6;assert np.all(V>0)
        ids=np.full(len(X),-1,'i');ids[~fixed]=np.arange(nf);patch=ids[U]
        def keys(a):return a[:,:,None].astype('int64')*nf+a[:,None,:],(a[:,:,None]>=0)&(a[:,None,:]>=0)
        k,mask=keys(patch);uniq=np.unique(k[mask]);self.z={'ip':np.r_[0,np.bincount(uniq//nf,minlength=nf).cumsum()].astype('i'),'cols':(uniq%nf).astype('i')}
        def slots(a):
            k,v=keys(ids[a]);return np.where(v,np.searchsorted(uniq,k),-1).astype('i')
        sc=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient'] if compensate else 1.
        bulk_E=(.130 if fr else .1601) if bulk_E_MPa is None else float(bulk_E_MPa)
        if not np.isfinite(bulk_E) or bulk_E<=0:raise ValueError('invalid bulk material modulus')
        cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text())
        if nominal_material:
            mu=sc*np.where(mat,.330,bulk_E)/2.98;lam=49*mu
        else:
            if cal['c2_MPa']!=0.:raise ValueError('expected frozen Neo-Hookean material')
            if bulk_E_MPa is None:bulk_E=cal['bulk_E_MPa']
            nu=np.where(mat,cal['film_nu'],cal['bulk_nu'])
            mu=sc*np.where(mat,cal['film_E_MPa'],bulk_E)/(2*(1+nu))
            lam=2*mu*nu/(1-2*nu)
        kind_id={'sphere':0,'box':2,'plane':1,'capsule':4,'chain':5,'cylinder':3,'mesh':6}[kind]
        if kind=='mesh' and os.getenv('TACTILE_EXPERIMENTAL_MESH')!='1':
            raise ValueError('mesh backend is experimental until P1-P5 gates pass; set TACTILE_EXPERIMENTAL_MESH=1 only for validation')

        sphere=kind=='sphere'
        object_geom=model.geom(object_geom_name) if object_geom_name is not None else None
        if fr and kind in ('sphere','cylinder'):
            if object_geom is None:raise ValueError('specify the bound MuJoCo object geometry')
            # mjGEOM_SPHERE=2 and mjGEOM_CYLINDER=5.
            if int(np.asarray(object_geom.type).item())!={'sphere':2,'cylinder':5}[kind]:raise ValueError('FEM/MuJoCo geometry mismatch')
            if sphere:sphere_radius_mm=1000.*float(object_geom.size[0])
        if sphere and (sphere_radius_mm is None or not np.isfinite(sphere_radius_mm) or sphere_radius_mm<=0):raise ValueError('positive sphere radius required')
        geom=None
        if kind=='box':
            if object_geom is not None:
                if int(np.asarray(object_geom.type).item())!=6:raise ValueError('Box requires explicit mjGEOM_BOX target')
                geom=object_geom
            elif not fr:raise ValueError('G1 Box requires object_geom_name; no implicit dimensions')
            elif any(model.geom(i).name=='object_native' for i in range(model.ngeom)):geom=model.geom('object_native')
        box_half=(1000*np.asarray(geom.size)).tolist() if geom is not None else [6,2.5,10]
        shape={'sphere':[sphere_radius_mm,0,0,0,0,0],'box':[0,0,.5,*box_half],'plane':[0]*6,'capsule':[2.5,7.5,0,0,0,0],'chain':[],'cylinder':[],'mesh':[]}[kind]
        if kind=='cylinder':
            shape=[1000.*float(object_geom.size[0]),1000.*float(object_geom.size[1]),.5,0.,0.,0.]
        if kind=='chain':
            links=[model.geom(i) for i in range(model.ngeom) if model.geom(i).name.startswith('segment_')]
            if not 1<=len(links)<=24:raise ValueError('expected one capsule chain of up to 24 links')
            shape=[1000*links[0].size[0],1000*links[0].size[1],0,0,0,0,len(links)]
        if box_edge_mm is not None:
            if kind!='box' or not np.isfinite(box_edge_mm) or box_edge_mm<0:raise ValueError('nonnegative analytic box edge radius required')
            shape[2]=float(box_edge_mm)
        self.box_edge_mm=float(shape[2]) if kind=='box' else None
        self.mesh_diagnostic=None
        self.mesh_bodies=()
        if kind=='mesh' and os.getenv('TACTILE_MESH_PURE_IPC')=='1':
            graph_pool=False  # host Newton never captures the direct solver
        if kind=='mesh':
            lib.mj_getPluginConfig.argtypes=[P,ct.c_int,ct.c_char_p]
            lib.mj_getPluginConfig.restype=ct.c_char_p
            value=lib.mj_getPluginConfig(model._address,instance,b'meshes')
            if value:
                self.mesh_bodies=tuple(value.decode().split())
                if mesh_environment!='disabled' or os.getenv('TACTILE_MESH_PURE_IPC')!='1':
                    raise ValueError('multiple meshes require Pure IPC with native mesh contacts disabled')
                if not 2<=len(self.mesh_bodies)<=24 or object_geom_name!=self.mesh_bodies[0]:
                    raise ValueError('list 2..24 mesh geom names with target first')
                pose=np.r_[np.eye(3).ravel(),np.zeros(3)]
                for name in self.mesh_bodies:
                    item=model.geom(name)
                    if int(item.type.item())!=7:raise ValueError(f'{name} must be a mesh geom')
                    idx=int(item.dataid.item())
                    start=int(model.mesh_vertadr[idx])
                    points=model.mesh_vert[start:start+int(model.mesh_vertnum[idx])]
                    if not 1.<=1000.*float(np.max(np.ptp(points,axis=0)))<=500.:
                        raise ValueError(f'{name} mesh outside 1..500 mm')

            if object_geom is None or int(np.asarray(object_geom.type).item())!=7 or int(object_geom.dataid.item())<0:
                raise ValueError(f"Target {object_geom_name!r} requires mjGEOM_MESH with a named <asset><mesh> and valid geom_dataid")
            asset=int(object_geom.dataid.item())
            start=int(model.mesh_vertadr[asset])
            vertices=model.mesh_vert[start:start+int(model.mesh_vertnum[asset])]
            extent=1000.*float(np.ptp(vertices,axis=0).max())
            if not 1.<=extent<=500.:
                hint='possible metre coordinates: confirm --unit m' if extent<1 else 'possible micrometres or oversized scene: confirm --unit um or split the target'
                raise ValueError(f"Target {object_geom_name!r} compiled extent {extent:g} mm outside 1..500 mm; {hint}. Check MJCF mesh scale.")
            if not fr and not self.mesh_bodies and (family!='g1' or int(object_geom.bodyid.item())!=0 or mesh_environment!='disabled'):
                raise ValueError('G1 mesh requires a world-fixed target with native contact disabled')
            if not fr or (os.getenv('TACTILE_MESH_PURE_IPC')=='1' and os.getenv('TACTILE_PURE_RIGID_SEED','1')=='1'):
                heights=X[column_top,2]
                if (len(surface)!=len(top) or not np.isfinite(X).all() or np.any(heights<=0.) or
                    np.any(X[:,2]<0.) or np.any(X[:,2]>heights) or np.any(~fixed[X[:,2]==0.])):
                    raise ValueError('Mesh pose predictor requires one upper surface per XY column and fixed nodes along the basal plane at z=0 mm')
            policies={'disabled':0,'exact_convex':1,'convex_hull_proxy':2,'convex_decomposition':3}
            if mesh_environment not in policies:
                raise ValueError('explicit mesh_environment required: disabled / exact_convex / convex_hull_proxy / convex_decomposition')
            shape=np.zeros(6,dtype='d')
            if (os.getenv('TACTILE_MESH_EXACT_IPC')=='1' or os.getenv('TACTILE_MESH_PURE_IPC')=='1'):
                prepare=lib.prepare_mesh_target_with_topology
                prepare.argtypes=[P,P,ct.c_int,ct.c_int,ct.c_int,P,P]
                skin_topology=np.ascontiguousarray(faces,dtype=np.int32)
                rc=prepare(model._address,data._address,instance,len(faces),policies[mesh_environment],shape.ctypes.data,skin_topology.ctypes.data)
            else:
                lib.prepare_mesh_target.argtypes=[P,P,ct.c_int,ct.c_int,ct.c_int,P]
                rc=lib.prepare_mesh_target(model._address,data._address,instance,len(faces),policies[mesh_environment],shape.ctypes.data)
            if rc:
                buf=ct.create_string_buffer(2048)
                lib.mesh_target_error.argtypes=[P,ct.c_int,P,ct.c_int]
                lib.mesh_target_error(data._address,instance,buf,len(buf))
                raise ValueError(buf.value.decode())
            info=np.zeros(8,dtype='d')
            lib.mesh_target_info.argtypes=[P,ct.c_int,P]
            if lib.mesh_target_info(data._address,instance,info.ctypes.data):raise RuntimeError('mesh provenance query')
            self.mesh_diagnostic=dict(vertices=int(info[0]),triangles=int(info[1]),bvh_nodes=int(info[2]),
                                      build_ms=float(info[3]),volume_mm3=float(info[4]),environment_policy=mesh_environment,
                                      env_collision_proxy=mesh_environment in ('convex_hull_proxy','convex_decomposition'),
                                      decomposition_report_required=mesh_environment=='convex_decomposition',
                                      removed_degenerate=int(info[6]),repaired_faces=int(info[7]),
                                      geometry_source='mjModel compiled original triangles',mesh_scale_applied_twice=False,
                                      stage='experimental P2-P5 validation',pair_slots=8,face_candidate_capacity=min(256,int(info[1])),candidate_stride=int(info[1]),
                                      candidate_workspace_bytes=len(faces)*int(info[1])*4)
        base=triangle_rule(subdiv) if fr or sphere else np.c_[np.eye(3),np.ones(3)/3]
        order=8*len(base) if kind=='mesh' else 3*len(base)+2*(36+8)+3 if kind=='box' else len(base)*(3 if fr or sphere else 1);nq=order*len(faces);seed=np.ascontiguousarray(seed if seed is not None else np.zeros_like(X),dtype='d');pose=np.ascontiguousarray(pose,dtype='d')
        if kind=='chain':
            shape+= [0.]*(24*len(links)+nq+6*len(links))
        def mem(x):self.memory.append(x);return x
        def gpu(x,t='d'):return mem(cp.ascontiguousarray(cp.asarray(x,dtype=t)))
        def empty(shape,t='d'):return mem(cp.zeros(shape,dtype=t))
        def ptrs(*a):return [v.data.ptr for v in a]
        with self.stream:
            gid=gpu(patch,'i');loc=gpu(local,'i');tet=gpu(T,'i');free=gpu(np.flatnonzero(~fixed),'i');tri=gpu(faces,'i');material=gpu(mat,'i');Xdev=gpu(X);gd=gpu(g);vol=gpu(V);mu_d=gpu(mu);la_d=gpu(lam)
            br=gpu(base)
            if kind=='mesh':
                self.rule=gpu(np.broadcast_to(np.repeat(base,8,axis=0),(len(faces),order,4)))
            else:
                self.rule=empty((len(faces),order,4)) if fr or sphere or kind=='box' else gpu(np.broadcast_to(base,(len(faces),order,4)))
            ar=gpu(np.linalg.norm(np.cross(X[faces[:,1]]-X[faces[:,0]],X[faces[:,2]]-X[faces[:,0]]),axis=1)/2)
            self.history_query=None
            self.state_slots=(gpu(seed),gpu(seed.copy()),gpu(pose.copy()),gpu(pose.copy()))
            self.state_arrays={arr.data.ptr:arr for arr in self.state_slots}
            q=self.q
            work=[empty((nf,3)),empty((len(T),4,3)),empty(npad),empty(len(T)),empty((len(T),4,3)),empty(len(T)),empty((nq,3)),empty((nq,9)),empty((nq,3)),empty((nq,3)),empty((nq,3)),empty((nq,4)),empty((nf,3))]
            self.compact_state=work[0];self.elastic_outputs=(work[1],work[2],work[3])
            eta=bulk_E/(2*(1+(.49 if nominal_material else cal["bulk_nu"])))*.1/(2*np.pi*140)/model.opt.timestep
            layout=Layout(npad,len(T),nf,len(faces),order,kind_id,eta,.3,*ptrs(gid,loc,tet,free,tri,material,gd,vol,mu_d,la_d,Xdev,self.rule,ar,q,self.previous,self.pose,self.prior,gpu(shape),*work),.05,*ptrs(empty(X.shape),empty(len(X),'i'),gpu(column_top,'i')))
            ps,ts,fs=ss=[slots(node) for node in (U,T,faces)];blocks=empty((len(uniq),3,3),'f')
            tang=Tangent(*ptrs(gpu(ps,'i'),gpu(ts,'i'),gpu(fs,'i'),gpu(g,'f'),gpu(V,'f'),gpu(mu,'f'),gpu(lam,'f'),empty((nf,3),'f'),empty((npad,8,8,3,3),'f'),empty(npad,'f'),empty(len(T),'f'),blocks),len(uniq))
            self.block_matrix=blocks
            factor_mib=int(os.getenv("TACTILE_FACTOR_MIB","128"))
            if not 128<=factor_mib<=2048:raise ValueError("TACTILE_FACTOR_MIB must be in [128,2048]")
            self.lu=lu=DeviceLU(self,32,pool=False,mtype=0,mview=0,arena=(lib,factor_mib*1024**2) if graph_pool else None);b,x=lu.vec
            lin=Linear(len(X),len(lu.order),*ptrs(lu.order,lu.ip,lu.col,gpu(ids[faces],'i'),blocks,lu.values,b[0],x[0],q,empty(q.shape),empty(len(faces)),empty(4)),lu.h,lu.config,lu.data,lu.mat,x[1],b[1],0)
            # Read-only aliases for optional, untimed visualization capture.
            self.surface_vertex_ids=np.unique(faces)
            inverse_surface=np.full(len(X),-1,dtype=np.int32);inverse_surface[self.surface_vertex_ids]=np.arange(len(self.surface_vertex_ids))
            self.surface_triangles=inverse_surface[faces]
            self.surface_force_buffer=work[6]
            self.surface_gap_buffer=next(buf for buf in self.memory if buf.data.ptr==int(lin.gaps))
            self.surface_index_gpu=gpu(self.surface_vertex_ids,'i')
            wr=empty(6);self.stream.synchronize()
            lib.bind_pilot.argtypes=[P,P,ct.c_int,ct.POINTER(Layout),ct.POINTER(Tangent),ct.POINTER(Linear),P,ct.c_int,P,P,P,P]
            if lib.bind_pilot(model._address,data._address,instance,ct.byref(layout),ct.byref(tang),ct.byref(lin),br.data.ptr,len(br),wr.data.ptr,self.stream.ptr,seed.ctypes.data,pose.ctypes.data):
                buf=ct.create_string_buffer(2048)
                lib.mesh_target_error.argtypes=[P,ct.c_int,P,ct.c_int]
                lib.mesh_target_error(data._address,instance,buf,len(buf))
                raise ValueError(f"Binding {family}/{kind} to {object_geom_name!r}: {buf.value.decode() or 'check CUDA workspace capacity and solver configuration'}")
            self.mesh_pure_ipc=kind=='mesh' and os.getenv('TACTILE_MESH_PURE_IPC')=='1'
            self.verify_solver=self.mesh_pure_ipc or kind=='chain'
            self.surface_primitive_force_buffer=None
            if kind=='mesh' and (os.getenv('TACTILE_MESH_EXACT_IPC')=='1' or os.getenv('TACTILE_MESH_PURE_IPC')=='1'):
                lib.mesh_exact_face_force_pointer.argtypes=[P,ct.c_int]
                lib.mesh_exact_face_force_pointer.restype=ct.c_ulonglong
                ptr=int(lib.mesh_exact_face_force_pointer(data._address,instance))
                if not ptr:raise RuntimeError('missing bound exact IPC force output')
                owned=cp.cuda.UnownedMemory(ptr,len(faces)*9*8,data)
                self.surface_primitive_force_buffer=cp.ndarray((len(faces),3,3),dtype='d',memptr=cp.cuda.MemoryPointer(owned,0))
            self.lagged_factor=None
            if fr and os.getenv('TACTILE_LAG_SPD')=='1':
                symmetric_graph=bool(os.getenv('TACTILE_SYM_GCR'))
                sp_view=2 if symmetric_graph else 1
                self.lagged_factor=sp=DeviceLU(self,32,pool=False,mtype=3,mview=sp_view,
                                                arena=(lib,(factor_mib//2)*1024**2) if symmetric_graph else None)
                sb,sx=sp.vec
                tri_lu=Linear(len(X),len(sp.order),*ptrs(sp.order,sp.ip,sp.col,sp.transpose_order,blocks,sp.values,sb[0],sx[0],q,q,q,q),sp.h,sp.config,sp.data,sp.mat,sx[1],sb[1],0)
                lib.bind_lagged_cholesky.argtypes=[P,ct.c_int,ct.POINTER(Linear)]
                if lib.bind_lagged_cholesky(data._address,instance,ct.byref(tri_lu)):
                    raise RuntimeError('symmetric lagged solver binding failed')
            if os.getenv('TACTILE_NODE_GATHER','1')=='1':
                def incidence(index):
                    flat=ids[index].ravel()
                    valid=np.flatnonzero(flat>=0)
                    corners=valid[np.argsort(flat[valid],kind='stable')]
                    offsets=np.r_[0,np.cumsum(np.bincount(flat[valid],minlength=nf))]
                    return gpu(offsets,'i'),gpu(corners,'i')
                surf,which=np.unique(faces,return_inverse=True)
                element_map=incidence(T)
                face_map=incidence(faces)
                use_plane=kind=='plane' and os.getenv('TACTILE_PLANE_VERTICES','1')=='1'
                vertices=gpu(surf,'i') if use_plane else None
                inverse=gpu(which.ravel(),'i') if use_plane else None
                sample=empty((len(surf),28),'f') if use_plane else None
                lib.bind_node_incidence.argtypes=[P,ct.c_int,P,P,P,P,ct.c_int,P,P,P]
                rc=lib.bind_node_incidence(data._address,instance,*ptrs(*element_map,*face_map),
                       len(surf) if use_plane else 0,*(v.data.ptr if v is not None else None for v in (vertices,inverse,sample)))
                if rc:raise RuntimeError('invalid surface or volume incidence')
                if use_plane and os.getenv('TACTILE_PLANE_DUAL')=='1':
                    free_index=np.full(nf,-1,dtype=np.int32)
                    live=ids[surf]>=0
                    free_index[ids[surf[live]]]=np.flatnonzero(live)
                    block_index=np.where(uniq//nf==uniq%nf,free_index[uniq%nf],-1)
                    # Vertex quadrature assigns one third of each reference triangle.
                    areas=np.linalg.norm(np.cross(X[faces[:,1]]-X[faces[:,0]],X[faces[:,2]]-X[faces[:,0]]),axis=1)/6
                    dual=np.bincount(which.ravel(),weights=np.repeat(areas,3),minlength=len(surf))
                    lib.bind_plane_dual_areas.argtypes=[P,ct.c_int,P,P,P]
                    if lib.bind_plane_dual_areas(data._address,instance,*ptrs(gpu(free_index,'i'),gpu(block_index,'i'),gpu(dual,'f'))):
                        raise RuntimeError('invalid plane dual areas')
                if fr and kind!='mesh' and os.getenv('TACTILE_SAMPLE32')=='1':
                    if os.getenv('TACTILE_FACE_REDUCTION32')=='1':
                        lib.bind_face_reduction32.argtypes=[P,ct.c_int,P]
                        if lib.bind_face_reduction32(data._address,instance,empty((len(faces),3,3),'f').data.ptr):
                            raise RuntimeError('face reduction buffer binding')
                    lib.bind_sample32.argtypes=[P,ct.c_int,P,P]
                    nsite=len(faces)*layout.order
                    if lib.bind_sample32(data._address,instance,*ptrs(empty((nsite,3),'f'),empty((nsite,9),'f'))):
                        raise RuntimeError('FP32 sample storage binding failed')
            allslots=np.concatenate([v.ravel() for v in ss]);valid=np.flatnonzero(allslots>=0);indices=valid[np.argsort(allslots[valid],kind='stable')];offset=np.r_[0,np.cumsum(np.bincount(allslots[valid],minlength=len(uniq)))]
            if experimental_fbar_stab_alpha != 0.0:
                alpha = float(experimental_fbar_stab_alpha)
                if (family!='g1' or kind not in ('plane','mesh') or experimental_prism_fbar
                        or not np.isfinite(alpha) or alpha <= 0):
                    raise ValueError('expected G1 six-tet macros and positive finite alpha')
                lib.bind_fbar_stab.argtypes=[P,ct.c_int,ct.c_double]
                if lib.bind_fbar_stab(data._address,instance,alpha):
                    raise RuntimeError('F-bar stabilization binding')
            if experimental_prism_fbar:
                if family!='g1' or kind not in ('plane','mesh'):
                    raise ValueError('prism F-bar requires a G1 plane or static mesh')
                for prism in T.reshape(-1,12):
                    if len(np.unique(prism))!=6:
                        raise ValueError('expected contiguous three-tet prisms')
                lib.bind_prism_fbar.argtypes=[P,ct.c_int]
                if lib.bind_prism_fbar(data._address,instance):
                    raise RuntimeError('prism F-bar binding')
            lib.bind_ordered.argtypes=[P,ct.c_int,P,P,P,P]
            if lib.bind_ordered(data._address,instance,*ptrs(gpu(offset,'i'),gpu(indices,'i'),empty((len(T),144),'f'),empty((len(faces),81),'f'))):
                raise RuntimeError('ordered solver binding failed')
            law=np.load(ROOT/'profiles/g1/chips.npy') if not fr else None
            chips=np.array([[i,j,.5] for j in (-6.,0.,6.) for i in (-6.,0.,6.)]) if fr else law[:,:3]
            source=json.loads((ROOT/'configs'/('fr3_v11_sensor_cal.json' if fr else 'g1_insole_sensor_cal.json')).read_text())
            if fr:
                br=source['Br_eff_T']; phase=np.deg2rad(source['phase_deg'])
                amps=[br*np.cos(phase),br*np.sin(phase),-br*np.sin(phase),br*np.cos(phase),0,0]
                period,yaw,polar=source['pitch_mm'],0.,0
                chips[:,2]=source['chip_height_mm']
            else:
                if source['chip_gain_phase_enabled'] or source['overall_enabled'] or source['harmonics']!=[1] or not np.array_equal(source['global_mix'],np.eye(3)):raise ValueError('invalid G1 acceptance profile')
                period,yaw,polar=source['period_mm'],np.deg2rad(source['angle_deg']),int(source['transport']=='R')
                amps=source['source'];chips=chips.copy();chips[:,2]=source['chip_z_mm']
            self.polar_rotation='R' if polar else 'F'
            if len(amps)!=6:raise ValueError('expected six source coefficients')
            lib.bind_film_source.argtypes=[P,ct.c_int,ct.c_float,ct.c_float,ct.POINTER(ct.c_float),ct.c_int]
            if lib.bind_film_source(data._address,instance,period,yaw,(ct.c_float*6)(*amps),polar):raise RuntimeError('film source binding')
            if not fr:
                axes=Rotation.from_quat(law[:,[4,5,6,3]]).as_matrix().transpose(0,2,1)*law[:,7:10,None];axes=np.ascontiguousarray(np.asarray(source['reported_axes_from_package'])@axes)
                lib.bind_chip_axes.argtypes=[P,ct.c_int,P,ct.c_int];assert lib.bind_chip_axes(data._address,instance,axes.ctypes.data,len(chips))==0
            idx=mat==1;nt=int(sum(idx));n=14*nt;nb=(n+127)//128;self.ready=cp.cuda.Event()
            hv=Hall(nt,*ptrs(gpu(X,'f'),gpu(T[idx],'i'),gpu(g[idx],'f'),gpu(V[idx],'f'),gpu(np.load(ROOT/'profiles/tetra14.npy'),'f'),gpu(chips,'f'),empty(X.shape,'f'),empty((n,3),'f'),empty((n,3),'f'),empty((len(chips),nb,3),'f'),empty((len(chips),nb,3),'f'),empty((len(chips),3),'f'),empty(1,'i')),self.ready.ptr)
            self.hall_locations,self.hall_chips = (
                next(v for v in self.memory if v.data.ptr==ptr) for ptr in (hv.locations,hv.sensors))
            lib.bind_hall.argtypes=[P,ct.c_int,ct.POINTER(Hall)];assert lib.bind_hall(data._address,instance,ct.byref(hv))==0
            if not fr and not sphere and os.getenv('TACTILE_HALL_40MM')=='1':
                rule=np.load(ROOT/'profiles/tetra14.npy')[:,:4]
                points=np.einsum('qa,eaj->eqj',rule,X[T[idx]]).reshape(-1,3)
                # Bin references in 8 mm squares; the final true 3-D radius is checked on-device.
                _,labels=np.unique(np.floor(points[:,:2]/8).astype('i'),axis=0,return_inverse=True)
                permutation=np.argsort(labels,kind='stable')
                edges=np.r_[0,np.flatnonzero(np.diff(labels[permutation]))+1,len(points)]
                starts=[];lengths=[];neighbors=[];indptr=[0]
                for a,bx in zip(edges,edges[1:]):
                    for first in range(a,bx,128):
                        last=min(first+128,bx);coords=points[permutation[first:last]]
                        distance=np.maximum(0,np.maximum(coords.min(0)-chips,chips-coords.max(0)))
                        selected=np.flatnonzero((distance**2).sum(1)<=(40.0001)**2)
                        starts.append(first);lengths.append(last-first);neighbors.extend(selected);indptr.append(len(neighbors))
                lib.bind_local_hall.argtypes=[P,ct.c_int,ct.c_int]+[P]*8
                args=ptrs(*(gpu(v,'i') for v in (permutation,starts,lengths,indptr,neighbors)),
                          empty((n,3),'f'),empty((n,3),'f'),empty((len(chips),3),'f'))
                if lib.bind_local_hall(data._address,instance,len(starts),*args):raise RuntimeError('local Hall geometry')
                if os.getenv('TACTILE_ORDERED_HALL','1')=='1':
                    entries=np.argsort(neighbors,kind='stable')
                    offsets=np.r_[0,np.bincount(neighbors,minlength=len(chips)).cumsum()]
                    lib.bind_ordered_hall.argtypes=[P,ct.c_int,P,P,P]
                    if lib.bind_ordered_hall(data._address,instance,*ptrs(empty((len(entries),3),'f'),gpu(offsets,'i'),gpu(entries,'i'))):
                        raise RuntimeError('invalid Hall tile incidence')
            self.stream.synchronize()
        if box_search is not None:
            if family not in ('fr3','g1') or kind!='box':raise ValueError('box search requires an analytic box pad')
            moving,cache,pruning=box_search
            lib.set_box_search_options.argtypes=[P,ct.c_int,ct.c_int,ct.c_int,ct.c_int]
            if lib.set_box_search_options(data._address,instance,moving,cache,pruning):raise RuntimeError('box search binding')
        if (linear_solver=="g1_mg4" and family=="g1" and kind in ("plane","box","mesh")) or (family=="fr3" and _fr3_mg_enabled(self.mesh_pure_ipc)):
            from g1_mg.binding import bind
            self.graph_info=bind(lib,data,self,instance,kind=kind)
        elif linear_solver!="direct":
            raise ValueError(f"Unsupported linear solver {linear_solver!r} for {family}/{kind}. Use direct, or select g1_mg4 for a G1 plane, box or static mesh.")

class NativePair:
    """Keep mjData and both sets of workspace allocations alive for the callback lifetime."""
    def paired_metrics(self):
        """Reusable CUDA workspace, pinned host result and one host wait for both pads."""
        if not hasattr(self,'_metrics'):
            stride=max(len(p.T) for p in self.pads)+3*128
            fn=self.lib.tactile_pair_metrics
            fn.argtypes=[P,P,P,P,P,ct.c_size_t,P,P]
            self._metrics=(fn,cp.empty(2*stride+6,dtype='d'),stride,
                           np.frombuffer(cp.cuda.alloc_pinned_memory(48),dtype='d',count=6).reshape(2,3),
                           cp.cuda.Event(disable_timing=True),
                           np.empty((2,12)),np.empty((2,4),'i'),np.empty((2,2),'i'))
        fn,work,stride,out,event,v,counts,exits=self._metrics
        rc=fn(self.data._address,v.ctypes.data,counts.ctypes.data,exits.ctypes.data,
              work.data.ptr,stride,out.ctypes.data,event.ptr)
        if rc or not np.isfinite(out).all():
            raise RuntimeError(f'paired CUDA diagnostics failed ({rc})')
        return v,counts,exits,dict(min_J_fp64=out[:,0].tolist(),max_J=out[:,1].tolist(),
                                    macro_ratio_max=out[:,2].tolist())

    def jacobian_extrema(self):
        """FP64 readback on committed states. Never used by Newton or validity gates."""
        read = self.lib.pilot_jacobian_extrema
        read.argtypes = [P,ct.c_int,P,ct.c_size_t,P]
        out = np.empty((len(self.pads),3))
        for i,pad in enumerate(self.pads):
            if not hasattr(pad,'jacobian_workspace'):
                pad.jacobian_workspace = cp.empty(len(pad.T)+3*128,dtype='d')
            buf = pad.jacobian_workspace
            if read(self.data._address,i,buf.data.ptr,buf.size,out[i].ctypes.data):
                raise RuntimeError('failed to read Jacobian diagnostics')
        return dict(min_J_fp64=out[:,0].tolist(),max_J=out[:,1].tolist(),
                    macro_ratio_max=out[:,2].tolist())

    def __init__(self,lib,model,data,**profile):
        self.lib=lib
        self.model=model
        self.data=data
        self.pads=[]
        if profile.get('kind')=='auto':
            name=profile.get('object_geom_name')
            if name is None:
                lib.mj_getPluginConfig.argtypes=[P,ct.c_int,ct.c_char_p]
                lib.mj_getPluginConfig.restype=ct.c_char_p
                value=lib.mj_getPluginConfig(model._address,0,b'target')
                if not value:raise ValueError("Set the tactile plugin's target config to a named MuJoCo geom, or pass object_geom_name explicitly.")
                name=value.decode();profile['object_geom_name']=name
            try:geom=model.geom(name)
            except KeyError as error:
                raise ValueError(f"Target geom {name!r} is missing from the MuJoCo model. Set object_geom_name to an existing geom name.") from error
            kinds={0:'plane',2:'sphere',3:'capsule',5:'cylinder',6:'box',7:'mesh'}
            kind=kinds.get(int(np.asarray(geom.type).item()))
            if kind is None:raise ValueError(f'Target {name!r} has unsupported geom type {geom.type.item()} (hfield/ellipsoid unsupported). Export a closed triangle mesh and bind mjGEOM_MESH.')
            profile['kind']=kind
        options=profile.pop("solver_options",None)
        if options:
            for key,value in options.get("backend_environment",{}).items():
                os.environ.setdefault(key,str(value))
        if options and profile.get('family')=='fr3' and profile.get('mode')=='online':
            order=options.get('surface_subdiv_by_kind',{}).get(profile.get('kind'))
            if order is not None:
                profile.setdefault('subdiv',int(order))
        self.resident=profile.pop("resident",options is not None)
        if options is not None and profile.get('linear_solver','direct')=='direct':
            profile.setdefault('graph_pool',True)
        if model.nplugin!=2 or model.plugin[0]!=model.plugin[1]:raise ValueError('expected a pair of the same tactile.unified plugin')
        targets=profile.pop('target_geoms',None)
        if targets is not None and len(targets)!=2:raise ValueError('one target geom per pad required')
        seeds=profile.pop('seeds')
        try:
            for i,(pose,seed) in enumerate(seeds):
                if targets is not None:profile['object_geom_name']=targets[i]
                self.pads.append(BoundPad(lib,model,data,i,pose=pose,seed=seed,**profile))
            if len(self.pads)!=2:raise ValueError('two starting states required')
            lib.set_tactile_residency.argtypes=[P,P,ct.c_int,ct.c_int]
            lib.tactile_velocity_snapshot.argtypes=[P,ct.c_int,ct.c_int,P,P,ct.c_int]
            lib.prepare_tactile_snapshot.argtypes=[P,P,ct.c_int]
            lib.restore_tactile_snapshot.argtypes=[P,ct.c_int]
            lib.tactile_field_snapshot.argtypes=[P,ct.c_int,ct.c_int,P,P]
            if self.resident:
                for side in range(2):
                    if lib.set_tactile_residency(model._address,data._address,side,1):
                        raise RuntimeError('resident pad initialization failed')
                    if os.getenv('TACTILE_HISTORY_RING')=='1':
                        lib.enable_history_ring.argtypes=[P,ct.c_int]
                        if lib.enable_history_ring(data._address,side):
                            raise RuntimeError('resident history ring setup failed')
                        lib.pad_history_view.argtypes=[P,ct.c_int,ct.c_int]
                        lib.pad_history_view.restype=P
                        self.pads[side].history_query=(lib.pad_history_view,data._address,side)
            if options is not None:
                self.configure_solver(options,profile['kind'])
                if profile['family']=='fr3' and os.getenv('TACTILE_PAIRED_GCR')=='1':
                    self.bind_block_pair()
        except BaseException:
            self.close()
            raise
    def bind_block_pair(self):
        from types import SimpleNamespace
        a,b=self.pads
        if not all(p.lagged_factor for p in self.pads):
            raise ValueError('paired solve needs physical SPD preconditioners')
        if not all(np.array_equal(a.z[key],b.z[key]) for key in ('ip','cols')):
            raise ValueError('incompatible finger sparsity')
        ip,col=a.z['ip'],a.z['cols']
        pattern=SimpleNamespace(nf=2*a.nf,z={'ip':np.r_[ip,ip[1:]+len(col)].astype('i'),
                                             'cols':np.r_[col,col+a.nf].astype('i')})
        with a.stream:
            self.batch_lu=lu=DeviceLU(pattern,mtype=3,mview=2,arena=(self.lib,192*1024**2))
            if a.verify_solver or b.verify_solver:
                self.lib.tactile_deterministic_solver.argtypes=[P]
                if self.lib.tactile_deterministic_solver(lu.config):
                    raise RuntimeError('deterministic pair solver configuration failed')
            # Allocate cuDSS numeric work outside the online captured graph.
            nn=pattern.nf*3
            diagonal=lu.ip[:-1]
            lu.values.fill(0);lu.values[diagonal]=1.;lu.vec[0][0].fill(0)
            for phase in (3,4,1008):lu.phase(phase,lu.vec)
            a.stream.synchronize()
        rhs,x=lu.vec; mat=Linear(nfull=nn,nnz=len(lu.order),values=lu.values.data.ptr,b=rhs[0].data.ptr,
                                direct_x=x[0].data.ptr,handle=lu.h,config=lu.config,data=lu.data,matrix=lu.mat,
                                xmat=x[1],bmat=rhs[1],analyzed=1)
        self.lib.bind_finger_block_diagonal.argtypes=[P,ct.POINTER(Linear)]
        if self.lib.bind_finger_block_diagonal(self.data._address,ct.byref(mat)):
            raise RuntimeError('paired sparse system binding failed')

    def configure_solver(self,options,kind):
        """Bind the same runtime controls used by the measured unified plugin."""
        lib=self.lib
        lib.configure_online_physics.argtypes=[P,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,ct.c_int]
        for name in ('configure_lean_output','set_compact_features','set_cached_lu_krylov','configure_newton_graph','set_plane_search_merit'):
            getattr(lib,name).argtypes=[P,ct.c_int,ct.c_int]
        for side in (0,1):
            addr=self.data._address
            if lib.configure_online_physics(addr,side,options['dh_mm'],options['max_N'],options['seed'],
                                            options['ccd'],options['fp32']):
                raise RuntimeError('online physics configuration failed')
            if kind=='box' and lib.set_compact_features(addr,side,options['compact_features']):
                raise RuntimeError('feature list setup failed')
            if kind=='plane' and lib.set_plane_search_merit(addr,side,options['merit']):
                raise RuntimeError('plane merit setup failed')
            if options['cached_lu'] and lib.set_cached_lu_krylov(addr,side,1):
                raise RuntimeError('LU preconditioner setup failed')
            lib.configure_lean_output(addr,side,int(options.get('lean_output',True)))
            if lib.configure_newton_graph(addr,side,options['graph']):
                raise RuntimeError('Newton graph configuration failed')
            if os.getenv('TACTILE_WARM_FR3')=='1' and kind in ('box','chain') and options['graph']:
                if kind=='chain':
                    lib.set_chain_search_options.argtypes=[P,ct.c_int,ct.c_int]
                    if lib.set_chain_search_options(addr,side,int(os.getenv('CHAIN_CERT','0'))):raise RuntimeError('chain geometry setup')
                lib.prewarm_finger_graph.argtypes=[P,P,ct.c_int]
                if lib.prewarm_finger_graph(self.model._address,addr,side):raise RuntimeError('FR3 graph prewarm failed')

    def mesh_body_wrenches(self, side):
        """Pad-frame force (N) and moment about its PCB origin (N m) by mesh geom."""
        names=self.pads[side].mesh_bodies
        if not names:raise ValueError('no independent meshes bound')
        out=np.empty((len(names),6),dtype='d')
        fn=self.lib.mesh_body_wrenches
        fn.argtypes=[P,ct.c_int,ct.c_int,P]
        if fn(self.data._address,side,len(names),out.ctypes.data):
            raise RuntimeError('no multi-mesh wrench available')
        return dict(zip(names,out))

    def get_state(self):
        """Serialize committed MuJoCo/FEM state and held asynchronous sensor samples."""
        import mujoco as mj
        state=np.empty(mj.mj_stateSize(self.model,mj.mjtState.mjSTATE_INTEGRATION))
        samples=[]
        for i in range(2):
            if self.lib.prepare_tactile_snapshot(self.model._address,self.data._address,i):
                raise RuntimeError('GPU snapshot download failed')
            info=np.zeros(2,'i')
            field=np.zeros(int(self.model.sensor_dim[self.model.sensor_plugin==i][0])-6)
            if self.lib.tactile_field_snapshot(self.data._address,i,0,info.ctypes.data,field.ctypes.data):
                raise RuntimeError('sensor snapshot failed')
            valid=np.zeros(1,'i')
            velocity=np.empty(self.pads[i].q.size,dtype='d')
            if self.lib.tactile_velocity_snapshot(self.data._address,i,0,valid.ctypes.data,velocity.ctypes.data,velocity.size):
                raise RuntimeError('velocity snapshot failed')
            samples.append((info,field,velocity if valid[0] else None))
        mj.mj_getState(self.model,self.data,state,mj.mjtState.mjSTATE_INTEGRATION)
        return state,samples

    def set_state(self,snapshot):
        import mujoco as mj
        state,samples=snapshot
        if state.size!=mj.mj_stateSize(self.model,mj.mjtState.mjSTATE_INTEGRATION) or len(samples)!=2:
            raise ValueError('incompatible state size')
        for i,sample in enumerate(samples):
            info,field=sample[:2]
            if info.shape!=(2,) or info.dtype!=np.int32 or field.shape!=(int(self.model.sensor_dim[self.model.sensor_plugin==i][0])-6,) or field.dtype!=np.float64:
                raise ValueError('incompatible sensor snapshot')
        mj.mj_setState(self.model,self.data,state,mj.mjtState.mjSTATE_INTEGRATION)
        for i,sample in enumerate(samples):
            info,field=sample[:2]
            if self.lib.restore_tactile_snapshot(self.data._address,i) or self.lib.tactile_field_snapshot(self.data._address,i,1,info.ctypes.data,field.ctypes.data):
                raise RuntimeError('snapshot restoration failed')
            velocity=sample[2] if len(sample)>2 else None
            if velocity is not None:
                velocity=np.ascontiguousarray(velocity,dtype='d')
                if velocity.shape!=(self.pads[i].q.size,):raise ValueError('incompatible velocity history')
                valid=np.ones(1,'i')
                if self.lib.tactile_velocity_snapshot(self.data._address,i,1,valid.ctypes.data,velocity.ctypes.data,velocity.size):
                    raise RuntimeError('velocity history restore failed')

    def close(self):
        self.lib.unbind_pad.argtypes=[P,ct.c_int]
        for i,pad in enumerate(self.pads):
            if self.lib.unbind_pad(self.data._address,i):raise RuntimeError('device synchronization on close failed')
            if pad.lagged_factor:pad.lagged_factor.close()
            pad.lu.close()
        if getattr(self,"batch_lu",None):self.batch_lu.close();self.batch_lu=None
        self.pads.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
