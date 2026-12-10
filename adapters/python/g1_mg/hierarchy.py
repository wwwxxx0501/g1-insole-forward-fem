"""Four-level preconditioner. Boundary slave nodes retain the geometric convex hull."""
import os
import numpy as np
import cupy as cp
from scipy import sparse
from scipy.spatial import Delaunay,ConvexHull,cKDTree
def expand(matrix, rows):
    lengths = np.diff(matrix.indptr)[rows]
    row = np.repeat(np.arange(len(rows)), lengths)
    starts = matrix.indptr[rows] - np.r_[0, np.cumsum(lengths)[:-1]]
    entries = np.repeat(starts, lengths) + np.arange(len(row))
    return row, matrix.indices[entries], matrix.data[entries]

from cupyx.scipy.sparse import csr_matrix
def contraction(r,c,nc,src,w,raw):
 key=r.astype(np.int64)*nc+c;order=np.argsort(key,kind='stable');k=key[order];ip=np.r_[0,np.flatnonzero(np.diff(k))+1,len(k)].astype('i');keys=k[ip[:-1]]
 args=tuple(cp.asarray(a) for a in [ip,src[order].astype('i'),w[order].astype('f')]);n=len(keys);y=cp.empty((n,3,3),'f');fn=raw('wave2/mg_fast.cu','contract9')
 def apply(x):fn(((n+127)//128,),(128,),(np.int32(n),*args,x,y));return y
 return keys,args,apply
def interpolate(X,bottom,pitch,last,cap,fr3=False):
 xy=X[:len(bottom),:2];nc=len(xy);levels=len(X)//nc;hull=ConvexHull(xy).vertices
 axis=[np.arange(np.floor(t.min()/pitch)*pitch,t.max()+pitch,pitch) for t in xy.T]
 grid=np.stack(np.meshgrid(*axis,indexing='ij'),-1).reshape(-1,2);d,ix=cKDTree(xy).query(grid);picks=np.unique(np.r_[ix[d<=.56*pitch],hull])
 nested=fr3 and os.getenv('TACTILE_FR3_NESTED')=='1'
 if nested:
    # Preserve the actual nonuniform coordinates and coarsen each axis 2:1.
    axes=[np.unique(xy[:,j]) for j in (0,1)]
    selected_axes=[np.unique(np.r_[axis[::2],axis[-1]]) for axis in axes]
    picks=np.flatnonzero(np.isin(xy[:,0],selected_axes[0]) & np.isin(xy[:,1],selected_axes[1]))
    if not len(picks):raise ValueError('empty nested FR3 coarse plane')
 if last and not nested:
    # Keep the curved polygon. Boundary values between master columns are tied by arc length.
    seg=np.linalg.norm(xy[hull]-np.roll(xy[hull],-1,axis=0),axis=1);arc=np.r_[0,np.cumsum(seg)]
    jp=np.unique(np.searchsorted(arc, np.arange(0,cap//2)*arc[-1]/(cap//2))).clip(0,len(hull)-1)
    bd=hull[jp];selected=list(bd)
    interior=np.setdiff1d(np.arange(nc),hull)
    dist=cKDTree(xy[selected]).query(xy[interior])[0]
    while len(selected)<cap:
        k=int(np.argmax(dist));a=interior[k];selected.append(a);dist=np.minimum(dist,np.linalg.norm(xy[interior]-xy[a],axis=1))
    masters=np.asarray(selected);picks=np.unique(np.r_[masters,hull])
 pts=xy[picks];tri=Delaunay(pts);simp=tri.find_simplex(xy,tol=1e-10);assert min(simp)>=0
 uv=np.einsum('nij,nj->ni',tri.transform[simp,:2],xy-tri.transform[simp,2]);w=np.column_stack((uv,1-uv.sum(1)));w[abs(w)<1e-11]=0
 A=sparse.coo_matrix((w.ravel(),(np.repeat(np.arange(nc),3),tri.simplices[simp].ravel())),shape=(nc,len(picks))).tocsr();A.eliminate_zeros()
 geometric_error=float(np.max(abs(A@pts-xy)));ties=0
 if last and not nested:
    rows=[];cols=[];weights=[];lookup={j:i for i,j in enumerate(masters)};hix={j:i for i,j in enumerate(hull)}
    for row,i in enumerate(picks):
        if i in lookup:rows.append(row);cols.append(lookup[i]);weights.append(1.);continue
        at=hix[i];a=np.searchsorted(jp,at)-1;b=(a+1)%len(jp);span=(arc[jp[b]]-arc[jp[a]])%arc[-1];frac=((arc[at]-arc[jp[a]])%arc[-1])/span
        rows+= [row,row];cols+=[a,b];weights += [1-frac,frac];ties+=1
    A=A@sparse.csr_matrix((weights,(rows,cols)),shape=(len(picks),cap));picks=masters
 heights=[7.4] if last else [3.5,7.,7.4];zv=np.vstack([bottom]+[np.full(nc,h) for h in heights])
 zs=X[:,2].reshape(levels,nc)
 P0=sparse.bmat([[sparse.diags(np.maximum(0,np.minimum((z-zv[j-1])/(zv[j]-zv[j-1]),(zv[j+1]-z)/(zv[j+1]-zv[j]) if j<len(heights) else 1)))@A for j in range(1,len(heights)+1)] for z in zs],format='csr',dtype='f');P0.eliminate_zeros()
 co=np.vstack([np.column_stack((xy[picks],np.full(len(picks),h))) for h in heights])
 if last and fr3:
    # Geometric hull ties may introduce linearly dependent coarse basis
    # functions. Drop only dependent columns once, before GPU capture.
    from scipy.linalg import qr
    _,r,pivot=qr(P0.toarray(),mode='economic',pivoting=True)
    diagonal=np.abs(np.diag(r))
    rank=int(np.count_nonzero(diagonal>max(P0.shape)*np.finfo(np.float32).eps*diagonal.max(initial=0.)))
    if rank==0:raise ValueError('empty coarse space')
    if rank<P0.shape[1]:
        keep=np.sort(pivot[:rank])
        P0=P0[:,keep].tocsr();co=co[keep];picks=picks[keep]
 return P0,co,bottom[picks],dict(columns=len(picks),free_dof=3*len(co),hull_vertices=len(hull),dependent_boundary_columns=ties,outside_nearest=int((simp<0).sum()),hull_geometry_error_mm=geometric_error)
class Tree:
 def __init__(self,X,bot,ip,col,K,pitches,cap,guard,desc,raw,fr3=False):
    
    self.fused=os.getenv('TACTILE_MG_FUSED')=='1'
    self.raw=raw
    self.cycle_tally=None; self.color_groups=[]; self.contact_scale=None;self.contact_transform=None
    if self.fused:
        self.residual_op=raw('mg.cu','res_spmv');self.prolong_op=raw('mg.cu','prolong_add')
        self.smooth_op=raw('mg.cu','smooth_update')
    self.K=K;self.child=None;self.bad=guard;self.ip=cp.asarray(ip);self.col=cp.asarray(col);self.n=len(X)*3
    self.tf=raw('mg.cu','transfer3');self.sp=raw('mg.cu','warp_bmv');self.fac=raw('wave2/linear.cu','block_lu');self.apply=raw('wave2/linear.cu','apply_lu');self.invfn=raw('mg.cu','colinverse');self.smooth=raw('mg.cu','colmv')
    nr=len(X);row=np.repeat(np.arange(nr),np.diff(ip));k=row*nr+col
    if pitches:
        nc=len(bot);columns=np.arange(nr).reshape(-1,nc).T.copy()
        P0,co,bo,info=interpolate(X,bot,pitches[0],len(pitches)==1,cap,fr3);desc.append(info);nn=len(co);s,j,w=expand(P0,col);key,_,self.R=contraction(row[s],j,nn,s,w,raw);s,j,w=expand(P0,key//nn);keys,_,self.L=contraction(j,key[s]%nn,nn,s,w,raw)
        self.P=csr_matrix(P0);self.T=csr_matrix(P0.T.tocsr());self.child=Tree(co,bo,np.r_[0,np.bincount(keys//nn,minlength=nn).cumsum()].astype('i'),(keys%nn).astype('i'),cp.empty((len(keys),3,3),'f'),pitches[1:],cap,guard,desc,raw,fr3)
    else:columns=np.arange(nr)[None,:]
    self.nb=len(columns);self.d=3*columns.shape[1];pos=columns[:,:,None]*nr+columns[:,None,:];slot=np.minimum(np.searchsorted(k,pos),len(k)-1);self.slots=cp.asarray(np.where(k[slot]==pos,slot,-1).astype('i'))
    self.ids=cp.asarray((columns[:,:,None]*3+np.arange(3)).astype('i'));self.A=cp.empty((self.nb,self.d,self.d),'f');self.piv=cp.empty((self.nb,self.d),'i');self.inv=cp.empty_like(self.A)
    assert self.d**2*4<=99*1024;self.odd=True;self.cf=raw('wave2/coarse_odd.cu','coarse_odd') if self.odd else raw('wave2/mg_fast.cu','coarse_lu');self.cs=raw('wave2/mg_fast.cu','fast_back');self.cs.max_dynamic_shared_size_bytes=96*1024;self.ci=raw('wave2/mg_fast.cu','column_inverse');self.cf.max_dynamic_shared_size_bytes=96*1024
    self.half_enabled = self.child is not None and os.environ.get("TACTILE_MG_HALF") == "1"
    if self.half_enabled:
        self.packed=cp.empty(self.inv.shape,dtype=cp.float16)
        self.row_scale=cp.empty(self.n,dtype=cp.float32)
        if self.fused:
            self.packed=cp.empty((self.n,2*((self.d+1)//2)),dtype=cp.float16)
            self.smooth_op=raw('mg.cu','smooth_pair')
        self.pack=raw('mg.cu','pack_pair' if self.fused else 'pack_colinv')
        self.half_apply=raw('mg.cu','half_colmv')
    smooth_levels=os.getenv('TACTILE_GS_LEVELS','123')
    if self.child and str(len(pitches)) in smooth_levels and os.environ.get('TACTILE_MG_COLORS','0')!='0':
        colors=int(os.environ['TACTILE_MG_COLORS'])
        if colors not in (2,4):raise ValueError('expected two or four column colors')
        xy_edges=sparse.coo_matrix((np.ones(len(row),'i'),(row%self.nb,col%self.nb)),shape=(self.nb,self.nb)).tocsr()
        xy_edges.setdiag(0);xy_edges.eliminate_zeros()
        labels=np.full(self.nb,-1,'i')
        for ix in np.argsort(-np.diff(xy_edges.indptr),kind='stable'):
            peers=xy_edges.indices[xy_edges.indptr[ix]:xy_edges.indptr[ix+1]]
            used=labels[peers];labels[ix]=np.argmin(np.bincount(used[used>=0],minlength=colors))
        for c in range(colors):
            group=np.flatnonzero(labels==c).astype('i')
            if len(group):
                conflicts=xy_edges[group][:,group].nnz
                self.color_groups.append((cp.asarray(group),conflicts>0))
        self.color_stats=dict(colors=colors,monochromatic_edges=int(sum(xy_edges[labels==c][:,labels==c].nnz for c in range(colors))//2))
        self.gs_omega=float(os.getenv('TACTILE_GS_OMEGA','.85'))
        self.gs_passes=int(os.getenv('TACTILE_GS_PASSES','1'))
        if not 0.<self.gs_omega<=1. or self.gs_passes not in (1,2):raise ValueError('bad column smoother parameters')
        self.coop=os.getenv('TACTILE_GS_COOP')=='1'
        self.gs=raw('mg.cu','color_coop' if self.coop else 'color_step');self.add_group=raw('mg.cu','color_add')
        self.gs_temp=cp.empty(self.n,'f')
    if self.child and (len(pitches)==3 or (len(pitches)==2 and fr3)) and os.getenv('TACTILE_MG_CONTACT_P')=='1':
        self.contact_scale=cp.empty(self.n,'f'); self.scaled_blocks=cp.empty_like(self.K)
        self.scale_diagonal=cp.asarray(np.flatnonzero(row==col).astype('i')); self.block_row=cp.asarray(row.astype('i'))
        self.column_scale_kernel=raw('mg.cu','contact_scale');self.scale_matrix=raw('mg.cu','scaled_blocks')
    if self.child and (len(pitches)==3 or (len(pitches)==2 and fr3)) and os.getenv('TACTILE_MG_CONTACT_P')=='block':
        self.contact_transform=cp.empty((self.nb,3,3),'f')
        self.scaled_blocks=cp.empty_like(self.K);self.block_row=cp.asarray(row.astype('i'))
        self.transform_build=raw('mg.cu','contact_transform')
        self.transform_blocks=raw('mg.cu','transform_blocks')
        self.transform_top=raw('mg.cu','transfer_top')
        self.blend=np.float32(os.getenv('TACTILE_MG_TRANSFER_BLEND','1'))
        if not 0<self.blend<=1:raise ValueError('top transfer blend out of range')
 def apply_top(self,v,transpose):
    if self.contact_transform is not None:
        self.transform_top(((self.nb+127)//128,),(128,),(np.int32(self.n//3),np.int32(self.nb),self.contact_transform,v,np.int32(transpose)))
    elif self.contact_scale is not None:v*=self.contact_scale
 def colored_smooth(self,r,x,reverse):
    order=self.color_groups[::-1] if reverse else self.color_groups
    for sweep in range(self.gs_passes):
        for group,staged in order:
            count=len(group)
            args=(np.int32(count),np.int32(self.d),np.int32(self.nb),group,self.ip,self.col,self.K,self.inv,r,x,self.gs_temp,np.float32(self.gs_omega),np.int32(staged))
            threads=max(self.d,8*self.d//3) if self.coop else self.d
            self.gs((count,),(32*((threads+31)//32),),args,shared_mem=4*self.d)
            if staged:
                self.add_group(((count*self.d+127)//128,),(128,),args[:4]+(self.gs_temp,x))
 def factor_one(self):
    d=np.int32(self.d)
    if self.child and self.d>18:
        if self.d>96:raise ValueError('column inverse exceeds supported column height')
        self.fac((self.nb,),(128,),(d,np.int32(self.nb),self.slots,self.K,self.A,self.piv,self.bad),shared_mem=self.d*self.d*4)
        self.invfn((self.nb,),(128,),(d,self.A,self.piv,self.inv,self.bad))
    elif self.child:self.ci(((self.nb+3)//4,),(128,),(np.int32(self.nb),d,self.slots,self.K,self.inv,self.bad))
    else:
        tx=(128 if self.d<=128 else 160) if self.odd else 512;stride=(self.d|1) if self.odd else (128 if self.d<=128 else 160)
        self.cf((1,),(tx,),(d,self.slots,self.K,self.A,self.piv,self.bad),shared_mem=self.d*stride*4)
 def factor(self):
    self.factor_one()
    if self.half_enabled:
        self.pack(((self.n+127)//128,),(128,),(np.int32(self.n),np.int32(self.d),self.inv,self.packed,self.row_scale))
    if self.child:
        numeric=self.K
        if self.contact_scale is not None:
            n=self.n//3;nz=len(self.col)
            self.column_scale_kernel(((n+127)//128,),(128,),(np.int32(n),np.int32(self.nb),self.scale_diagonal,self.K,self.contact_scale))
            self.scale_matrix(((9*nz+127)//128,),(128,),(np.int32(nz),self.block_row,self.col,self.K,self.contact_scale,self.scaled_blocks))
            numeric=self.scaled_blocks
        if self.contact_transform is not None:
            n=self.n//3;nz=len(self.col)
            self.transform_build(((self.nb+127)//128,),(128,),(np.int32(n),np.int32(self.nb),self.ip,self.col,self.K,self.contact_transform,self.blend))
            self.transform_blocks(((9*nz+127)//128,),(128,),(np.int32(nz),np.int32(n-self.nb),self.block_row,self.col,self.K,self.contact_transform,self.scaled_blocks))
            numeric=self.scaled_blocks
        self.child.K[:]=self.L(self.R(numeric));self.child.factor()
 def mv(self,x):
    y=cp.empty_like(x);self.sp(((self.n//3*8+127)//128,),(128,),(np.int32(self.n//3),self.ip,self.col,getattr(self,'operator_blocks',self.K),x,y));return y
 def relax(self,r):
    y=cp.empty_like(r)
    if self.half_enabled:
        self.half_apply(((self.n+127)//128,),(128,),(np.int32(self.n),np.int32(self.d),self.ids,self.packed,self.row_scale,r,y))
    elif self.child:self.smooth(((r.size+127)//128,),(128,),(np.int32(r.size),np.int32(self.d),self.ids,self.inv,r,y))
    else:self.cs((1,),(256,),(np.int32(self.d),self.A,self.piv,r,y,self.bad),shared_mem=self.d*self.d*4)
    return y
 def trans(self,M,x):
    n=M.shape[0];y=cp.empty(n*3,'f');self.tf(((n+127)//128,),(128,),(np.int32(n),M.indptr,M.indices,M.data,x,y));return y
 def residual(self,r,x):
    y=cp.empty_like(r);n=self.n//3
    self.residual_op(((n*8+127)//128,),(128,),(np.int32(n),self.ip,self.col,self.K,x,r,y))
    return y
 def smooth_into(self,r,x,add):
    matrices=(self.packed,self.row_scale) if self.half_enabled else (self.inv,)
    self.smooth_op((self.nb,),(min(128,((self.d+31)//32)*32),),
        (np.int32(self.nb),np.int32(self.d),self.ids,*matrices,r,x,np.int32(add)),
        shared_mem=4*(self.d+(self.d%2)))
 def bind_resident_cycle(self):
    levels=[];level=self
    while level is not None:
        levels.append(level);level=level.child
    if any(not v.half_enabled or not v.fused for v in levels[:-1]) or levels[-1].n>150:
        raise ValueError('resident V-cycle requires fused column inverses and a <=150 DOF coarse LU')
    self.cycle_buffers=[]
    header=[]
    for v in levels:
        arrays=[cp.empty(v.n,'f') for _ in range(3)]
        self.cycle_buffers.extend(arrays)
        ptr=lambda a:a.data.ptr
        data=[v.n,v.d]+[0]*17
        if v.child:
            data[2:14]=[ptr(a) for a in (v.ids,v.packed,v.row_scale,v.ip,v.col,v.K,
                  v.P.indptr,v.P.indices,v.P.data,v.T.indptr,v.T.indices,v.T.data)]
        data[14:17]=[ptr(a) for a in arrays]
        data[17:19]=[ptr(v.A),ptr(v.piv)]
        header.append(data)
    self.cycle_header=cp.asarray(header,dtype=cp.uint64)
    self.cycle_kernel=self.raw('mg.cu','resident_cycle')
 def pre(self,r):
    if self.cycle_tally is not None:self.cycle_tally+=np.int32(1)
    if self.color_groups or self.contact_scale is not None or self.contact_transform is not None:
        if self.color_groups:
            x=cp.zeros_like(r);self.colored_smooth(r,x,False)
        else:
            x=cp.empty_like(r);self.smooth_into(r,x,False)
        residual=self.residual(r,x)
        self.apply_top(residual,True)
        coarse=self.child.pre(self.trans(self.T,residual))
        correction=self.trans(self.P,coarse)
        self.apply_top(correction,False)
        x+=correction
        if self.color_groups:self.colored_smooth(r,x,True)
        else:self.smooth_into(self.residual(r,x),x,True)
        return x
    if hasattr(self,'cycle_kernel'):
        x=cp.empty_like(r)
        self.cycle_kernel((min(112,max(8,(self.n+127)//128)),),(256,),(self.cycle_header,np.int32(len(self.cycle_header)),r,x,self.bad))
        return x
    if self.fused and self.child:
        x=cp.empty_like(r);self.smooth_into(r,x,False)
        z=self.child.pre(self.trans(self.T,self.residual(r,x)));P=self.P
        self.prolong_op(((P.shape[0]+127)//128,),(128,),(np.int32(P.shape[0]),P.indptr,P.indices,P.data,z,x))
        self.smooth_into(self.residual(r,x),x,True)
        return x
    x=self.relax(r)
    if self.child:
        x*=np.float32(.50);x+=self.trans(self.P,self.child.pre(self.trans(self.T,r-self.mv(x))));x+=np.float32(.50)*self.relax(r-self.mv(x))
    return x
