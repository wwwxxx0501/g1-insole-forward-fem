"""Build the immutable block sparsity and interpolation maps offline using frozen builders."""
import json, os, sys
from pathlib import Path
if not os.getenv('TACTILE_LEGACY_BUILDER_DIR'):raise SystemExit('Offline legacy profile generator: set TACTILE_LEGACY_BUILDER_DIR explicitly; not required by build/run')
sys.path.insert(0,os.environ['TACTILE_LEGACY_BUILDER_DIR'])
from core import Mesh, cp, np
from column_mg import make_interp
from resident_krylov import expand, contraction
h=sys.argv[1]; m=Mesh(h); z=m.z
out={}
for name,x in zip(['ids','loc','slot','grad','vol','mu','lam'],m.args['d']):out[name]=x.get()
for name,x in zip(['ci','cslot','cx','bary','weights'],m.args['dc']):out[name]=x.get()
out['x']=m.X[m.free]; out['tri']=m.tri.get(); out['diag']=m.diag.get()
xy,col=np.unique(m.X[:,:2],axis=0,return_inverse=True)
out['colxy']=col[m.free].astype('i')
out['zf']=(out['x'][:,2]-m.X[:,2].min())/np.ptp(m.X[:,2])
out['foot']=np.clip((.008-np.linalg.norm(out['x'][:,:2]-m.center.get()[:2],axis=1))/.002,0,1)
out['X']=m.X;out['free']=m.free.astype('i')
film=z['film'];out['ft']=z['tet'][film].astype('i');out['fg']=z['grad'][film];out['fv']=z['vol'][film];out['sensor']=z['sensor'];out['rule']=z['rule']
for i in (-1,0,4,5):out['seed'+str(i)]=np.load(Path(os.environ['WAVE'])/'fr_universal_sym'/f'ref_0_{h}_{i}.npz')['q']
ip,col,x=m.ip,m.col,out['x']; base=m.X[:,2].min()
for i,shape in enumerate([(14,14,5),(7,7,2),(4,4,1),None]):
 n=len(x); row=np.repeat(np.arange(n),np.diff(ip)); key=row*n+col
 if shape:
  _,groups=np.unique(x[:,:2],axis=0,return_inverse=True)
  cols=np.argsort(groups,kind='stable').reshape(groups.max()+1,-1)
 else:cols=np.arange(n)[None,:]
 idx=cols[:,:,None]*n+cols[:,None,:];slot=np.minimum(np.searchsorted(key,idx),len(key)-1)
 S=str(i)
 out[S+'ids']=(cols[:,:,None]*3+np.arange(3)).astype('i')
 out[S+'slot']=np.where(key[slot]==idx,slot,-1).astype('i')
 out[S+'ip']=ip;out[S+'col']=col
 if shape:
  P,xc=make_interp(x,shape,base);nc=len(xc)
  for prefix,Q in [('P',P),('T',P.T.tocsr())]:
   out[S+prefix+'p']=Q.indptr;out[S+prefix+'c']=Q.indices;out[S+prefix+'w']=Q.data
  src,j,w=expand(P,col);keys,args,_=contraction(row[src],j,nc,src,w)
  for k,a in zip('pcw',args):out[S+'R'+k]=a.get()
  src,j,w=expand(P,keys//nc);keys,args,_=contraction(j,keys[src]%nc,nc,src,w)
  for k,a in zip('pcw',args):out[S+'L'+k]=a.get()
  x=xc;ip=np.r_[0,np.bincount(keys//nc,minlength=nc).cumsum()].astype('i');col=(keys%nc).astype('i')
# Stable contribution order for tangent assembly and checkpoint reproducibility.
def gather(slots,name):
 flat=slots.ravel(); at=np.flatnonzero(flat>=0); perm=at[np.argsort(flat[at],kind='stable')]
 counts=np.bincount(flat[perm],minlength=len(m.col)); used=np.flatnonzero(counts)
 out[name+'keys']=used.astype('i');out[name+'ptr']=np.r_[0,counts[used].cumsum()].astype('i');out[name+'index']=perm.astype('i')
gather(out['slot'],'elastic')
unique,first,inv=np.unique(out['ci'],axis=0,return_inverse=True,return_index=True)
out['trgroup']=np.argsort(inv,kind='stable').astype('i')
out['trptr']=np.r_[0,np.bincount(inv).cumsum()].astype('i')
gather(out['cslot'][first],'contact')
# Reuse a stable segmented reduction across contact state, predictor and witness.
def grouping(keys,count,prefix):
 keys=keys.ravel();at=np.flatnonzero(keys>=0);perm=at[np.argsort(keys[at],kind="stable")]
 out[prefix+"ptr"]=np.r_[0,np.bincount(keys[perm],minlength=count).cumsum()].astype("i")
 out[prefix+"idx"]=perm.astype("i")
grouping(m.nid[z['tet']],m.N,'tetres')
grouping(out['ci'],m.N,'gres')
grouping(out['colxy'][out['ci']],out['colxy'].max()+1,'colpred')
p=Path(os.environ['root_out'])/f'mesh_{h}.npz'
np.savez(p,**out)
print(h, {k:v.shape for k,v in out.items()},flush=True)

