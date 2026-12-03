"""Independent magnetic scalar-potential FEM in an explicit air domain.

For mu_r=1 and no free currents, solve int grad(phi).grad(v)=int M.grad(v).
B=mu0*(M-grad(phi)). A separate Green-volume integral checks the same
piecewise-constant magnetization on the same (possibly deformed) tetrahedra.
This separates magnetic PDE error from the mechanical-to-magnetic projection.
"""
import numpy as np
import ngsolve as ng
from netgen.occ import Box,Pnt,OCCGeometry,Glue,Sphere
from .magnetics import reference_magnetization,MagneticParameters,field_blocked
MU0=4e-7*np.pi

def scalar_field(model=None,h=.001,order=2,air=.03,parameters=MagneticParameters(),observers=None,extent=None,affine=None,save_mesh=None):
    if extent is None:extent=model.config.width_m if model is not None else .01
    if model is not None and not np.isclose(extent,model.config.width_m,rtol=1e-12,atol=0):
        raise ValueError('Magnetic film extent must match the mechanical model')
    observers=np.array([[x,y,-.0035] for y in [-.003,0,.003] for x in [-.003,0,.003]]) if observers is None else np.asarray(observers)
    film=Box(Pnt(-extent/2,-extent/2,0),Pnt(extent/2,extent/2,.0005));film.mat('film');film.maxh=h
    near=Box(Pnt(-extent/2-.003,-extent/2-.003,-.006),Pnt(extent/2+.003,extent/2+.003,.004))
    outer=Box(Pnt(-air,-air,-air),Pnt(air,air,air));outer.faces.name='outer'
    far=outer-near;far.mat('air');far.maxh=air/4
    nearair=near-film;nearair.mat('air');nearair.maxh=max(h,.0015)
    parts=[film,far]
    for i,p in enumerate(observers):
        ball=Sphere(Pnt(*p),.0006);ball.mat('air');ball.maxh=h
        nearair=nearair-ball;parts.append(ball)
    parts.append(nearair)
    native=OCCGeometry(Glue(parts)).GenerateMesh(maxh=air/4)
    X=np.array([p.p for p in native.Points()])
    if model is not None:
        projected=X.copy();projected[:,:2]=np.clip(projected[:,:2],-extent/2,extent/2);projected[:,2]=np.clip(projected[:,2],-.0035,.0005)
        u,_=model.evaluate(projected)
        # Identity at fixed remote boundary; exact displacement at film vertices.
        distance=np.max(np.abs(X-projected),axis=1);taper=np.maximum(0,1-distance/(air-max(extent/2,.0035)-.001))**2
        cur=X+u*taper[:,None]
    elif affine is not None:
        F=np.asarray(affine);projected=X.copy();projected[:,:2]=np.clip(projected[:,:2],-extent/2,extent/2);projected[:,2]=np.clip(projected[:,2],0,.0005)
        u=projected@(F-np.eye(3)).T;distance=np.max(abs(X-projected),axis=1);cur=X+u*np.maximum(0,1-distance/(air-extent/2-.001))[:,None]**2
    else:cur=X.copy()
    elements=list(native.Elements3D());conn=np.array([[v.nr-1 for v in e.vertices] for e in elements])
    if conn.shape[1]!=4:raise ValueError('Expected tetrahedral magnetic mesh')
    A=np.moveaxis(X[conn[:,1:]]-X[conn[:,:1]],1,2);B=np.moveaxis(cur[conn[:,1:]]-cur[conn[:,:1]],1,2)
    Fgeom=B@np.linalg.inv(A);J=np.linalg.det(Fgeom)
    if min(J)<=0:raise RuntimeError(f'Magnetic air mesh inverted: min J={min(J)}')
    for p,xyz in zip(native.Points(),cur):
        for k in range(3):p[k]=float(xyz[k])
    mesh=ng.Mesh(native)
    V=ng.H1(mesh,order=order,dirichlet='outer');phi=ng.GridFunction(V,name='magnetic_scalar_potential');u,v=V.TnT()
    L=ng.VectorL2(mesh,order=0);M=ng.GridFunction(L,name='magnetization');magids=[]
    for e in mesh.Elements():
        if e.mat!='film':continue
        i=e.nr;magids.append(i);center=X[conn[i]].mean(axis=0);m0=reference_magnetization(center[None],parameters)[0]
        if parameters.transport=='push_forward':m=Fgeom[i]@m0/J[i]
        elif parameters.transport=='rotate_only':
            a,_,b=np.linalg.svd(Fgeom[i]);m=(a@b)@m0/J[i]
        else:raise ValueError(parameters.transport)
        M.vec.FV().NumPy()[list(L.GetDofNrs(e))]=m
    form=ng.BilinearForm(V,symmetric=True);form+=ng.grad(u)*ng.grad(v)*ng.dx
    rhs=ng.LinearForm(V);rhs+=M*ng.grad(v)*ng.dx
    with ng.TaskManager():
        form.Assemble();rhs.Assemble();phi.vec.data=form.mat.Inverse(V.FreeDofs(),inverse='pardiso')*rhs.vec
    mip=mesh(*observers.T);Bfem=-MU0*np.asarray(ng.grad(phi)(mip))
    # Positive degree-2 4-point tet rule, subdivide through increasing mesh h.
    aa=.5854101966249685;bb=.1381966011250105;bary=np.full((4,4),bb);np.fill_diagonal(bary,aa)
    ids=np.array(magids);points=np.einsum('qa,eai->eqi',bary,cur[conn[ids]]).reshape(-1,3)
    volumes=abs(np.linalg.det(B[ids]))/6
    mvals=np.array([M.vec.FV().NumPy()[list(L.GetDofNrs(ng.ElementId(ng.VOL,int(i))))] for i in ids])
    moments=np.repeat(mvals*volumes[:,None]/4,4,axis=0)
    Bint=field_blocked(points,moments,observers)
    residual=rhs.vec.CreateVector();residual.data=form.mat*phi.vec-rhs.vec
    if save_mesh:
        native.Save(str(save_mesh));phi.Save(str(save_mesh)+'.phi.sol')
    return dict(B_fem_T=Bfem.tolist(),B_volume_T=Bint.tolist(),relative_fem_vs_volume=float(np.linalg.norm(Bfem-Bint)/np.linalg.norm(Bint)),max_error_uT=float(np.max(abs(Bfem-Bint))*1e6),ndof=V.ndof,elements=mesh.ne,magnetic_elements=len(ids),min_air_mapping_J=float(min(J)),residual_max=float(np.max(abs(residual.FV().NumPy()[np.array(V.FreeDofs(),bool)]))),h_m=h,order=order,air_m=air)
