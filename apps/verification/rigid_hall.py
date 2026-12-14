"""Loaded-state objectivity of the FP64 contact and dipole reference.

A pose stores B.T @ A and A.T @ (target_origin-pad_origin), in mm.
Use a co-moving target frame for the plane and the original banana triangles.
For FR3 the other finger also contributes to every chip.
"""
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from independent import check
from mesh_exact_numpy import PureReference
from mesh_numpy_reference import MeshReference

ROOT=Path(__file__).resolve().parents[2]


def sources(family,x,t,u):
    fr=family=='fr3'
    name='fr3_v11_sensor_cal' if fr else 'g1_insole_sensor_cal'
    c=json.loads((ROOT/'configs'/(name+'.json')).read_text())
    if fr:
        chips=np.array([[i,j,c['chip_height_mm']] for j in (-6,0,6) for i in (-6,0,6)])
        axes=np.tile(np.eye(3),(len(chips),1,1))
        br=c['Br_eff_T']
        angle=np.deg2rad(c['phase_deg'])
        amps=br*np.array([np.cos(angle),np.sin(angle),-np.sin(angle),np.cos(angle),0,0])
        theta=0.
        period=c['pitch_mm']
    else:
        law=np.load(ROOT/'profiles/g1/chips.npy')
        chips=law[:,:3].copy()
        chips[:,2]=c['chip_z_mm']
        axes=Rotation.from_quat(law[:,[4,5,6,3]]).as_matrix().transpose(0,2,1)*law[:,7:10,None]
        axes=np.asarray(c['reported_axes_from_package'])@axes
        amps=np.asarray(c['source'])
        theta=np.deg2rad(c['angle_deg'])
        period=c['period_mm']
    basis=np.array([[np.cos(theta),np.sin(theta),0],[0,0,1],[-np.sin(theta),np.cos(theta),0]])
    rule=np.load(ROOT/'profiles/tetra14.npy')
    a=x[t]
    y=(x+u)[t]
    dm=a[:,1:]-a[:,:1]
    F=np.linalg.solve(dm,y[:,1:]-y[:,:1]).transpose(0,2,1)
    if not fr:
        left,_,right=np.linalg.svd(F)
        F=left@right
    ref=rule[:,:4]@a
    phi=ref@basis[0]*(2*np.pi/period)
    mag=(np.sin(phi)[...,None]*amps[::2]+np.cos(phi)[...,None]*amps[1::2])@basis
    moment=(mag@F.transpose(0,2,1))*(np.linalg.det(dm)[:,None,None]*rule[None,:,4,None]*1e6/(24*np.pi))
    return chips,axes,ref.reshape(-1,3),(rule[:,:4]@y).reshape(-1,3),moment.reshape(-1,3)


def dipoles(r,m):
    inv2=1/np.einsum('ij,ij->i',r,r)
    weight=inv2*np.sqrt(inv2)
    return 3*(weight*inv2*np.einsum('ij,ij->i',m,r))@r-weight@m


def transform_state(pose,u,Q,shift):
    # Work with the two absolute frames, reconstructing both relative poses.
    # Rotate displacement vectors; translate the reference material points via
    # the pad origin. Extended precision protects the tiny contact gaps.
    A=pose[:9].reshape(3,3).astype(np.longdouble)
    t=pose[9:].astype(np.longdouble)
    B=Q.astype(np.longdouble)
    world_R=B@A
    origin=shift-world_R@t
    # Active motion of an existing frame preserves its original roundoff.
    # Resolve only the added frame motion, not a second A.T @ A.
    inverse=np.stack([np.cross(B[:,1],B[:,2]),np.cross(B[:,2],B[:,0]),np.cross(B[:,0],B[:,1])])
    inverse/=inverse[0]@B[:,0]
    invA=np.linalg.inv(A.astype(float)).astype(np.longdouble)
    invA+=invA@(np.eye(3)-A@invA)
    relative=np.r_[(inverse@world_R).ravel(),invA@inverse@(shift-origin)]
    local=(u.astype(np.longdouble)@world_R.T)@(invA@inverse).T
    return relative.astype(float),local.astype(float),world_R.astype(float),origin.astype(float)


def audit(family):
    fr=family=='fr3'
    state=dict(np.load(ROOT/f'tests/assets/p1_{family}.npz'))
    cfg=json.loads((ROOT/'configs/default_runtime.json').read_text())[family]
    mesh=dict(np.load(ROOT/cfg['mesh']))
    if fr:
        x,t,mat=mesh['xyz_mm'],mesh['tet'],mesh['mat']
        faces=np.concatenate([t[:,i] for i in itertools.combinations(range(4),3)])
        faces=np.unique(np.sort(faces[(x[faces,2]==7.4).all(1)],axis=1),axis=0)
        pure=PureReference(MeshReference(state['vertices_mm'],state['triangles']),faces)
    else:
        x,t,mat=mesh['nodes'],mesh['cells'],mesh['material']
    sides=[0,1]
    axis=np.array([1.,-2.,3.])/np.sqrt(14.)
    cases=[]
    for distance,angle in [(0,0),(5,0),(10,0),(20,0),(0,1),(0,5)]:
        Q=Rotation.from_rotvec(axis*np.deg2rad(angle)).as_matrix()
        shift=distance*np.array([2.,3.,-1.])/np.sqrt(14.)
        frames=[];film=[];wrenches=[]
        for side in sides:
            pose,u,R,o=transform_state(state['pose'][side],state['u'][side],Q,shift)
            prior,old,_,_=transform_state(state['prior'][side],state['previous'][side],Q,shift)
            frames.append((R,o))
            film.append(sources(family,x,t[mat==1],u))
            if fr:
                result=pure.evaluate(x,u,pose,old,prior,state['anchor'][side])
                forces=result['force']@R.T
                arms=(x+u)@R.T
                wrench=np.array([forces.sum(0),.001*np.cross(arms,forces).sum(0)])
                published=state['wrench'][side].reshape(2,3)@R.T
            else:
                contact={}
                result=check(dict(u_mm=u,previous_u_mm=old,pose=pose,previous_pose=prior),mesh,.001,contact_out=contact)
                forces=contact['force']@Q.T
                arms=contact['points']@R.T
                wrench=np.array([forces.sum(0),.001*np.cross(arms,forces).sum(0)])
                published=state['wrench'][side].reshape(2,3)@Q.T
            assert np.linalg.norm(wrench[0])>1 and np.max(abs(published-wrench))<1e-9
            wrenches.append(wrench)
        local=[];world=[]
        for i,(R,o) in enumerate(frames):
            chips,axes=film[i][:2]
            if not fr:
                from scipy.spatial import cKDTree
                tree=cKDTree(film[i][2])
            for chip,axes_i in zip(chips,axes):
                L=np.zeros(3);W=np.zeros(3)
                for j,((S,b),(_,_,ref,y,m)) in enumerate(zip(frames,film)):
                    if not fr:
                        if i!=j:continue
                        active=tree.query_ball_point(chip,40.,return_sorted=True)
                        y,m=y[active],m[active]
                    rel=R.T@S
                    L+=dipoles(chip-((y@rel.T)+(b-o)@R),m@rel.T)
                    W+=dipoles(chip@R.T+o-(y@S.T+b),m@S.T)
                local.append(axes_i@L)
                world.append(axes_i@R.T@W)
        if not cases:
            base=np.array(local)
            reference=np.array(wrenches)
            assert np.isfinite(base).all() and np.max(abs(base))>1
        df,dm=np.linalg.norm(np.asarray(wrenches)-reference@Q.T,axis=2).max(0)
        cases.append(dict(mm=distance,deg=angle,force_N=df,moment_Nm=dm,
                          local_uT=np.max(abs(local-base)),world_inverse_uT=np.max(abs(world-base))))
    return dict(family=family,source=str(state['input_path']),sha=str(state['input_sha']),
                sides=sides,frame=int(state['frame']),chips=len(base),cases=cases)


if __name__=='__main__':
    print(json.dumps([audit(name) for name in ('g1','fr3')],indent=2))
