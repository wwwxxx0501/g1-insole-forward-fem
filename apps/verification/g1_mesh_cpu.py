"""Independent FP64 reassembly of saved bilateral G1 static triangle-mesh states."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from fr3_cpu import assemble
from mesh_exact_numpy import PureReference
from mesh_numpy_reference import MeshReference

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / 'profiles/g1/compact_Z4B.npz'
MATERIAL = ROOT / 'configs/calibrated_shared_material.json'


def target(model, name):
    geom = model.geom(name).id
    asset = int(model.geom_dataid[geom])
    if model.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH or not 0 <= asset < model.nmesh:
        raise ValueError(f'{name} requires mjGEOM_MESH and valid geom_dataid')
    if model.geom_bodyid[geom] or model.geom_contype[geom] or model.geom_conaffinity[geom]:
        raise ValueError(f'{name} requires a world-fixed mesh with native contact disabled')
    va, fa = model.mesh_vertadr[asset], model.mesh_faceadr[asset]
    return MeshReference(1000 * model.mesh_vert[va:va+model.mesh_vertnum[asset]].astype(float),
                         model.mesh_face[fa:fa+model.mesh_facenum[asset]])


def dot(a, b):
    return np.sum(a*b, axis=-1)


def surface_gap(ref, points, faces):
    """Signed end-state distance. Search all potentially nearer triangle pairs.

    Vertex-face, interior edge-edge and transverse edge-face crossing cover the
    distance between two closed triangles. Initial upper bound from pad nodes.
    """
    mesh = trimesh.Trimesh(ref.X, ref.T, process=False)
    vertices = points[np.unique(faces)]
    gap = min(float((-trimesh.proximity.signed_distance(mesh, block)).min())
              for block in np.array_split(vertices, max(1, (len(vertices)+127)//128)))
    if gap <= 0:
        return gap
    skin = points[faces]
    lo, hi = skin.min(1), skin.max(1)
    for tri in mesh.triangles:
        active = (hi >= tri.min(0)-gap).all(1) & (lo <= tri.max(0)+gap).all(1)
        a = skin[active]
        if not len(a):
            continue
        b = np.broadcast_to(tri, a.shape)
        for src, dst in ((a,b), (b,a)):
            normal = np.cross(dst[:,1]-dst[:,0], dst[:,2]-dst[:,0])
            for j in range(3):
                p, q = src[:,j], src[:,(j+1)%3]
                nearest = trimesh.triangles.closest_point(dst, p)
                gap = min(gap, float(np.linalg.norm(nearest-p, axis=1).min()))
                dp, dq = dot(p-dst[:,0],normal), dot(q-dst[:,0],normal)
                cross = (dp*dq < 0)
                if cross.any():
                    h = p[cross] + (dp[cross]/(dp[cross]-dq[cross]))[:,None]*(q-p)[cross]
                    bary = trimesh.triangles.points_to_barycentric(dst[cross], h)
                    if (bary >= 0).all(1).any():
                        return 0.
        for j in range(3):
            p = a[:,j]
            u = a[:,(j+1)%3]-p
            for k in range(3):
                q = b[:,k]
                v = b[:,(k+1)%3]-q
                n = np.cross(u,v)
                denom = dot(n,n)
                valid = denom > 0
                safe = np.where(valid,denom,1.)
                s = dot(np.cross(q-p,v),n)/safe
                t = dot(np.cross(q-p,u),n)/safe
                interior = valid & (s>=0) & (s<=1) & (t>=0) & (t<=1)
                if interior.any():
                    gap = min(gap, float((abs(dot(q-p,n))[interior]/np.sqrt(denom[interior])).min()))
    return gap


def verify_foot(grid, ref, contact, state, side, cal, tolerance):
    X, T, faces = grid['nodes'], grid['cells'], grid['top']
    fixed = np.zeros(len(X), dtype=bool)
    fixed[grid['fixed']] = True
    u, old, pose, prior, rule, anchor, rot, published = (
        state[k][side] for k in ('u','previous','pose','prior','rule','anchor','site_rotation','wrench'))
    mode=contact.get('mode')
    if 'mesh_pure_ipc' in contact:
        flag=contact['mesh_pure_ipc']
        if type(flag) is not bool or (mode is not None and mode != ('pure' if flag else 'sampled')):
            raise ValueError('conflicting recorded mesh contact modes')
        mode='pure' if flag else 'sampled'
    if mode not in ('sampled','pure') or contact['dh_mm'] != .005:
        raise ValueError('unsupported saved mesh contact law')
    min_d = surface_gap(ref,(X+u-pose[9:])@pose[:9].reshape(3,3).T,faces)
    # The material/barrier laws have no finite evaluation on these states.
    deformed = (X+u)[T]
    rest = X[T]
    min_J = float(np.min(np.linalg.det(deformed[:,1:]-deformed[:,:1]) /
                         np.linalg.det(rest[:,1:]-rest[:,:1])))
    if min_J <= 0 or min_d <= 0:
        return dict(side=side, passed=False, min_J=min_J, min_d_mm=min_d,
                    max_N=None, wrench_world=None, published_force_diff_N=None,
                    reason='inadmissible saved geometry for the material or barrier law')
    pure = mode == 'pure'
    extra = PureReference(ref,faces).evaluate(X,u,pose,old,prior,anchor,contact['coefficients'],
        projected_face_gap=contact.get('projected_face_gap',False)) if pure else None
    moment = extra['wrench'][3:].copy() if pure else np.zeros(3)
    def traction(pos,before,area,weights,indices):
        if pure:
            return np.zeros_like(pos)
        tr = ref.tractions(pos,before,area,weights,indices,pose,prior,anchor)
        moment[:] += .001*np.cross(pos,tr).sum((0,1))
        return tr
    mx,l2,J,F = assemble(X,T,fixed,grid['material'],faces,rule,u,old,pose,prior,anchor,1.,cal,
                         dt_s=float(state['step_dt_s']),traction_provider=traction,
                         extra_contact_forces=extra['force'] if pure else None)
    wrench = np.r_[rot@F,rot@moment]
    df, dm = np.linalg.norm((wrench-published).reshape(2,3),axis=1)
    return dict(side=side,primitive_counts=extra['counts'] if pure else None,max_N=float(mx),L2_N=float(l2),min_J=float(J),min_d_mm=min_d,
                wrench_world=wrench.tolist(),published_force_diff_N=float(df),published_moment_diff_Nm=float(dm),
                passed=bool(mx<=tolerance and J>0 and min_d>0 and df<1e-9 and dm<1e-9))


def verify(record_path):
    record_path = Path(record_path)
    log = json.loads(record_path.read_text())
    contact = log['provenance']['mesh_contact']
    xml = record_path.with_suffix('.xml')
    mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'))
    model = mj.MjModel.from_xml_path(str(xml))
    names = contact['target_geoms']
    if len(names) != 2:
        raise ValueError('bilateral G1 audit requires two target assignments')
    refs = [target(model,name) for name in names]
    grid = np.load(GRID)
    cal = json.loads(MATERIAL.read_text())
    paths = [GRID,MATERIAL,xml,record_path,Path(__file__),Path(__file__).with_name('fr3_cpu.py'),
             Path(__file__).with_name('mesh_exact_numpy.py'),Path(__file__).with_name('mesh_numpy_reference.py')]
    from xml.etree import ElementTree as ET
    tree = ET.parse(xml)
    compiler = tree.find('compiler')
    meshdir = Path(compiler.get('meshdir','')) if compiler is not None else Path()
    paths += [xml.parent/meshdir/m.attrib['file'] for m in tree.findall('./asset/mesh') if m.get('file')]
    rows = []
    tolerance = log['online']['max_N']
    if not 0 < tolerance or not np.isfinite(tolerance):
        raise ValueError('invalid recorded tolerance')
    frames = log['saved_frames']
    if sorted(set(frames)) != frames or any(f < 0 or f >= len(log['rows']) for f in frames):
        raise ValueError('invalid or duplicated saved-frame indices')
    for frame in frames:
        path = record_path.with_name(f'{record_path.stem}_f{frame}.npz')
        paths.append(path)
        with np.load(path) as state:
            for side,ref in enumerate(refs):
                if not np.array_equal(log['rows'][frame]['wrenches'][side],state['wrench'][side]):
                    raise ValueError('saved and published wrenches differ')
                row = verify_foot(grid,ref,contact,state,side,cal,tolerance)
                rows.append(dict(frame=frame,**row))
    return dict(rows=rows,checked=len(rows),pass_all=bool(rows) and all(r['passed'] for r in rows),
                source_json=str(record_path),git_commit=log['git_commit'],tolerance_N=tolerance,contact=contact,
                sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('record',type=Path)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    report = verify(args.record)
    out = args.output or args.record.parent/'independent_g1_mesh_cpu.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(out,report['checked'],report['pass_all'])
    raise SystemExit(0 if report['pass_all'] else 2)
