"""Audit external STL files in millimetres or construct a rounded parametric solid."""
import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
MM = {'m': 1000., 'mm': 1., 'um': .001}


def native_check(mesh):
    so = ROOT / 'build/libmesh_audit_cpu.so'
    if not so.exists():
        raise ValueError('Build the project with cmake --build build --target mesh_audit_cpu first.')
    check = ct.CDLL(str(so)).tactile_audit_triangles
    ptr = ct.c_void_p
    check.argtypes = [ptr, ct.c_int, ptr, ct.c_int, ct.POINTER(ct.c_int), ct.c_char_p, ct.c_int]
    vertices = np.ascontiguousarray(mesh.vertices, dtype='d')
    faces = np.ascontiguousarray(mesh.faces, dtype='i')
    message = ct.create_string_buffer(2048)
    edits = ct.c_int()
    if check(vertices.ctypes.data, len(vertices), faces.ctypes.data, len(faces),
             ct.byref(edits), message, len(message)):
        raise ValueError(message.value.decode() + '. Inspect the indicated topology in the source mesh editor.')
    if edits.value:
        raise ValueError('Shell normals need correction. Run prepare --repair or orient nested cavity shells in CAD.')


def load(path, scale):
    raw = path.read_bytes() if isinstance(path, Path) else path.getvalue() if hasattr(path,'getvalue') else Path(path).read_bytes()
    count = int.from_bytes(raw[80:84],'little')
    if len(raw)==84+50*count:
        record = np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
        xyz = np.ascontiguousarray(np.frombuffer(raw,record,count,84)['v'].reshape(-1,3))
        xyz[xyz==0]=0  # signed zero represents the same STL vertex
        _,idx,inv=np.unique(xyz.view('V12').ravel(),return_inverse=True,return_index=True)
        vertices=xyz[idx].astype(float)
        faces=inv.reshape(-1,3)
    else:
        import io
        mesh=trimesh.load_mesh(io.BytesIO(raw),file_type='stl',process=False)
        vertices,inverse=np.unique(mesh.vertices,axis=0,return_inverse=True)
        faces=inverse.reshape(-1)[mesh.faces]
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError('Empty STL or non-finite coordinates. Re-export triangular faces.')
    return trimesh.Trimesh(vertices*scale,faces,process=False)


def topology(mesh):
    counts = np.bincount(mesh.edges_unique_inverse)
    boundary = mesh.edges_unique[counts == 1]
    multiple = mesh.edges_unique[counts > 2]
    return dict(watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
                signed_volume_mm3=float(mesh.volume), boundary_edges=len(boundary),
                first_boundary_edges=boundary[:5].tolist(), nonmanifold_edges=len(multiple),
                first_nonmanifold_edges=multiple[:5].tolist(),
                degenerate_faces=int((mesh.area_faces < 1e-12).sum()),
                duplicate_faces=int((~mesh.unique_faces()).sum()))


def repair(mesh):
    m = mesh.copy()
    m.update_faces(m.unique_faces() & (m.area_faces >= 1e-12))
    for _ in range(8):
        bad = np.flatnonzero(np.bincount(m.edges_unique_inverse) > 2)
        if not len(bad):
            break
        if len(bad) > 16:
            raise ValueError(f'{len(bad)} nonmanifold edges exceed local repair budget. Reconstruct in CAD.')
        keep = np.ones(len(m.faces), bool)
        for edge in bad:
            incident = np.flatnonzero((m.faces_unique_edges == edge).any(1))
            keep[incident[np.argmin(m.area_faces[incident])]] = False
        m.update_faces(keep)
    m.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(m)
    if not m.is_winding_consistent or m.volume<=0:
        trimesh.repair.fix_normals(m,multibody=True)
    return m


def face_keys(triangles):
    order = np.lexsort(triangles.transpose(2, 0, 1)[::-1], axis=1)
    canonical = np.ascontiguousarray(np.take_along_axis(triangles, order[:, :, None], axis=1))
    return canonical.reshape(-1,9).view(np.dtype((np.void, 72))).ravel()


def directed_bound(source, target, limit, refine):
    # For any target triangle (a convex set), the maximum distance of a
    # source triangle to it is bounded by the largest of its vertex distances.
    # Taking the minimum over several target triangles stays conservative.
    src, dst = np.asarray(source.triangles), np.asarray(target.triangles)
    pending = src[~np.isin(face_keys(src), face_keys(dst))]
    areas=trimesh.triangles.area(dst)
    if np.any(areas<1e-12):dst=dst[areas>=1e-12]
    if not len(dst):raise ValueError("No nondegenerate target triangle for the distance certificate.")
    tree = cKDTree(dst.mean(1))
    maximum = 0.
    for depth in range(9):
        next_level = []
        for batch in np.array_split(pending, max(1, (len(pending)+2047)//2048)):
            if not len(batch):
                continue
            _, indices = tree.query(batch.mean(1), k=min(4, len(dst)))
            distances = np.full(len(batch), np.inf)
            for near in np.atleast_2d(indices.reshape(len(batch), -1)).T:
                triangles = np.repeat(dst[near], 3, axis=0)
                points = batch.reshape(-1, 3)
                nearest = trimesh.triangles.closest_point(triangles, points)
                bound = np.linalg.norm(nearest-points, axis=1).reshape(-1, 3).max(1)
                distances = np.minimum(distances, bound + 1e-9)
            if not np.isfinite(distances).all():
                raise ValueError('Nonfinite distance certificate. Inspect degenerate target faces.')
            rejected = distances > limit
            if not refine or depth == 8:
                maximum = max(maximum, float(distances.max()))
            else:
                maximum = max(maximum, float(distances[~rejected].max(initial=0.)))
                if rejected.any():
                    next_level.append(batch[rejected])
        if not next_level:
            break
        unresolved = np.concatenate(next_level)
        if len(unresolved)>50000:
            raise ValueError('Repair exceeds bounded certificate workspace. Inspect the changed surface.')
        a,b,c = unresolved.transpose(1,0,2)
        ab,bc,ca = (a+b)/2,(b+c)/2,(c+a)/2
        pending = np.concatenate([np.stack(t,1) for t in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])
    return maximum


def sampled_lower(source,target):
    triangles=np.asarray(source.triangles)
    changed=~np.isin(face_keys(triangles),face_keys(target.triangles))
    ids=np.flatnonzero(changed)
    if not len(ids):return 0.
    sample=ids[np.linspace(0,len(ids)-1,min(64,len(ids)),dtype=int)]
    # True nearest-surface distances at actual source points are lower bounds.
    # They can disprove a proposed repair before expensive triangle subdivision.
    _,dist,_=trimesh.proximity.closest_point(target,triangles[sample].mean(1))
    return max(0.,float(np.max(dist))-1e-9)


def proxy_upper(source,target,cover_mm=2.):
    # A point-to-surface distance is 1-Lipschitz. Cover every source
    # triangle with subtriangles; a target vertex is a valid surface point.
    pending=np.asarray(source.triangles)
    points=cKDTree(target.vertices)
    facets=cKDTree(target.triangles_center)
    upper=0.
    while len(pending):
        centers=pending.mean(1)
        radii=np.linalg.norm(pending-centers[:,None,:],axis=2).max(1)
        done=radii<=cover_mm
        if done.any():
            x=centers[done]
            distance=points.query(x)[0]
            near=facets.query(x,k=min(4,len(target.faces)))[1].reshape(len(x),-1)
            for indices in near.T:
                point=trimesh.triangles.closest_point(target.triangles[indices],x)
                distance=np.minimum(distance,np.linalg.norm(x-point,axis=1))
            upper=max(upper,float(np.max(distance+radii[done]))+1e-9)
        if np.all(done):break
        remaining=pending[~done]
        if len(remaining)>100000:
            # Coarsen the covering while retaining the continuum bound.
            cover_mm*=2
            pending=remaining
            continue
        a,b,c=remaining.transpose(1,0,2)
        ab,bc,ca=(a+b)/2,(b+c)/2,(c+a)/2
        pending=np.concatenate([np.stack(t,1) for t in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])
    return upper


def certificate(a,b,limit=.15,refine=True):
    lower_a=sampled_lower(a,b)
    lower_b=sampled_lower(b,a)
    refine=refine and max(lower_a,lower_b)<=limit
    forward = directed_bound(a,b,limit,refine)
    reverse = directed_bound(b,a,limit,refine)
    return dict(forward_sample_lower_mm=lower_a, reverse_sample_lower_mm=lower_b,
                forward_upper_mm=forward, reverse_upper_mm=reverse,
                hausdorff_upper_mm=max(forward,reverse), limit_mm=limit,
                certified_within_limit=max(forward,reverse)<=limit)


def parametric(args):
    length,width,height=args.size_mm
    radius=args.radius_mm
    if not np.isfinite([length,width,height,radius]).all() or min(length,width,height)<=2*radius or radius<=0:
        raise ValueError('Dimensions must be finite and exceed the positive fillet diameter.')
    if args.shape=='threshold' and not 2<=radius<=3:
        raise ValueError('Threshold radius must be between 2 and 3 mm.')
    slope=np.tan(np.radians(3.)) if args.shape=='ramp' else 0.
    # Lower platform height at x=0 is height. Clip the inner core by the
    # six original support planes translated inward exactly r millimetres.
    normals=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,-1],[-slope,0,1.]])
    bounds=np.array([length/2,length/2,width/2,width/2,height/2,height/2])
    norms=np.linalg.norm(normals,axis=1)
    normals/=norms[:,None]; bounds=bounds/norms-radius
    corners=[]
    for ids in itertools.combinations(range(6),3):
        ns=normals[list(ids)]
        if abs(np.linalg.det(ns))<1e-9:
            continue
        v=np.linalg.solve(ns,bounds[list(ids)])
        if np.all(normals@v<=bounds+1e-9):
            corners.append(v)
    if len(corners)!=8:
        raise ValueError('Ramp thin end is too thin for the requested fillet. Increase height.')
    directions=np.vstack([trimesh.creation.icosphere(subdivisions=3).vertices,normals])
    sphere=ConvexHull(directions)
    sagitta=radius*(1+max(sphere.equations[:,-1]))
    points=(np.array(corners)[:,None,:]+radius*directions).reshape(-1,3)
    solid=trimesh.convex.convex_hull(points)
    return solid,dict(shape=args.shape,radius_mm=radius,ramp_degrees=3 if slope else 0,
                      construction='inward-offset halfspaces plus radius-r ball, inscribed polyhedral STL',
                      size_mm=args.size_mm,chord_error_upper_mm=float(sagitta),mesh_pos_mm=[0,0,0])


def write_new(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.link(temp.name,path)


@lru_cache(maxsize=1)
def default_pad_faces():
    cfg=json.loads((ROOT/'configs/default_runtime.json').read_text())['fr3']
    with np.load(ROOT/cfg['mesh']) as z:
        cells=z['tet']
        xyz=z['xyz_mm']
    top_z=xyz[:,2].max()
    faces=np.concatenate([cells[:,idx] for idx in itertools.combinations(range(4),3)])
    return len(np.unique(np.sort(faces[(xyz[faces,2]==top_z).all(1)],axis=1),axis=0))


def check_extent(extent):
    if extent<1:
        raise ValueError(f'{extent:g} mm < 1 mm. Possible metres: confirm --unit m (1000 mm/m).')
    if extent>500:
        raise ValueError(f'{extent:g} mm > 500 mm. Possible micrometres: confirm --unit um (0.001 mm/um), or split an oversized scene.')


def audit_for_binding(path, mesh_scale):
    """Inspect the supplied STL before MuJoCo can weld or reorient it."""
    if not np.isfinite(mesh_scale) or mesh_scale<=0:
        raise ValueError('Set a finite positive MJCF mesh scale in metres per STL coordinate.')
    mesh=load(path,1000*mesh_scale)
    extent=float(mesh.extents.max())
    try:check_extent(extent)
    except ValueError as error:
        suggested='1 (metres)' if extent<1 else '1e-6 (micrometres)'
        raise ValueError(f'{path}: {error} For --mesh-file, verify the original units before setting --mesh-scale {suggested}.') from error
    info=topology(mesh)
    if not mesh.is_volume or info['degenerate_faces'] or info['duplicate_faces']:
        raise ValueError(f"{path}: boundary_edges={info['boundary_edges']} first={info['first_boundary_edges']} "
                         f"nonmanifold_edges={info['nonmanifold_edges']} degenerate_faces={info['degenerate_faces']} "
                         f"winding_consistent={info['winding_consistent']}. Use prepare --repair --output NEW.stl.")
    native_check(mesh)
    return info


def execute(args, report):
    if not np.isfinite(args.mass_kg) or args.mass_kg<=0:
        raise ValueError('Specify --mass-kg as a finite positive mass in kilograms.')
    if args.pad_faces is None:args.pad_faces=default_pad_faces()
    if args.pad_faces<1:
        raise ValueError('--pad-faces must be positive.')
    if args.cmd=='parametric':
        mesh, report['geometry']=parametric(args)
        unit='mm'
    else:
        unit=args.unit or 'mm'
        mesh=load(args.input,MM[unit])
        report.update(input=str(args.input),input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest())
    extent=float(mesh.extents.max())
    report.update(extent_mm=extent,unit=unit,unit_explicit=getattr(args,'unit',None) is not None,
                  mass_kg=args.mass_kg,faces=len(mesh.faces))
    check_extent(extent)
    if len(mesh.faces)>200000:
        raise ValueError('More than 200000 faces. Provide a separately certified lower-resolution surface.')
    info=report['topology']=topology(mesh)
    report['workspace']=dict(pad_faces=args.pad_faces,pair_slots=8,face_candidates=256,pure_keys_per_face=512,
                             upper_candidate_faces=len(mesh.faces),candidate_alloc_bytes=4*args.pad_faces*len(mesh.faces),
                             pure_key_arrays_bytes=28*512*args.pad_faces,
                             scope='per pad; allocation estimate, actual simultaneous occupancy depends on pose and deformation')
    dirty=not mesh.is_volume or any(info[k] for k in ('degenerate_faces','nonmanifold_edges','duplicate_faces'))
    if dirty:
        issue=(f"Boundary edges {info['boundary_edges']} (first {info['first_boundary_edges']}), "
               f"nonmanifold edges {info['nonmanifold_edges']}, degenerate faces {info['degenerate_faces']}, "
               f"winding consistent {info['winding_consistent']}.")
        if info['boundary_edges']>32:
            raise ValueError(issue+' Reconstruct the open surface in CAD before binding.')
        candidate=repair(mesh)
        try:native_check(candidate)
        except ValueError as error:raise ValueError(f"{issue} Bounded repair failed: {error}") from error
        if not getattr(args,'repair',False):
            report['repair_certificate']=certificate(mesh,candidate)
            if report['repair_certificate']['certified_within_limit']:
                report['tier']='repairable'
                raise ValueError(issue+' A bounded repair was verified in memory. Run prepare --repair --output NEW.stl.')
            raise ValueError(issue+' Repair could not meet 0.15 mm. Reconstruct in CAD.')
    else:
        candidate=mesh
        native_check(candidate)
    report['self_intersection_check']='production CPU BVH and triangle intersection checks passed'
    centroids=candidate.triangles_center
    probes=centroids[np.linspace(0,len(centroids)-1,min(128,len(centroids)),dtype=int)]
    if not np.isfinite(args.footprint_radius_mm) or args.footprint_radius_mm<=0:
        raise ValueError('Use a finite positive --footprint-radius-mm.')
    neighbours=cKDTree(centroids).query_ball_point(probes,args.footprint_radius_mm,return_length=True)
    report['workspace'].update(centroid_probe_radius_mm=args.footprint_radius_mm,
        centroid_probe_count=len(probes),centroid_count_p99=float(np.percentile(neighbours,99)),
        centroid_count_max=int(max(neighbours)),estimated_max_triangle_corner_keys=int(3*max(neighbours)),
        estimate_scope='face-centred density probes; long triangles, BVH leaf expansion, pose and motion affect actual runtime counts')
    if args.cmd!='audit':
        # Validate float32 STL after serialization, including rounding.
        blob=candidate.export(file_type='stl')
        import io
        saved=load(io.BytesIO(blob),1.)
        native_check(saved)
        report['geometry_certificate']=certificate(mesh,saved)
        if not report['geometry_certificate']['certified_within_limit']:
            raise ValueError('Cannot certify Hausdorff <= 0.15 mm for exported STL. Inspect the changed faces.')
    if getattr(args,'proxy',None):
        import manifold3d as md
        parts=[]
        for path in args.proxy:
            part=load(path,MM[unit])
            native_check(part)
            parts.append(md.Manifold(md.Mesh(np.asarray(part.vertices,dtype='f'),np.asarray(part.faces,dtype='I'))))
        union=md.Manifold.batch_boolean(parts,md.OpType.Add)
        if union.status()!=md.Error.NoError or union.is_empty():
            raise ValueError('CoACD union failed. Re-export closed convex parts in the input coordinate frame.')
        surface=union.to_mesh()
        proxy=trimesh.Trimesh(surface.vert_properties[:,:3],surface.tri_verts,process=False)
        report['proxy_certificate']=certificate(candidate,proxy,refine=False)
        proxy_cert=report['proxy_certificate']
        proxy_cert['forward_upper_mm']=min(proxy_cert['forward_upper_mm'],proxy_upper(candidate,proxy))
        proxy_cert['reverse_upper_mm']=min(proxy_cert['reverse_upper_mm'],proxy_upper(proxy,candidate))
        proxy_cert['hausdorff_upper_mm']=max(proxy_cert['forward_upper_mm'],proxy_cert['reverse_upper_mm'])
        proxy_cert['certified_within_limit']=proxy_cert['hausdorff_upper_mm']<=proxy_cert['limit_mm']
        proxy_cert['parts_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in args.proxy}
        proxy_cert['scope']='sampled lower bounds and continuum upper bounds on the Boolean union boundary'
    if args.cmd!='audit':
        write_new(args.output,blob)
        report.update(output=str(args.output),output_sha256=hashlib.sha256(blob).hexdigest(),mjcf_scale=[.001]*3)
    report['verdict']='repaired' if dirty else 'pass'
    report['tier']='bounded_repair' if dirty else 'compliant'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('audit','prepare','parametric'):
        cmd=sub.add_parser(name)
        cmd.add_argument('--mass-kg',required=True,type=float)
        cmd.add_argument('--footprint-radius-mm',type=float,default=1.,help='probe radius for the pose-independent face density estimate')
        cmd.add_argument('--pad-faces',type=int,help='surface triangles on one pad (default: computed from installed FR3 profile)')
        cmd.add_argument('--json',type=Path)
        if name!='parametric':
            cmd.add_argument('input',type=Path)
            cmd.add_argument('--unit',choices=MM)
            cmd.add_argument('--proxy',nargs='+',type=Path,help='CoACD parts in input units and frame')
        else:
            cmd.add_argument('shape',choices=['box','ramp','threshold'])
            cmd.add_argument('--radius-mm',type=float,default=2.5)
            cmd.add_argument('--size-mm',type=float,nargs=3,default=[80.,40.,12.])
        if name!='audit':
            cmd.add_argument('--output',required=True,type=Path)
        if name=='prepare':
            cmd.add_argument('--repair',action='store_true')
    o=p.parse_args(argv)
    if o.json is None and o.cmd!='audit':o.json=o.output.with_suffix('.json')
    if o.json and o.json.exists():p.error('Choose a new certificate path.')
    paths=[x.resolve() for x in [getattr(o,'input',None),getattr(o,'output',None),o.json,*(getattr(o,'proxy',None) or [])] if x]
    if len(paths)!=len(set(paths)):p.error('Input, output, proxy and certificate paths must be distinct.')
    report={'verdict':'reject','tier':'reject'}
    started=time.perf_counter()
    try:
        execute(o,report)
    except (ValueError,OSError,RuntimeError) as error:
        report['reason']=str(error)
    report['load_check_ms']=1000*(time.perf_counter()-started)
    data=json.dumps(report,indent=2,allow_nan=False)
    if o.json:write_new(o.json,(data+'\n').encode())
    print(data)
    return 2 if report['verdict']=='reject' else 0


if __name__=='__main__':
    sys.exit(main())
